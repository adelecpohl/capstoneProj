import pytesseract
import cv2
import numpy as np
import logging
from pathlib import Path
import re
from datetime import datetime
from collections import Counter
import config
import videoModels

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
MIN_SEGMENT_DURATION = 20  # seconds

THRESHOLDS = (140, 155, 170, 185)
UPSCALE = 2
# Restrict pytesseract to letters in month abbreviations + numbers
WHITE_LIST_FLAG = "-c tessedit_char_whitelist"
WHITE_LIST = "ABCDEFGJLMNOPRSTUVY0123456789"
# Use page segmentation mode 7 - Treat the image as a single text line.
PSM_FLAG = "--psm"
PSM = "7"

TESSERACT_CONFIG = f"{PSM_FLAG} {PSM} {WHITE_LIST_FLAG}={WHITE_LIST}"

# Sample by time, not by a fixed count. A fixed 1800 samples on a 2-hour tape is one
# sample every ~4 s, which only catches 1-2 frames of a 5-10 s timestamp.
SAMPLE_INTERVAL_SEC = 1.0
# Voting over a window outvotes short bursts
# of misreads and still keeps real date changes.
SMOOTH_WINDOW_SEC = 10

# Fraction of bright pixels in the timestamp box that means "the overlay is on screen",
# even when OCR can't read it. Below the min = box is empty; above the max = a bright
# background (sky, snow, white wall) rather than text. Calibrate with real crops.
CHAR_MIN_HEIGHT = 0.5   # fraction of the scaled crop height
CHAR_MAX_HEIGHT = 0.9
CHAR_MIN_AREA = 40      # pixels, after scaling
# overlay_present() needs at least this many character-shaped regions. "JUL 21 2003" has 9.
MIN_CHARS = 5

TARGET_HEIGHT = 120
DEFAULT_TIMESTAMP_BOX = (405, 392, 239, 41)
SECONDARY_TIMESTAMP_BOX = (408, 352, 239, 46)
TERTIARY_TIMESTAMP_BOX = (163, 381, 238, 42)

# The timestamp can be in multiple locations - ordered in most frequent location to least
TIMESTAMP_BOXES = (DEFAULT_TIMESTAMP_BOX, SECONDARY_TIMESTAMP_BOX, TERTIARY_TIMESTAMP_BOX)

# Day and year are always digits, so map letters to lookalike digits
# Month contains letters, so map digits to lookalike letters
TO_DIGIT_MAPPING = str.maketrans({"O": "0", "D": "0", "L": "1", "S": "5", "G": "6", "B": "8"})
TO_LETTER_MAPPING = str.maketrans({"0": "O", "5": "S", "6": "G", "8": "B"})

YEAR_RANGE = (1995, 2012)

# Date format for 2-digit and 4-digit year
DATE_FORMATS = (
    (re.compile(r"(.{3})(.{1,2})(.{4})"), "%Y"),
    (re.compile(r"(.{3})(.{1,2})(.{2})"), "%y"),
)


def extract_tape_timestamps(tape_path, segment_dir, json_dir, timestamp_boxes=TIMESTAMP_BOXES):
    """OCR a tape, start one segment per timestamp run, and write the tape JSON.
    Returns the JSON path, or None if no timestamp was found."""
    cap, total_frames, fps = open_tape(tape_path)
    if cap is None:
        logging.warning(f"Could not open {tape_path}")
        return None

    stem = Path(tape_path).stem
    tape = videoModels.Tape(tape_path=Path(tape_path), tape_id=stem, frames_per_second=fps)
    min_gap = fps * MIN_SEGMENT_DURATION

    # observations: iterable of (frame_idx, date_or_None, overlay_visible), in frame order.
    observations = (
        observe_frame(frame_idx, frame, timestamp_boxes)
        for frame_idx, frame in iter_frames(cap, fps)
    )
    # Determine segment starts 
    starts = collapse_reads(observations, min_gap, window=fps * SMOOTH_WINDOW_SEC)

    if not starts:
        logging.warning(f"No timestamp found in {stem}")
        return generate_undated_segment(tape, total_frames, json_dir, segment_dir)


    reads = [videoModels.Timestamp(frame=frame, date=date) for frame, date in starts]
    
    return generate_segment(tape, reads, total_frames, json_dir, segment_dir)


def collapse_reads(observations, min_gap, window):
    """Turn per-sample OCR results into segment starts.

    observations: iterable of (frame_idx, date_or_None, overlay_visible), in frame order.
    min_gap, window: in frames.
    Returns a list of (start_frame, date).
    """

    # Group the observations into runs.
    # A run lasts as long as a timestamp stays on the screen.
    # Samples where the timestamp is visible in the frame, but unreadable, keep the run going.
    # If there is no visible timestamp after a min_gap amount of frames, then the run ends.
    # Some tapes display the timestamp for the entire segment,
    # whereas others briefly display the timestamp for 5-10 seconds at segment start
    # A segment whose timestamp only shows for the first few seconds starts a new run.

    runs = []
    current = []
    last_overlay_frame = None
    for frame_idx, date, overlay_visible in observations:
        if last_overlay_frame is not None and frame_idx - last_overlay_frame > min_gap and current:
            runs.append(current)
            current = []
        if overlay_visible or date is not None:
            last_overlay_frame = frame_idx
        if date is not None:
            current.append((frame_idx, date))
    if current:
        runs.append(current)

    # A run will be a collection of (frame_idx, timestamp) tuples.
    # A misread or noise in the frame can cause differing date results for the same timestamp.
    # It is common for day digits to be missed after executing char_mask(),
    # so check if some of the dates in run have a two digit date using fix_missing_day_digits().
    # Vote on the most commonly found date in runs.

    starts = []
    for run in runs:
        logging.debug("Run raw reads: " + ", ".join(f"{f}:{d}" for f, d in run))
        run = fix_missing_day_digits(run)
        voted_run = vote(run, window)
        prev = None
        for frame_idx, date in voted_run:
            if date != prev:
                logging.info(f"New segment at frame {frame_idx}: {date}")
                starts.append((frame_idx, date))
                prev = date
    return starts


def fix_missing_day_digits(run):
    """Within one run, change dates that are another date in the run with a day digit
    missing (07-02 when the run also has 07-25), if the complete date was read more
    often. A run is one stretch of the timestamp staying on screen, so both readings
    almost always come from the same recording."""
    counts = Counter(date for _, date in run)
    fixes = {}
    for short in counts:
        if short.day >= 10:
            continue
        candidates = [full for full in counts
                      if full.year == short.year and full.month == short.month
                      and full.day >= 10 and str(short.day) in str(full.day)
                      and counts[full] > counts[short]]
        if candidates:
            fixes[short] = max(candidates, key=counts.get)
    for short, full in fixes.items():
        logging.debug(f"{short} ({counts[short]} reads) -> {full} ({counts[full]} reads)")
    return [(frame_idx, fixes.get(date, date)) for frame_idx, date in run]


def vote(run, window):
    """Replace each date in run with the most common date within +/- window frames.
    Ties go to the date seen first in the window, so every sample in a tied window gets
    the same answer and a tie can't split the run."""
    voted = []
    lo = hi = 0
    for frame_idx, date in run:
        while run[lo][0] < frame_idx - window:
            lo += 1
        while hi < len(run) and run[hi][0] <= frame_idx + window:
            hi += 1
        counts = Counter(d for _, d in run[lo:hi])
        voted.append((frame_idx, counts.most_common(1)[0][0]))
    return voted

def observe_frame(frame_idx, frame, timestamp_boxes):
    """Check each box on one frame. Returns (frame_idx, date_or_None, overlay_visible)."""
    overlay_visible = False
    for x, y, w, h in timestamp_boxes:
        crop = frame[y:y + h, x:x + w]
        if not overlay_present(crop):
            continue
        overlay_visible = True
        date = ocr_crop(crop)
        if date is not None:
            return frame_idx, date, True
    return frame_idx, None, overlay_visible

def generate_undated_segment(tape, total_frames, json_dir, segment_dir):
    """Save a tape with no readable timestamp as one segment from start to end, with
    timestamp=None."""
    segment_path = f"{segment_dir}/{str(tape.tape_id)}-Segment-001.mp4"
    end_sec = total_frames / tape.frames_per_second
    tape.add_segment_with_timestamp(segment_path=segment_path, 
                                    segment_index=1, 
                                    start_sec=0.0, 
                                    end_sec=round(end_sec, 2),
                                    timestamp=None)
    return save_tape_json(tape, json_dir)

def generate_segment(tape, reads, total_frames, json_dir, segment_dir):
    fps = tape.frames_per_second
    tape_end_sec = total_frames / fps
    for i, r in enumerate(reads, start=1):
        # r is reads[i - 1], so the NEXT read is reads[i]
        logging.debug(f"[{tape.tape_id}] has timestamp {r.date}")
        start_sec = r.frame / fps
        if i < len(reads):
            end_sec = reads[i].frame / fps
        else:
            end_sec = tape_end_sec

        segment_path = f"{segment_dir}/{str(tape.tape_id)}-Segment-{i:03d}.mp4"
        tape.add_segment_with_timestamp(segment_path=segment_path, segment_index=i, start_sec=round(start_sec, 2), end_sec=round(end_sec, 2), timestamp=r)

    return save_tape_json(tape, json_dir)

def save_tape_json(tape, json_dir):
    """Write the tape's JSON and return its path."""
    tape.convert_to_dict()
    json_path = (json_dir / tape.tape_id).with_suffix(".json")
    tape.save_to_json(json_path)
    return json_path

def overlay_present(crop, thresh=THRESHOLDS[0]):
    """Cheap check for 'is there timestamp text in the box', independent of OCR:
    at least MIN_CHARS enclosed, character-height bright regions."""
    _, n_chars = char_mask(crop, thresh)
    return n_chars >= MIN_CHARS

def pick_date(list_raw_ts):

    votes = {}

    for thresh, raw_ts in list_raw_ts:
        if raw_ts.strip():
            filtered_ts = parse(raw_ts)
            if filtered_ts is not None:
                # Check if the timestamp as already been found
                if filtered_ts not in votes:
                    votes[filtered_ts] = []

                # Add the found timestamp and the treshold at which it was found
                votes[filtered_ts].append(thresh)

    if not votes:
        return None

    # Drop readings that are another reading with a day digit missing. char_mask can
    # throw away a character but doesn't add one, so when 'JUL 25' and 'JUL 2' both
    # come up, 'JUL 2' is the damaged one. This happens at the same thresholds on
    # every frame, so a majority vote can't fix it: if most thresholds drop the
    # digit, the wrong date wins.
    votes = {ts: thresholds for ts, thresholds in votes.items()
             if not is_missing_day_digit(ts, votes)}

    rank = {t: i for i, t in enumerate(THRESHOLDS)} # {140: 0, 155: 1, 170: 2, 185: 3}

    best_ts = None
    best_rank = None
    best_count = 0

    for v in votes:
        thresholds = votes[v]  
        # Number of thresholds that read this date 
        vote_count = len(thresholds)

        ts_rank = None

        for t in thresholds:
            # Rank of the threshold
            r = rank[t]

            if ts_rank is None or r < ts_rank:
                # The rank of the current threshold is better
                ts_rank = r

        # The current timestamp appeared more frequently
        more_votes = vote_count > best_count
        # The current timestamp appeared as frequently as another timestamp
        # However, the threshold at which the timestamp was found is more accurate
        tie_instance = vote_count == best_count and ts_rank < best_rank

        if best_ts is None or more_votes or tie_instance:
            best_ts = v
            best_count = vote_count
            best_rank = ts_rank 

    return best_ts    


def is_missing_day_digit(ts, votes):
    """True if ts has a one-digit day and another reading in votes has the same month
    and year with a two-digit day that contains that digit (2 -> 25, 21 or 12)."""
    if ts.day >= 10:
        return False
    return any(other.year == ts.year and other.month == ts.month
               and other.day >= 10 and str(ts.day) in str(other.day)
               for other in votes)


def ocr_crop(crop):
    """Try each threshold until one gives a valid date. Returns the date or None."""

    list_raw_ts = []
    for thresh in THRESHOLDS:
        black_and_white = preprocess(crop, thresh)
        raw_ts = pytesseract.image_to_string(black_and_white, config=TESSERACT_CONFIG)

        list_raw_ts.append((thresh, raw_ts))

    filtered_timestamp = pick_date(list_raw_ts)
    
    return filtered_timestamp


def preprocess(crop, thresh):
    """Turn a color crop into clean black text on a white background."""
    mask, _ = char_mask(crop, thresh)
    # Dark (black) text on a light (white) background with a white margin, as Tesseract prefers
    black_and_white = cv2.bitwise_not(mask)
    return cv2.copyMakeBorder(black_and_white, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

def char_mask(crop, thresh):
	# Convert to grayscale image
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
	# Enlarge the image
    scale = TARGET_HEIGHT / gray.shape[0]
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
	# Use Gaussian blur to  smooth jagged pixel edges -
	# replace each pixel with a weighted average depending on its neighbors
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
	
	# Convert to a black and white image
    _, bright = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
	
	# Label the connected regions of the image
	# Find the blobs and their geometric measurements
	# Separates letters/numbers from potential noise
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)

    height, width = bright.shape
    is_char_label = np.zeros(n, dtype=bool)
	# Loop through the labels for the connected region, ignoring the background (0)
    for i in range(1, n):  
		# Bounding box and area data
        x, y, w, h, area = stats[i]
		# Determine if the blob touches the edge
        touches_edge = x == 0 or y == 0 or x + w >= width or y + h >= height
		# Determine if the blob is within the height of a character
        char_height = CHAR_MIN_HEIGHT * height <= h <= CHAR_MAX_HEIGHT * height
        is_char_label[i] = not touches_edge and char_height and area >= CHAR_MIN_AREA
    is_char_pixel = is_char_label[labels]
    mask = np.where(is_char_pixel, 255, 0).astype(np.uint8)
    return mask, int(is_char_label.sum())


def open_tape(tape_path):
    cap = cv2.VideoCapture(str(tape_path))
    if not cap.isOpened():
        return None, 0, 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    return cap, total_frames, fps


def iter_frames(cap, fps, interval_sec=SAMPLE_INTERVAL_SEC):
    """Yield (frame_index, crop) every interval_sec. Crops are processed one at a time
    instead of being held in a list, so memory stays flat on a 2-hour tape."""
    step = max(int(round(fps * interval_sec)), 1)
    frame_index = 0
    try:
        while True:
            if frame_index % step == 0:
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame_index, frame
            elif not cap.grab():  # advance without converting the frame
                break
            frame_index += 1
    finally:
        cap.release()


def parse(raw_timestamp):
    # Remove all whitespaces
    # Date in video is formatted 'MAY 10 2000' but becomes 'MAY102000' for regex compatibility
    # Split by position: 3-letter month, 1-2 digit day, 4-digit year
    
    compact = re.sub(r"\s+", "", raw_timestamp.upper())
    for pattern, year_format in DATE_FORMATS:
        match = pattern.fullmatch(compact)
        if match:
            break

    else:
        logging.debug(f"Could not find match for raw timestamp {raw_timestamp!r}")
        return None

    month = match.group(1).translate(TO_LETTER_MAPPING)
    day = match.group(2).translate(TO_DIGIT_MAPPING)
    year = match.group(3).translate(TO_DIGIT_MAPPING)

    filtered_timestamp = f"{month} {day} {year}"

    try:
        verified_timestamp = datetime.strptime(filtered_timestamp, f"%b %d {year_format}").date()
    except ValueError:
        logging.debug(f"Timestamp {filtered_timestamp} is not an actual date")
        return None

    if not (YEAR_RANGE[0] <= verified_timestamp.year <= YEAR_RANGE[1]):
        return None

    return verified_timestamp


def extract_timestamps(tape_dir, segment_dir, json_dir, max_workers=None):
    """Extract timestamps for every .mp4 in tape_dir, several tapes at a time."""
    tapes = sorted(p.resolve() for p in tape_dir.iterdir()
                   if p.is_file() and p.suffix.lower() == ".mp4")
    if not tapes:
        logging.warning(f"No .mp4 tapes found in {tape_dir}")
        return {}
    if max_workers is None:
        max_workers = min(len(tapes), os.cpu_count() or 1)
 
    logging.info(f"Extracting timestamps from {len(tapes)} tapes with {max_workers} workers")
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tape") as pool:
        futures = {pool.submit(_run_tape, tape, segment_dir, json_dir): tape for tape in tapes}
        for future in as_completed(futures):
            tape = futures[future]
            try:
                results[tape] = future.result()
            except Exception:
                # One bad tape shouldn't stop the others
                logging.exception(f"Timestamp extraction failed for {tape.name}")
                results[tape] = None
 
    done = sum(r is not None for r in results.values())
    logging.info(f"Finished extracting timestamps: {done}/{len(tapes)} tapes produced JSON")
    return results
 
 
def _run_tape(tape_path, segment_dir, json_dir):
    """Worker: name the thread after the tape so its log lines are labeled, then run it."""
    threading.current_thread().name = tape_path.stem
    logging.info(f"Started {tape_path.name}")
    return extract_tape_timestamps(tape_path, segment_dir, json_dir)


if __name__ == "__main__":
    extract_timestamps(config.TAPE_DIR, config.SEGMENT_DIR, config.JSON_DIR)