import pytesseract
import cv2
import numpy as np
import logging
import sys
from pathlib import Path
import re
from datetime import datetime
import config

# TODO: Copied from segmentation.py - need to find a way to resue the original variables and their values

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
MIN_SEGMENT_DURATION = 20
script_dir = Path(__file__).resolve().parent
segment_dir = script_dir / "segments"
segment_dir.mkdir(parents=True, exist_ok=True)
DEBUG_DIR = script_dir / "debug"
DEBUG_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = (170, 155, 185, 140)
UPSCALE = 2
# Restrict pytesseract to letters in month abbreviations + numbers
WHITE_LIST_FLAG = "-c tessedit_char_whitelist"
WHITE_LIST = "ABCDEFGJLMNOPRSTUVY0123456789"
# Use page segmentation mode 7 - Treat the image as a single text line.
PSM_FLAG = "--psm"
PSM = "7"

TESSERACT_CONFIG = f"{PSM_FLAG} {PSM} {WHITE_LIST_FLAG}={WHITE_LIST}"

MAX_SAMPLES = 1800
TARGET_HEIGHT = 120
DEFAULT_TIMESTAMP_BOX = (405, 392, 239, 41)

# Day and year are always digits, so map letters to lookalike digits
# Month contains letters, so map digits to lookalike letters
TO_DIGIT_MAPPING = str.maketrans({"O": "0", "D": "0", "L": "1", "S": "5", "G": "6", "B": "8"})
TO_LETTER_MAPPING = str.maketrans({"0": "O", "5": "S", "6": "G", "8": "B"})

def extract_segment_timestamp(video_path, timestamp_box=DEFAULT_TIMESTAMP_BOX):

    crops = sample_crops(video_path, timestamp_box=timestamp_box)
    if not crops:
        logging.warning(f"No frames could be read from {video_path}")
        return None, 0.0, None
 
    # Step 1: OCR each sampled frame and majority-vote
    stem = Path(video_path).stem
    reads = [ocr_crop(crop, f"{stem}_frame{idx:07d}") for idx, crop in crops]
    valid = [date for date in reads if date is not None]

    if not valid:
        ## valid is empty
        logging.warning(f"No timestamp found in {stem}")
    if len(set(valid)) > 1:
        logging.warning(f"Multiple timestamps found in {stem}")
        for d in set(valid):
            logging.warning(f"[{stem}] has timestamp {d}")
    return valid

def ocr_crop(crop, debug_name="pohlac"):
    """Try each threshold until one gives a valid date. Returns the date or None."""
    for thresh in THRESHOLDS:
        black_and_white = preprocess(crop, thresh)
        raw_timestamp = pytesseract.image_to_string(black_and_white, config=TESSERACT_CONFIG)
        
 
        if raw_timestamp != '':
            logging.info(f"Raw timestamp {raw_timestamp!r} (threshold {thresh})")
            filtered_timestamp = parse(raw_timestamp)
            if filtered_timestamp is not None:
                logging.info(f"Found timestamp {filtered_timestamp}!")
                return filtered_timestamp
        if debug_name:
            cv2.imwrite(str(DEBUG_DIR / f"{debug_name}_{thresh}_bw.png"), black_and_white)
 
    if debug_name:
        cv2.imwrite(str(DEBUG_DIR / f"{debug_name}_crop.png"), crop)
    return None

def preprocess(crop, thresh):
    """Turn a color crop into clean black text on a white background."""
    gray_image = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
 
    scale = TARGET_HEIGHT / gray_image.shape[0]

    gray_image = cv2.resize(gray_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
 
    # White = bright pixels (timestamp fill candidates)
    retval, mask = cv2.threshold(gray_image, thresh, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
 
    # Dark text on a light background with a white margin, as Tesseract prefers
    black_and_white = cv2.bitwise_not(mask)
    return cv2.copyMakeBorder(black_and_white, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
 

def sample_crops(video_path, timestamp_box=DEFAULT_TIMESTAMP_BOX):
    """Read the segment and return up to MAX_SAMPLES timestamp crops, spread evenly."""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // MAX_SAMPLES, 1)
 
    crops = []
    frame_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:                      # end of video (or read error) - stop looping
            break
        if frame_index % step == 0 and len(crops) < MAX_SAMPLES:
            x, y, w, h = timestamp_box
            frame = frame[y:y + h, x:x + w]
            crops.append((frame_index, frame))
        frame_index += 1
 
    cap.release()
    return crops

def parse(raw_timestamp):

    # Remove all whitespaces
    # Date in video is formatted 'MAY 10 2000' but becomes 'MAY10200' for regex compatibility
    # Split by position: 3-letter month, 1-2 digit day, 4-digit year

    compact = re.sub(r"\s+", "", raw_timestamp.upper())
    match = re.fullmatch(r"(.{3})(.{1,2})(.{4})", compact)
    if not match:
        logging.debug(f"Could not find match for raw timestamp {raw_timestamp}")
        return None

    month = match.group(1).translate(TO_LETTER_MAPPING)
    day = match.group(2).translate(TO_DIGIT_MAPPING)
    year = match.group(3).translate(TO_DIGIT_MAPPING)

    filtered_timestamp = f"{month} {day} {year}"

    try:
        verified_timestamp = datetime.strptime(filtered_timestamp, "%b %d %Y").date()
    except ValueError:
        logging.info("Timestamp found is not an actual date")
        return None

    return verified_timestamp

def extract_timestamps(segment_dir):
    for item in segment_dir.iterdir():
        if item.is_file() and item.suffix.lower() == ".mp4":
            logging.info(f"Found segmented video: {item.resolve()}")
            timestamps_found = extract_segment_timestamp(item.resolve())
    logging.info(f"Finished extracting timestamps in segmented sub-videos")


if __name__ == "__main__":
    extract_timestamps(config.SEGMENT_DIR)