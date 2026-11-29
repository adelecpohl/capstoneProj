import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Optional
import os
from scenedetect import AdaptiveDetector, SceneManager, StatsManager, open_video, split_video_ffmpeg, FrameTimecode
import json
import videoModels
import config

from concurrent.futures import ProcessPoolExecutor, as_completed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(levelname)s %(message)s")
MIN_SEGMENT_DURATION = 1.5
KEYFRAME_INTERVAL = 250
ARTIFACT_MAX_CONTENT_VAL = 25
STRONG_CUT_RATIO = 9
MIN_CONTENT_VAL = 80

# Looser thresholds for tapes with no timestamps
NO_TS_STRONG_CUT_RATIO = 4
NO_TS_MIN_CONTENT_VAL = 50
MERGE_MAX_SEC = 60  # segments shorter than this may be merged into the previous one


def split_tapes(json_dir, segment_dir, max_workers=None):
    logging.info("Split all the tapes in the tape directory")
    # Assume that tape JSONs have already been produced
    found_jsons = sorted(p.resolve() for p in json_dir.iterdir()
                        if p.is_file() and p.suffix.lower() == ".json")

    if not found_jsons:
        logging.warning(f"No .json files found in {json_dir}")
        return

    if max_workers is None:
        # Each worker decodes a whole tape, so cap the default to keep RAM in check
        max_workers = min(len(found_jsons), os.cpu_count() or 1, 4)

    logging.info(f"Segmenting {len(found_jsons)} tapes with {max_workers} workers")

    results = {} 
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_run_split, tape_json, segment_dir): tape_json
                   for tape_json in found_jsons}
        for future in as_completed(futures):
            tape_json = futures[future]
            try:
                results[tape_json] = future.result()
                logging.info(f"Finished {tape_json.name}")
            except Exception:
                logging.exception(f"Segmentation failed for {tape_json.name}")
                results[tape_json] = None

    done = sum(r is not None for r in results.values())
    logging.info(f"Finished segmenting tapes: {done}/{len(found_jsons)} tapes were segmented")
    return results


def _run_split(tape_json, segment_dir):
    return split_single_tape(tape_json, segment_dir)

def split_single_tape(json_path, segment_dir, show_progress=False):
    tape = videoModels.Tape.load_tape(Path(json_path))
    scene_list, stats, metric_keys = find_scenes(tape.tape_path, tape.frames_per_second)

    key_thresh, key_content = metric_keys
    
    # Detected cut frames
    cut_frames = [start.frame_num for start, _ in scene_list[1:]]
    # Remove the keyframe artifacts
    cut_frames = filter_keyframe_artifacts(cut_frames, stats, key_content)

    # The window of time between the cut and appearance of the timestamp
    lookback_sec = 8
    lookback = int(lookback_sec * tape.frames_per_second)

    tolerance_sec = 0.5
    tolerance = int(tolerance_sec * tape.frames_per_second)

    # List of timestamps from the tape, in frame order
    sorted_timestamps = sorted(tape.timestamps(), key=lambda t: t.frame)

    # List of cuts and their corresponding timestamps
    matches = []
    # List of timestamps that did not have a corresponding cut
    unmatched_timestamps = []
    # List of cuts that have a corresponding timestamp 
    used_cuts = set()

    # Frame of the most recently matched cut. Each new search window starts
    # after it, so two timestamps close together can't claim the same cut

    last_cut = -1

    if len(sorted_timestamps) == 0:
        # No timestamps found in the tape, so lower thresholds needed
        # to create alt segments since there cannot be reliance on timestamps
        strong_cut_ratio = NO_TS_STRONG_CUT_RATIO
        min_content_val = NO_TS_MIN_CONTENT_VAL
        logging.info(f"[{tape.tape_id}] {len(sorted_timestamps)} timestamp(s); using "
                    f"strong_cut_ratio={strong_cut_ratio}, min_content_val={min_content_val}")
    else:
        strong_cut_ratio = STRONG_CUT_RATIO
        min_content_val = MIN_CONTENT_VAL

    # Match the timestamp to a cut in the tape
    if sorted_timestamps: 
        for ts in sorted_timestamps:
            lo = max(ts.frame - lookback, last_cut + 1)
            hi = ts.frame + tolerance
            window = [c for c in cut_frames
                    if lo <= c <= hi and c not in used_cuts]
            if window:
                # Grab the latest cut before the timestamp appeared
                cut = max(window)
                logging.info(f"[{tape.tape_id}] Cut is at {cut}. Appending to matches")
            else:
                # Search the stats for a weaker cut, but only within [lo, hi]
                cut = recover_cut_for_timestamp(stats, ts.frame, key_thresh, ts.frame - lo, tolerance, min_ratio=2.5)
                if cut is None:  # frame 0 is a valid cut, so compare to None
                    # Timestamp did not have a cut within the window
                    logging.info(f"[{tape.tape_id}] No cut found for timestamp at frame {ts.frame}")
                    unmatched_timestamps.append(ts)
                    continue
                logging.info(f"[{tape.tape_id}] Found recovered cut at {cut}")

            matches.append((cut, ts, (ts.frame - cut) / tape.frames_per_second))
            used_cuts.add(cut)
            last_cut = cut
        
    # Get the unmatched_cuts
    unmatched_cuts = [c for c in cut_frames if c not in used_cuts]
    # Find cuts that did not have a matching timestamp
    alt_cuts = [c for c in unmatched_cuts 
                if cuts_for_missed_ts(stats, c, key_thresh, key_content, strong_cut_ratio, min_content_val)]

    if alt_cuts:
        logging.info(f"[{tape.tape_id}] Alternative cuts with no matching timestamp: {alt_cuts}")

    
    # Update JSON with new segment data
    # Correspond cut and timestamp matches to tape segments
    updated_tape = update_segments(tape, matches, segment_dir)
    updated_tape = add_alt_segments(updated_tape, alt_cuts, segment_dir)
    update_json(updated_tape, Path(json_path))


    segments = sorted(updated_tape.segments, key=lambda s: s.start_sec)
    scene_list = [
        (FrameTimecode(seg.start_sec, fps=tape.frames_per_second), FrameTimecode(seg.end_sec, fps=tape.frames_per_second))
        for seg in segments
    ]   
    split_video_ffmpeg(str(updated_tape.tape_path), 
                        scene_list, 
                        output_dir=segment_dir, 
                        output_file_template='$VIDEO_NAME-Segment-$SCENE_NUMBER.mp4',
                        show_progress=show_progress)  # off by default: bars collide across workers

    return Path(json_path).name


def update_json(tape, json_path):
    tape.convert_to_dict()
    tape.save_to_json(json_path)

def update_segments(tape, matches, segment_dir):

    if matches: 
        frames_per_second = tape.frames_per_second
        # Cut frame number indexed by timestamp frame number
        cuts_for_ts = {ts.frame: cut for cut, ts, _ in matches}

        for seg in tape.segments:
            if seg.timestamp and seg.timestamp.frame in cuts_for_ts:
                logging.info(f"Found new cut time for {seg.timestamp.date}")
                seg.start_sec = round(cuts_for_ts[seg.timestamp.frame] / frames_per_second, 2)

    tape.segments.sort(key=lambda s: s.start_sec)

    # Each segment ends where the next one starts.
    # The last segment uses its existing end (the end of the tape).
    for i, seg in enumerate(tape.segments[:-1]):
        seg.end_sec = round(tape.segments[i + 1].start_sec, 2)

    # Check segment duration and timestamp to merge false cuts
    merge_short_segments(tape)

    # Check for empty segments since ffmpeg can't split a 0-second or negative range
    kept = []
    for seg in tape.segments:
        if seg.end_sec is not None and seg.end_sec <= seg.start_sec:
            date = seg.timestamp.date if seg.timestamp else "no timestamp"
            logging.warning(f"[{tape.tape_id}] Dropping empty segment at {seg.start_sec}s ({date})")
            continue
        kept.append(seg)
    tape.segments[:] = kept

    # Renumber segments
    for i, seg in enumerate(tape.segments):
        seg.segment_index = i + 1
        seg.segment_path = f"{segment_dir}/{seg.segment_id}.mp4"

    return tape

def merge_short_segments(tape, max_sec=MERGE_MAX_SEC):
    """Merge short segments that don't start a new dated recording into the previous one.

    A short segment is merged when it has no timestamp (likely a false cut) or
    has the same date as the previous segment. A short segment with its own,
    different date is kept and logged for review, since it may be a real short
    recording or an OCR misread. Expects tape.segments sorted with end_sec set.
    """
    merged = []
    for seg in tape.segments:
        if merged and seg.end_sec is not None:
            prev = merged[-1]
            duration = seg.duration_sec
            same_date = (seg.timestamp is None or
                         (prev.timestamp is not None and seg.timestamp.date == prev.timestamp.date))
            if duration < max_sec and same_date:
                logging.info(f"[{tape.tape_id}] Merging {duration:.1f}s segment at "
                             f"{seg.start_sec}s into segment at {prev.start_sec}s")
                prev.end_sec = seg.end_sec  # previous segment absorbs this one
                continue
            if duration < max_sec:
                logging.warning(f"[{tape.tape_id}] Short {duration:.1f}s segment at {seg.start_sec}s "
                                f"has its own date ({seg.timestamp.date}); kept, check by hand")
        merged.append(seg)
    tape.segments[:] = merged


def add_alt_segments(tape, alt_cuts, segment_dir, min_gap_sec=MIN_SEGMENT_DURATION):
    # Add a segment for each cut that had no matching timestamp

    frames_per_second = tape.frames_per_second
    tape_id = tape.tape_id
    existing_segs = sorted(tape.segments, key=lambda s: s.start_sec)

    for cut in sorted(alt_cuts):
        start = cut / frames_per_second

        if any(abs(seg.start_sec - start) < min_gap_sec for seg in tape.segments):
            logging.info(f"Alt cut {cut} already has a segment, skipping...")
            continue

        parent = next((s for s in reversed(existing_segs) if s.start_sec < start), None)
        if parent is not None:
            end = parent.end_sec
        else:
            # Cut is before the first segment
            end = existing_segs[0].start_sec if existing_segs else start

        logging.info(f"Adding cut without a timestamp at frame {cut} ({start:.2f}s)")
        tape.add_segment(
            f"{segment_dir}/{tape_id}-Alt-{cut:03d}.mp4",
            start_sec=start,
            end_sec=end,
        )


    tape_w_alt_segs = update_segments(tape, None, segment_dir)

    return tape_w_alt_segs

def cuts_for_missed_ts(stats, frame, ratio_key, content_key, strong_cut_ratio, min_content_val):
    # Cuts that did not have a matching timestamp
    thresh, content, peak_frame = cut_metrics(stats, frame, ratio_key, content_key)
    passed = thresh >= strong_cut_ratio and content >= min_content_val

    if passed: 
        logging.info("Found a potential cut that is missing a timestamp")
        logging.info(
            f"Cut @ {frame} (peak {peak_frame}): thresh={thresh:.2f}, content={content:.1f} "
        )
    return passed

def cut_metrics(stats, frame, ratio_key, content_key, radius=3):
    # Return (adaptive_ratio, content_val, frame) at the frame with the highest adaptive_ratio within a radius of the frame
    best = (0.0, 0.0, None)
    for f in range(max(0, frame - radius), frame + radius + 1):
        ratio, content = stats.get_metrics(f, [ratio_key, content_key])
        if ratio is None or content is None:
            continue
        if ratio > best[0]:
            best = (ratio, content, f)
    return best

def recover_cut_for_timestamp(stats, ts_frame, ratio_key, lookback, tolerance,
                              min_ratio=2.5):
    # For a timestamp with no detected cut, find the stronges adaptive_ratio
    best_frame, best_ratio = None, 0.0
    for f in range(max(0, ts_frame - lookback), ts_frame + tolerance + 1):
        ratio = stats.get_metrics(f, [ratio_key])[0]
        if ratio is not None and ratio > best_ratio:
            best_frame, best_ratio = f, ratio
    return best_frame if best_ratio >= min_ratio else None

def filter_keyframe_artifacts(cut_frames, stats, key_content):
    # Remove keyframe artifacts as potential cuts 
    kept = []
    for c in cut_frames:
        # content = stats.get_metrics(c, [key_content])[0]
        if c % KEYFRAME_INTERVAL == 0:
            continue
        kept.append(c)

    return kept

def find_scenes(tape_path: str, frames_per_second: float, output_dir: str = "output_scenes"):
    # Open the video file
    video = open_video(tape_path)
    
    # Initialize the SceneManager and add a detector
    # AdaptiveDetector balances fast cuts and camera movement changes
    stats = StatsManager()
    scene_manager = SceneManager(stats_manager=stats)
    detector = AdaptiveDetector(adaptive_threshold=2.3, min_scene_len=int(round((frames_per_second * MIN_SEGMENT_DURATION))), min_content_val=15.0)
    scene_manager.add_detector(detector)

    # Perform scene detection on the video
    logging.info(f"[{tape_path}] Analyzing video...")
    scene_manager.detect_scenes(video, frame_skip=0)

    # stats.save_to_csv(csv_file=f"{Path(tape_path).stem}_stats.csv")
    # Get the list of detected scenes (tuples of FrameTimecodes)
    scene_list = scene_manager.get_scene_list()
    logging.info(f"[{tape_path}] Detected {len(scene_list)} scenes.")

    # Get the detector metrics 
    metric_keys = get_metric_keys(detector)

    return scene_list, stats, metric_keys

def get_metric_keys(detector):
    keys = detector.get_metrics()
    key_thresh = next((k for k in keys if k.startswith("adaptive_ratio")), None)
    key_content = next((k for k in keys if k.startswith("content_val")), None)

    if key_thresh is None or key_content is None:
        raise RuntimeError(f"Expected metrics not found in {keys}")
    return key_thresh, key_content


def detect_tape_cuts(tape_path, cap, frames_per_second, sample_every_n_frames=5, threshold=0.3):
    # Use histogram comparison to determine video segments
    prev_histogram = None
    frame_index = 0
    cuts = [] # list of (frame_index, timestamp_second)

    while True:
        ret, frame = cap.read() # bool, video frame
        if not ret:
            # no frames left in file
            break
        
        if frame_index % sample_every_n_frames == 0:
            # start with sample_every_n_frames = 5 and increase, if needed
            # start with threshold = 0.6 and decrease, if needed
            frame_height, frame_width, frame_channels = frame.shape
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            # calculate the histogram
            histogram = cv2.calcHist([hsv], [0, 1], None, [180, 256], [0, 180, 0, 256])
            cv2.normalize(histogram, histogram).flatten()

            if prev_histogram is not None:
                # compare histograms
                score = cv2.compareHist(prev_histogram, histogram, cv2.HISTCMP_CORREL)
                if score < threshold:
                    cuts.append((frame_index, frame_index / frames_per_second))
                    logging.info(f"[{tape_path} Found potential cut time {frame_index / frames_per_second}")
            prev_histogram = histogram

        frame_index += 1

    cap.release()
    return cuts

if __name__ == "__main__":
    split_tapes(config.JSON_DIR, config.SEGMENT_DIR)   

        
