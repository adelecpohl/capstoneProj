import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Optional
import os
from scenedetect import AdaptiveDetector, SceneManager, StatsManager, open_video, split_video_ffmpeg, FrameTimecode
import json
import videoModels

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
MIN_SEGMENT_DURATION = 1.5
KEYFRAME_INTERVAL = 250
ARTIFACT_MAX_CONTENT_VAL = 25
STRONG_CUT_RATIO = 3.7
MIN_CONTENT_VAL = 70

def get_capture(tape_path):
    cap = cv2.VideoCapture(tape_path)
    if not cap.isOpened():
        raise IOError(f"Could not open tape file: {tape_path}")
    return cap   

def process_tapes(tape_dir, **kwargs):

    tape_list = []
    # Find the .mp4 files in the parent directory
    for item in tape_dir.iterdir():
        # list of (frame_index, timestamp_second) to represent sub-video segment start times in each tape
        tape_cuts = []
        if item.is_file() and item.suffix.lower() == ".mp4":
            logging.info(f"Found tape: {item.resolve()}")
            # tape_cuts = detect_tape_cuts(str(item))
            process_single_tape(str(item.resolve()), **kwargs)


def process_single_tape(tape_path, segment_dir=None, json_dir=None, scenes_to_json=True, split_tape=True):
    try:
        cap = get_capture(tape_path)
    except IOError as e:
        logging.error(f"Skipping {tape_path}: {e}")
 
    # Get tape properties
    frames_per_second = cap.get(cv2.CAP_PROP_FPS)   
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logging.info(f"[{tape_path}] total frames = {total_frames}")
    logging.info(f"[{tape_path}] FPS = {frames_per_second}")
    tape_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    tape_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    logging.info(f"[{tape_path}] Tape size (pixels) = {int(tape_width)}x{int(tape_height)}")

    # tape = videoModels.Tape(
    #     tape_path=Path(tape_path), 
    #     tape_id=Path(tape_path).stem,
    #     frames_per_second=frames_per_second, 
    #     width=tape_width,
    #     height=tape_height
    # )

    split_tapes(json_dir, segment_dir)

    # scene_list, stats, metric_keys = find_scenes(tape_path, frames_per_second)

    # if scene_list:
    #     for i, scene in enumerate(scene_list):
    #         start_time, end_time = scene
    #         logging.info(f"Scene {i+1}: Start {start_time.get_timecode()} | End {end_time.get_timecode()}")
    #         tape.add_segment(f"{segment_dir}/{str(Path(tape_path).stem)}-Scene-{i:03d}.mp4", start_sec=start_time.get_timecode(), end_sec=end_time.get_timecode())

    #     if scenes_to_json:
    #         tape.convert_to_dict()
    #         tape_name = Path(tape_path).stem
    #         json_path = (json_dir / tape_name).with_suffix(".json")
    #         tape.save_to_json(json_path)

    #         if split_tape:
    #             # TODO: diff variable than segment_dir
    #             # split_single_tape(segment_dir)
    #             split_single_tape(json_path, segment_dir)


    # tape_cuts = detect_tape_cuts(tape_path, cap, frames_per_second)

def split_tapes(json_dir, segment_dir):
    logging.info("Split all the tapes in the tape directory")
    # Assume that tape JSONs have already been produced
    for item in json_dir.iterdir():
        split_single_tape(item, segment_dir)
    

def split_single_tape(json_path, segment_dir, gen_segment=False):
    tape = videoModels.Tape.load_tape(Path(json_path))
    scene_list, stats, metric_keys = find_scenes(tape.tape_path, tape.frames_per_second)

    key_thresh, key_content = metric_keys
    
    # Detected cut frames
    cut_frames = [start.frame_num for start, _ in scene_list[1:]]
    print(cut_frames)
    # Remove the keyframe artifacts
    cut_frame = filter_keyframe_artifacts(cut_frames, stats, key_content)
    print(f"Cut frames after arifact removal: {cut_frames}")

    # The window of time between the cut and appearance of the timestamp
    lookback_sec = 8
    lookback = int(lookback_sec * tape.frames_per_second)

    tolerance_sec = 0.5
    tolerance = int(tolerance_sec * tape.frames_per_second)

    # List of sorted timestamps from the tape
    sorted_timestamps = tape.timestamps()

    # List of cuts and their corresponding timestamps
    matches = []
    # List of timestamps that did not have a corresponding cut
    unmatched_timestamps = []
    # List of cuts that have a corresponding timestamp 
    used_cuts = set()

    # Match the timestamp to a cut in the tape
    for ts in sorted_timestamps:
        window = [c for c in cut_frames
                  if ts.frame - lookback <= c <= ts.frame + tolerance]
        if window:
            # Grab the latest cut before the timestamp appeared
            cut = max(window)
            print(f"Cut is at {cut}. Appending to matches")
            matches.append((cut, ts, (ts.frame - cut) / tape.frames_per_second))
            used_cuts.add(cut)
        else:
            recovered_cut = recover_cut_for_timestamp(stats, ts.frame, key_thresh, lookback, tolerance, min_ratio=2.5)
            if recovered_cut:
                print(f"Found recovered cut at {recovered_cut}")
                matches.append((recovered_cut, ts, (ts.frame - recovered_cut) / tape.frames_per_second))
                used_cuts.add(recovered_cut)
            else:
                # Timestamp did not have a cut within the window
                unmatched_timestamps.append(ts)

    # Get the unmatched_cuts
    unmatched_cuts = [c for c in cut_frames if c not in used_cuts]
    # Find cuts that did not have a matching timestamp
    alt_cuts = [c for c in unmatched_cuts if cuts_for_missed_ts(stats, c, key_thresh, key_content)]

    if alt_cuts is not None:
        print(f"Alternative cuts with no matching timestamp: {alt_cuts}")
    
    # Update JSON with new segment data
    # Correspond cut and timestamp matches to tape segments
    updated_tape = update_segments(tape, matches)
    update_json(updated_tape, Path(json_path))


    if gen_segment:
        segments = sorted(updated_tape.segments, key=lambda s: s.start_sec)
        scene_list = [
            (FrameTimecode(seg.start_sec, fps=tape.frames_per_second), FrameTimecode(seg.end_sec, fps=tape.frames_per_second))
            for seg in segments
        ]   
        split_video_ffmpeg(str(updated_tape.tape_path), scene_list, output_dir=segment_dir, show_progress=True)



def update_json(tape, json_path):
    tape.convert_to_dict()
    tape.save_to_json(json_path)

def update_segments(tape, matches):

    frames_per_second = tape.frames_per_second
    # Cut frame number indexed by timestamp frame number
    cuts_for_ts = {ts.frame: cut for cut, ts, _ in matches}

    for seg in tape.segments:
        if seg.timestamp and seg.timestamp.frame in cuts_for_ts:
            logging.info(f"Found new cut time for {seg.timestamp.date}")
            seg.start_sec = cuts_for_ts[seg.timestamp.frame] / frames_per_second

    tape.segments.sort(key=lambda s: s.start_sec)
    for i, seg in enumerate(tape.segments):
        if i + 1 < len(tape.segments):
            seg.end_sec = tape.segments[i + 1].start_sec
    return tape

def cuts_for_missed_ts(stats, frame, ratio_key, content_key):
    # Cuts that did not have a matching timestamp
    thresh, content, peak_frame = cut_metrics(stats, frame, ratio_key, content_key)
    passed = thresh >= STRONG_CUT_RATIO and content >= MIN_CONTENT_VAL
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
    print(f"[{tape_path}] Analyzing video...")
    scene_manager.detect_scenes(video, frame_skip=0)
    print([round(c.get_seconds(), 2) for c in scene_manager.get_cut_list()])

    stats.save_to_csv(csv_file=f"{Path(tape_path).stem}_stats.csv")
    # Get the list of detected scenes (tuples of FrameTimecodes)
    scene_list = scene_manager.get_scene_list()
    logging.info(f"[{tape_path}] Detected {len(scene_list)} scenes.")

    # Get the detector metrics 
    metric_keys = get_metric_keys(detector)

    for i, scene in enumerate(scene_list):
        start_time, end_time = scene
        logging.info(f"Scene {i+1}: Start {start_time.get_timecode()} - {start_time.get_frames()}| End {end_time.get_timecode()} - {end_time.get_frames()}")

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
            # logging.info(f"[{tape_path}] Frame size (pixels) = {int(frame_width)}x{int(frame_height)}, channels = {frame_channels}")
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
                # if score > 0.5 * threshold and score < threshold:
                    # logging.warning(f"Frame index {frame_index} for {tape_path} is closer in similiarity")
            prev_histogram = histogram

        frame_index += 1

    cap.release()
    return cuts

if __name__ == "__main__":
    process_tapes()
   

        
