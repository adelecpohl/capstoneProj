import cv2
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

def get_capture(tape_path):
    cap = cv2.VideoCapture(tape_path)
    if not cap.isOpened():
        raise IOError(f"Could not open tape file: {tape_path}")
    return cap   

def process_tapes():
    # Path to parent directory of digitized tapes (.mp4 files)           
    tape_parent_path = Path(//)
    tape_list = []
    # Find the .mp4 files in the parent directory
    for item in tape_parent_path.interdir():
        # list of (frame_index, timestamp_second) to represent sub-video segment start times in each tape
        tape_cuts = []
        if item.is_file() and item.suffix.lower() == ".mp4":
            logging.info(f"Found tape: {item.name}")
            # tape_cuts = detect_tape_cuts(str(item))
            process_single_tape(str(item.name))

            num_cuts = len(cuts)
            num_segments = num_cuts + 1
            logging.info(f"[{item.name}] Detected {num_cuts} tape cuts")
            logging.info(f"[{item.name}] Detected {num_segments}")
            tape_list.append(item.name)


def process_single_tape(tape_path):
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

    find_scenes_and_split(tape_path, frames_per_second, segment_dir)

    # list of (frame_index, timestamp_second) to represent sub-video segment start times in each tape
    tape_cuts = []
    tape_cuts = detect_tape_cuts(tape_path, cap)

    # save the segment data to a JSON
    save_segments_to_json(tape_path, tape_cuts, frames_per_second, total_frames, segment_dir)
    


def find_scenes_and_split(tape_path: str, frames_per_second: float, output_dir: str = "output_scenes"):
    # 1. Open the video file
    video = open_video(tape_path)
    
    # 2. Initialize the SceneManager and add a detector
    # ContentDetector balances fast cuts and camera movement changes
    scene_manager = SceneManager()
    scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=4.0, min_scene_len=(frames_per_second * MIN_SEGMENT_DURATION)))
    
    # 3. Perform scene detection on the video
    print(f"[{tape_path}] Analyzing video...")
    scene_manager.detect_scenes(video)
    
    # 4. Get the list of detected scenes (tuples of FrameTimecodes)
    scene_list = scene_manager.get_scene_list()
    logging.info(f"[{tape_path}] Detected {len(scene_list)} scenes.")
    
    # 5. logging.info out the timecodes for each scene
    for i, scene in enumerate(scene_list):
        start_time, end_time = scene
        logging.info(f"Scene {i+1}: Start {start_time.get_timecode()} | End {end_time.get_timecode()}")
        
    # 6. Optional: Split the video into individual clips
    if scene_list:
        os.makedirs(output_dir, exist_ok=True)
        logging.info(f"Splitting {tape_path} and saving clips to '{output_dir}'...")
        split_video_ffmpeg(tape_path, scene_list, output_dir=output_dir)
        logging.info(f"[{tape_path}] Splitting complete!")


def save_segments_to_json(tape_path, cuts, frames_per_second, total_frames, output_path):
    # segment boundaries - each segment is (start_frame, end_frame)
    boundaries = [0] + [c[0] for c in cuts] + [total_frames]
    segments = []
    for i in range(len(boundaries) - 1):
        start_frame = boundaries[i]
        end_frame = boundaries[i + 1]
        segments.append({
            "segment_index": i,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_time": round(start_frame / frames_per_second, 3),
            "end_time": round(end_frame / frames_per_second, 3)
        })

    data = {
        "tape": tape_path,
        "frames_per_second": frames_per_second,
        "num_segments": len(segments),
        "segments": segments,
    }

    # TODO: output_parent_path for segmented sub-videos 
    output_parent_path = Path.cwd() / "segments" / "json"
    output_parent_path.mkdir(parents=True, exist_ok=True)

    #TODO: add the segment JSON file name
    tape_name = Path(tape_path).stem
    segment_json_path = (output_parent_path / tape_name).with_suffix(".json")

    with open(segment_json_path, "w") as f:
        json.dump(data, f, indent=2)




def detect_tape_cuts(tape_path, cap, sample_every_n_frames=5, threshold=0.6):
# def detect_tape_cuts(tape_path, sample_every_n_frames=5, threshold=0.6):
    # try:
    #     cap = get_capture(tape_path)
    # except IOError as e:
    #     logging.error(f"Skipping {tape_path}: {e}")
 
    # # Get video properties
    # frames_per_second = cap.get(cv2.CAP_PROP_FPS)   
    # total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # logging.info(f"[{tape_path}] total frames = {total_frames}")
    # logging.info(f"[{tape_path}] FPS = {frames_per_second}")
    # tape_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    # tape_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    # logging.info(f"[{tape_path}] Tape size (pixels) = {int(tape_width)}x{int(tape_height)}")

    # Use histogram comparison to determine video segments
    prev_histogram = None
    frame_index = 0
    cuts = [] # list of (frame_index, timestamp_second)

    while True:
        ret, frame = cap.read() # bool, video frame
        if not ret:
            # no frames left in file
            break
        frame_height, frame_width, frame_channels = frame.shape
        logging.info(f"[{tape_path}] Frame size (pixels) = {int(frame_width)}x{int(frame_height)}, channels = {frame_channels}")
        if frame_index % sample_every_n_frames == 0:
            # start with sample_every_n_frames = 5 and increase, if needed
            # start with threshold = 0.6 and decrease, if needed
            hsv = cv2.cvtColor(frame, COLOR_BGR2HSV)
            # calculate the histogram
            histogram = cv2.calcHist([hsv], [0, 1], None, [180, 256], [0, 180, 0, 256])
            cv2.normalize(histogram, histogram).flatten()

            if prev_histogram is not None:
                # compare histograms
                score = cv2.compareHist(prev_histogram, histogram, cv2.HISTCMP_CORREL)
                if score < threshold:
                    cuts.append(frame_index, frame_index / frames_per_second)
                if score > 0.5 * threshold:
                    logging.warning(f"Frame index {frame_index} for {tape_path} is closer in similiarity")
            prev_histogram = histogram

        frame_index += 1

    cap.release()
    return cuts


   

        
