import argparse
import logging
from pathlib import Path
import segmentation
import config
import timestampExtraction
import extractionFirst
import find_box
import fromTimestamp

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
# MIN_SEGMENT_DURATION = 20

def main():
    p = argparse.ArgumentParser(description="Test Harness for ML Pipeline")
    
    p.add_argument("--tape", type=str, help="full path to the digitized tape for single tape testing")
    
    p.add_argument("--segments", action="store_true", default=False, help="create segments for the digitized tape(s)")

    p.add_argument("--json", action="store_true", default=False, help="if JSONs have already been generated, segment videos with the JSON data")

    p.add_argument("--video", type=str, default=None, help="full path to segmented video for timestamp extraction")
    
    p.add_argument("--extract_timestamp", action="store_true", help="extract timestamps from the segemented videos")

    p.add_argument("--ts_first", action="store_true", help="perform timestamp extraction first")

    # p.add_argument("--end", type=float, default=None, help="segment end, in seconds")
    # p.add_argument("--samples", type=int, default=30, help="number of frames to OCR")
    # p.add_argument("--verbose", action="store_true", help="print every frame's OCR read")
    # p.add_argument("--debug-dir", help="save raw and thresholded crops here for inspection")
    args = p.parse_args()

    if (args.segments):
        if (args.tape): 
            # Process a single tape for testing
            segmentation.process_single_tape(Path(args.tape), 
                segment_dir=config.SEGMENT_DIR, 
                json_dir=config.JSON_DIR,
                scenes_to_json=True, 
                split_tape=args.segments)
        else:
            # Assume processing of all digitized tapes
            segmentation.process_tapes(config.TAPE_DIR, 
                    segment_dir=config.SEGMENT_DIR,
                    json_dir=config.JSON_DIR,
                    scenes_to_json=True, 
                    split_tapes=args.segments)

    if (args.json):
        if (args.tape): 
            # Split the specified tape based on the JSON data 
            tape_name = Path(args.tape).stem
            json_path = (config.JSON_DIR / tape_name).with_suffix(".json")
            segmentation.split_single_tape(json_path, config.SEGMENT_DIR)
        else:
            # Split all the tapes based on the JSON data
            segmentation.split_tapes(config.JSON_DIR, config.SEGMENT_DIR)

    if (args.extract_timestamp):
        if (args.video):
            timestamp_box = find_box.draw_timestamp_box(args.video, 500)
            if (args.ts_first):
                json_path = extractionFirst.extract_tape_timestamps(args.video, config.SEGMENT_DIR, config.JSON_DIR, timestamp_box=timestamp_box)
                response = input("Do you want to perform scene detection and update the segments for this tape? (y/n)").strip().lower()
                detect_cuts = response in ("yes", "y", "true", "1")
                if detect_cuts and json_path is not None:
                    fromTimestamp.split_single_tape(json_path)
            else:
                timestampExtraction.extract_segment_timestamp(args.video, timestamp_box=timestamp_box)
        else:
            video = next((p for p in sorted(config.SEGMENT_DIR.iterdir()) if p.is_file() and p.suffix.lower() == ".mp4"), None)
            timestamp_box = find_box.draw_timestamp_box(video, 300)
            if (args.ts_first):
                # TODO: multiple tape timestamp extraction first
                print("Extract the timestamps from all the tapes")
            else: 
             timestampExtraction.extract_timestamps(config.SEGMENT_DIR)

if __name__ == "__main__":
    main()
