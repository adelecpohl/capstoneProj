import argparse
import logging
from pathlib import Path
import segmentation
import config
import timestampExtraction
import findBox
import csvConversion

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DEFAULT_TIMESTAMP_BOX = (405, 392, 239, 41)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def get_timestamp_box(video: Path, frame: int | None):
    """Let the user draw the timestamp box, prompting for a frame if needed."""
    if frame is None:
        frame = int(input("Enter frame number for timestamp box: "))
    return findBox.draw_timestamp_box(str(video), frame)


# --------------------------------------------------------------------------- #
# Subcommands
# --------------------------------------------------------------------------- #
def cmd_timestamps(args):
    """Extract timestamps from tapes"""
    if args.tape:
        # Single tape
        box = get_timestamp_box(Path(args.tape), args.frame)
        
        json_path = timestampExtraction.extract_tape_timestamps(
            str(args.tape), config.SEGMENT_DIR, config.JSON_DIR)

        if json_path is None:
            log.warning("Timestamp extraction produced no JSON for %s", args.tape)
            return
    else:
        timestampExtraction.extract_timestamps(config.TAPE_DIR, config.SEGMENT_DIR, config.JSON_DIR)

def cmd_segment(args):
    """Detect scenes, write JSON, and split tape(s) into segments."""
    if args.tape:
        json_path = config.JSON_DIR / f"{args.tape.stem}.json"
        if (json_path.is_file()):
            segmentation.split_single_tape(
                json_path,
                config.SEGMENT_DIR,
            )
    else:
        segmentation.split_tapes(
            config.JSON_DIR,
            config.SEGMENT_DIR,
        )


def cmd_split(args):
    """Split tape(s) using previously generated scene JSON."""
    if args.tape:
        json_path = (config.JSON_DIR / args.tape.stem).with_suffix(".json")
        segmentation.split_single_tape(json_path, config.SEGMENT_DIR)
    else:
        segmentation.split_tapes(config.JSON_DIR, config.SEGMENT_DIR)

def cmd_csv(args):
    """Convert tape JSONs to CSV format"""
    if args.json: 
        csvConversion.single_json_to_csv(args.json, args.out)
    else:
        csvConversion.json_to_csv(config.JSON_DIR, args.out)

def cmd_faces(args, extra):
    """Detect and label faces in tape segments"""
    import faceDetection
    faceDetection.main(extra)

def cmd_dates():
    """Create a JSON for the holiday and birthday dates for years 1995-2012"""

def cmd_ages(args):
    import ageSmoothing
    ageSmoothing.anchor_age(args)

def cmd_occasion(args, extra):
    import eventClassification
    eventClassification.main(extra)

def cmd_table(args):
    import buildSegmentTable
    buildSegmentTable.build_segment_table(args)

def cmd_chroma(args):
    import setupChroma
    setupChroma.setup_chroma(args)

# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test harness for ML pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    # timestamps
    t = sub.add_parser("timestamps", help="extract timestamps from segmented videos")
    t.add_argument("--tape", type=Path, help="single tape to process (default: all tapes)")
    t.add_argument("--frame", type=int, help="frame used to draw the timestamp box (prompts if omitted)")
    t.set_defaults(func=cmd_timestamps)

    # segment
    sm = sub.add_parser("segment", help="detect scenes, write JSON, and split tape(s)")
    sm.add_argument("--tape", type=Path, help="single tape to process (default: all tapes)")
    sm.add_argument("--split", action="store_true", help="split into sub-videos")
    sm.set_defaults(func=cmd_segment)

    # split
    sp = sub.add_parser("split", help="split tape(s) using existing scene JSON")
    sp.add_argument("--tape", type=Path, help="single tape to split (default: all tapes)")
    sp.set_defaults(func=cmd_split)

    # convert JSON to CSV
    c = sub.add_parser("csv", help="convert tape JSON to CSV")
    c.add_argument("--json", type=Path, help="single tape JSON to convert to CSV (default: all JSONs)")
    c.add_argument("--out", default=config.CSV_DATA_DIR, type=str, help='Path (string) to CSV output directory')
    c.set_defaults(func=cmd_csv)

    # face detection
    f = sub.add_parser("faces", help="detect faces (flags forwarded to faceDetection.py)")
    f.set_defaults(func=cmd_faces, passthrough=True)

    # create a JSON of holidays and birthday dates
    h = sub.add_parser("dates", help="create JSON for holidays and birthdays")
    h.set_defaults(func=cmd_dates)

    # anchor ages
    a = sub.add_parser("ages", help="anchor ages using birthdays and timestamps")
    a.add_argument("--out", default=config.CACHE_DIR, help="output directory for the updated files")
    a.add_argument("--people", default=config.PEOPLE_CSV, help="path to CSV for labeled people per segment (segment_people.csv)")
    a.add_argument("--birthdays", default=config.BIRTHDAYS_JSON, help="path to birthdays.json")
    a.add_argument("--json", default=config.JSON_DIR, help="path to directory containing tape JSONs")
    a.set_defaults(func=cmd_ages)

    # occassion classification
    o = sub.add_parser("occasion", help="determine the occasion that takes place in the segment")
    o.set_defaults(func=cmd_occasion, passthrough=True)

    # create the segment table with the data from the previous stages
    b = sub.add_parser("table", help="combine the data acquired from the previous pipeline stages")
    b.add_argument("--segments", default=config.COMBO_SEGMENTS_CSV, help="path to combined segments CSV")
    b.add_argument("--labels", default=config.LABELS_CSV, help="path to CSV with truth occasion labels")
    b.add_argument("--predictions", default=config.OCCASION_PREDS_CSV, 
                   help="path to CSV with occasion predictions")
    parser.add_argument("--transcripts", default=config.TRANSCRIPTS_CSV)
    b.add_argument("--faces", default=config.PEOPLE_WITH_AGES_CSV, help="path to CSV with face labels")
    b.add_argument("--out", default=config.CACHE_CSV_DIR, help="directory for outputs")
    b.add_argument("--birthdays", default=config.BIRTHDAYS_JSON, help="path to birthdays.json")
    b.set_defaults(func=cmd_table)

    # setup ChromaDB
    d = sub.add_parser("chroma", help="setup ChromaDB")
    d.add_argument("--table", default=config.SEGMENT_TABLE, help="path to segment table")
    d.add_argument("--clip-embeddings", default=f"{config.CLIP_EMBS_DIR}/embeddings.npz",
                        help="path to CLIP embeddings")
    d.add_argument("--chroma", default=config.CHROMA_DIR, help="directory for ChromaDB")
    d.add_argument("--collection", default=config.COLLECTION_NAME,
                        help="name of ChromaDB collection")
    d.set_defaults(func=cmd_chroma) 

    return parser


def main():
    parser = build_parser()
    args, extra = parser.parse_known_args()

    if extra and not getattr(args, "passthrough", False):
       parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if getattr(args, "passthrough", False):
       args.func(args, extra) 
    else:
        args.func(args)


if __name__ == "__main__":
    main()