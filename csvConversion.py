import json
import pandas as pd
import argparse
from pathlib import Path
import config

def json_to_csv(json_path):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    df = pd.json_normalize(
        data,
        record_path="segments",                      # one row per segment
        meta=["tape_path", "frames_per_second"],     # copy tape-level fields onto each row
        sep="_",                                     # timestamp.date → timestamp_date
    )

    df["duration_sec"] = df["end_sec"] - df["start_sec"]
    df.to_csv(f"{str(Path(json_path).stem)}.csv", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='JSON to CSV')
    parser.add_argument('--json', default=None, type=str, help='Path (string) to JSON')
    parser.add_argument('--all', default=None, type=str, 
        help='Convert all JSONs in JSON_DIR to CSV')

    args = parser.parse_args()
    if (args.json):
        json_path = Path(args.json)
        if (json_path.is_file() and json_path.suffix.lower() == ".json"):
            json_to_csv(args.json)
        else:
            raise RuntimeError(f"Not a valid JSON path: {str(json_path)}")
    if(args.all):
        for item in config.JSON_DIR.iterdir():
            if (item.is_file() and item.suffix.lower() == ".json"):
                print(f"Converting {item.stem} to CSV")
                json_to_csv(item)
                


    