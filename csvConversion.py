import json
import pandas as pd
import argparse
from pathlib import Path
import config

def single_json_to_csv(json_path, out):

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
   
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    df = pd.json_normalize(
        data,
        record_path="segments",                      # one row per segment
        meta=["tape_path", "frames_per_second"],     # copy tape-level fields onto each row
        sep="_",                                     # timestamp.date → timestamp_date
    )

    csv_path = out / f"{json_path.stem}.csv"
    df.to_csv(csv_path, index=False)

def json_to_csv(json_dir, out):

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    for item in sorted(Path(json_dir).iterdir()):
        if item.is_file() and item.suffix.lower() == ".json":
            print(f"Converting {item.stem} to CSV")
            single_json_to_csv(item, out)

    combine_csv(out)


def combine_csv(out):

    combo_csv_name = f"combined_segments.csv"
    out_combo_csv = out / combo_csv_name


    combo_csv = pd.concat(
    [pd.read_csv(p) for p in Path(out).glob("*.csv") if p != combo_csv_name],
    ignore_index=True,
    )


    print(f"Creating a CSV of combined segments: {out_combo_csv}")
    combo_csv.to_csv(out_combo_csv, index=False)


def main(argv=None): 
    parser = argparse.ArgumentParser(description='JSON to CSV')
    parser.add_argument('--json', default=None, type=str, help='Path (string) to JSON')
    # parser.add_argument('--all', default=None, type=str, help='Convert all JSONs in JSON_DIR to CSV')

    parser.add_argument('--out', default=config.CSV_DATA_DIR, type=str, help='Path (string) to CSV output directory')
    args = parser.parse_args(argv)

    if (args.json):
        json_path = Path(args.json)
        if (json_path.is_file() and json_path.suffix.lower() == ".json"):
            single_json_to_csv(json_path, args.out)
        else:
            raise RuntimeError(f"Not a valid JSON path: {str(json_path)}")

    else:
        json_to_csv(config.JSON_DIR, args.out)

if __name__ == "__main__":
    main()

                


    