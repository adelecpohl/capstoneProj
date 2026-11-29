from pathlib import Path
from dataclasses import dataclass, field, asdict
import pandas as pd
import numpy as np
import re
import json
import logging
import argparse
import config
from jsonHelper import load_json

OCCASIONS = load_json("occasions")
PEOPLE = load_json("people")

_SONG_RE = re.compile(r"happy birthday,?\s+(?:dear\s+|to\s+)?([a-z]+)")
BIRTHDAY_WINDOW_DAYS = 7 

AGE_STAGES = load_json("age_stages")
AGE_STAGE_GROUPS = AGE_STAGES["edges_years"]
AGE_STAGE_LABELS = AGE_STAGES["labels"]

log = logging.getLogger("build_segment_table")

@dataclass
class Config:
    segments_csv: Path
    labels_csv: Path
    predictions_csv: Path
    transcripts_csv: Path
    faces_csv: Path
    out_path: Path
    birthdays_json: Path

def load_segments(path):      # segment_id, tape_id, video_path, start_s, end_s, ocr_date
    segments_df = pd.read_csv(path)   

    required_columns = ["segment_id", 
                        "segment_path", 
                        "tape_id", 
                        "start_sec", 
                        "end_sec",
                        "timestamp_date"]
    is_missing_column(segments_df, required_columns)
    segments_df["timestamp_date"] = pd.to_datetime(segments_df["timestamp_date"], errors="coerce")

    return segments_df[required_columns]

def load_labels(path):        # segment_id, occasion_true
    labels_df = pd.read_csv(path)

    required_columns = ["segment_id", "occasion"]
    is_missing_column(labels_df, required_columns)

    return labels_df[required_columns]

def load_predictions(path):   # segment_id, occasion_pred, prob_*, pred_source
    predictions_df = pd.read_csv(path)

    required_columns = ["segment_id", "occasion_pred", "pred_source"]
    is_missing_column(predictions_df, required_columns)

    prob_columns = [col for col in predictions_df.columns if col.startswith("prob_")]
    required_columns += prob_columns

    return predictions_df[required_columns]
     
def load_transcripts(path):   # segment_id, transcript ("" when no speech)
    transcript_df = pd.read_csv(path)

    required_columns = ["segment_id", "text"]
    is_missing_column(transcript_df, required_columns) 

    transcript_df = transcript_df.fillna(0.0)

    return transcript_df[required_columns]

def load_faces(path):   # segment_id, person, final_age

    faces_df = pd.read_csv(path)

    required_columns = ["segment_id", "person", "final_age"]
    
    is_missing_column(faces_df, required_columns)

    new_cols = {}
    people = faces_df["person"].unique()
    for name in people:
        slug_name = slugify_name(name)
        person_in_seg = faces_df["person"] == name

        col_has_slug = f"has_{slug_name}"
        new_cols[col_has_slug] = person_in_seg.astype(float)
        col_age_slug = f"age_{slug_name}"
        new_cols[col_age_slug] = faces_df["final_age"].where(person_in_seg)

    faces_df = pd.concat([faces_df[required_columns], pd.DataFrame(new_cols)], axis=1)

    has_name_cols = [c for c in faces_df.columns if c.startswith("has_")]
    age_name_cols = [c for c in faces_df.columns if c.startswith("age_")]

    faces_grouped = faces_df.groupby("segment_id", as_index=False).agg(
        people=("person", ", ".join),
        **{c: (c, "max")   for c in has_name_cols},
        **{c: (c, "first") for c in age_name_cols},
    )

    faces_grouped.to_csv(f"{path.parent}/flags_segment_people_ages.csv")

    return faces_grouped


def is_missing_column(loaded_df, required_columns):

    missing_columns = [c for c in required_columns if c not in loaded_df.columns]
    if missing_columns:
            raise ValueError(f"{loaded_df} is missing columns: {missing_columns}")

                         
def check_unique_ids(df, name):
    dupes = df["segment_id"][df["segment_id"].duplicated()]
    if not dupes.empty:
        raise ValueError(f"{name}: duplicate segment_ids {dupes.tolist()[:5]}")

def merge_all(segments, other_dfs):   # left merges, validate="one_to_one", row-count assert

    table = segments

    # Merge DataFrames
    # on="segment_id" => column names to join on.
    # how="left" => keys from left frame.
    # validate="one_to_one" => check if merge keys are unique
    # in both left and right datasets.

    for other in other_dfs: 
        table = table.merge(other, on="segment_id", how="left", validate="one_to_one")

    return table

def add_date_columns(table):
    # ChromaDB requires numbers for dates

    dates = pd.to_datetime(table["timestamp_date"], errors="coerce")

    table["year"] = dates.dt.year.astype("Int64")
    table["month"] = dates.dt.month.astype("Int64")
    # A timestamp in the format 2001-02-03 becomes 20010203
    # for ChromaDB filtering.
    table["date_int"] = (dates.dt.year * 10000 + dates.dt.month * 100
                         + dates.dt.day).astype("Int64")

    return table

def slugify_name(name):
    # Cleanup the person's name for the column label
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

def load_birthdays(birthdays_json):
    """Load birthdays.json"""

    birthdays = {}
    for date_str, name in load_json(birthdays_json).items():
        if not name:
            log.warning(f"No name found for birthday {date_str}")
            continue

        date = pd.to_datetime(date_str)
        birthdays[name] = date

    return birthdays

def days_from_birthday(d, birth):
    # Find days between date d and the nearest occurence of the birthday
    gaps = []
    # Check the previous year, the same year, and the next year
    for year in (d.year - 1, d.year, d.year + 1):
        try:
            anniversary = birth.replace(year=year)
        except ValueError:                       # Feb 29 in a non-leap year
            anniversary = birth.replace(year=year, day=28)
        # Get the absolute difference in number of days
        gaps.append(abs((d - anniversary).days))
    # Return the minimum number of days difference
    return min(gaps)

def determine_birthday(seg_row, date, birthdays, first_names):

    # Return a tuple (name, source)

    # Check if occasion was classified to be "birthday"
    if seg_row["occasion_pred"] != "birthday":
        return "", ""

    # Check if "Happy Birthday" was sung in the transcript
    for match in _SONG_RE.finditer(str(seg_row.get("text", "")).lower()):
        if match.group(1) in first_names:
            return first_names[match.group(1)], "text"

    # Check if the date is available
    if pd.isna(date):
        return "", "unavailable"
    d = pd.Timestamp(date).normalize()

    def nearest_bday(names):
        bdays_within_window = [(days_from_birthday(d, birthdays[n]), n) for n in names
                  if days_from_birthday(d, birthdays[n]) <= BIRTHDAY_WINDOW_DAYS]
        return min(bdays_within_window, key=lambda pair: pair[0])[1] if bdays_within_window else None

    # Check if the any of the people with available birthdays are in the segment
    person_present = [n for n in birthdays if seg_row.get(f"has_{slugify_name(n)}") == True]

    # Find the person with the nearest birthday
    if (name := nearest_bday(person_present)):
        return name, "date+faces"

    if (name := nearest_bday(birthdays)):
        return name, "date_only"

    return "", "unknown"

def add_age_stages(table):

    for col in [c for c in table.columns if c.startswith("age_")]:
        slug_name = col.removeprefix("age_")
        table[f"stage_{slug_name}"] = pd.cut(table[col], bins=AGE_STAGE_GROUPS,
                                            labels=AGE_STAGE_LABELS,
                                            right=False
                                            ).astype("string").fillna("")


def add_derived_columns(cfg, table):
    # Create columns for integration with ChromaDB

    table = table.copy()
    table = add_date_columns(table)

    birthdays = load_birthdays(cfg.birthdays_json) 

    first_names = {name.split()[0].lower(): name for name in birthdays}

    found_birthdays = [determine_birthday(seg_row, seg_row["timestamp_date"], birthdays, first_names)
                       for (_, seg_row) in table.iterrows()]

    table["found_birthday"] = [name for name, _ in found_birthdays]
    table["found_birthday_source"] = [source for _, source in found_birthdays]

    add_age_stages(table)

    return table

def build_segment_table(args):
    cfg = Config(segments_csv=args.segments, 
                labels_csv=args.labels, 
                predictions_csv=args.predictions, 
                faces_csv=args.faces,
                transcripts_csv=args.transcripts,
                out_path=args.out,
                birthdays_json=args.birthdays)
    
    segments_df = load_segments(cfg.segments_csv)
    labels_df = load_labels(cfg.labels_csv)
    predictions_df = load_predictions(cfg.predictions_csv)
    transcripts_df = load_transcripts(cfg.transcripts_csv)
    faces_df = load_faces(cfg.faces_csv)


    # Create a DataFrame that combines all the data
    table = merge_all(segments_df, 
                            (labels_df, 
                             predictions_df, 
                             transcripts_df, 
                             faces_df))

    table_with_derived = add_derived_columns(cfg, table)

    table_with_derived.to_csv(cfg.out_path / "segment_table.csv")


def main(argv=None):

    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--segments", default=config.COMBO_SEGMENTS_CSV)
    parser.add_argument("--labels", default=config.LABELS_CSV)
    parser.add_argument("--predictions", default=config.OCCASION_PREDS_CSV)
    parser.add_argument("--transcripts", default=config.TRANSCRIPTS_CSV)
    parser.add_argument("--faces", default=config.PEOPLE_WITH_AGES_CSV)
    parser.add_argument("--out", default=config.CACHE_CSV_DIR)
    parser.add_argument("--birthdays", default=config.BIRTHDAYS_JSON)
    
    args = parser.parse_args(argv)

    build_segment_table(args)
    

if __name__ == "__main__":
    main()

