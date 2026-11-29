import numpy as np
import pandas as pd
import logging
import argparse
from pathlib import Path
import os
import json
import videoModels
import config
from jsonHelper import load_json

TAPE_ID_COL = "tape_id"
SEGMENT_ID_COL = "segment_id"
SEGMENT_INDEX_COL = "segment_index"
TIMESTAMP_DATE_COL = "timestamp_date"
NAME_COL = "person"
EST_AGE_COL = "median_est_age"

DAYS_PER_YEAR = 365

log = logging.getLogger("anchor_age")


def load_birthdays(birthdays_json):
    """Load birthdays.json"""

    birthdays = {}
    for date_str, name in load_json(birthdays_json).items():
        if not name:
            log.warning(f"No name found for birthday {date_str}")
            continue

        name = name.lower().strip().replace(" ", "_")
        date = pd.to_datetime(date_str)
        birthdays[name] = date

    return birthdays

def estimate_with_neighbors(df, needs_estimation, correlation):
    for (person, tape), rows in df[needs_estimation].groupby([NAME_COL, TAPE_ID_COL]):
        anchors = df[correlation
                     & (df[NAME_COL] == person)
                     & (df[TAPE_ID_COL] == tape)].sort_values([SEGMENT_INDEX_COL])

        pos = anchors[SEGMENT_INDEX_COL].to_numpy()
        ages = anchors["anchored_age"].to_numpy()
        refs = (anchors[TAPE_ID_COL].astype(str) + ":" +
                anchors[SEGMENT_INDEX_COL].astype(str)).to_numpy()

        for idx, row in rows.iterrows():

            # Find the index i in pos where pos[i-1] < row[SEGMENT_ID_COL] <= pos[i]
            i = np.searchsorted(pos, row[SEGMENT_INDEX_COL], side="left")
            prev = i - 1 if i > 0 else None
            nxt = i if i < len(pos) else None

            if prev is not None:
                df.at[idx, "age_low"] = ages[prev]
                df.at[idx, "neighbor_prev"] = refs[prev]

            if nxt is not None:
                df.at[idx, "age_high"] = ages[nxt]
                df.at[idx, "neighbor_next"] = refs[nxt]

            if prev is not None and nxt is not None:
                df.at[idx, "anchored_age"] = (ages[prev] + ages[nxt]) / 2
                df.at[idx, "age_source"] = "neighbor_average"

            else:
                side = prev if prev is not None else nxt
                if side is not None:
                    df.at[idx, "anchored_age"] = ages[side]
                    df.at[idx, "age_source"] = "neighbor_single_sided"

    return df

def update_jsons(df, json_dir):

    for tape_id, rows in df.groupby(TAPE_ID_COL):
        src = json_dir / f"{tape_id}.json"
        if not src.exists():
            log.warning(f"No tape JSON for {tape_id}! Skipping...")
            continue
        tape = videoModels.Tape.load_tape(Path(src))

        for seg_id, seg_rows in rows.groupby(SEGMENT_ID_COL):
            persons = []
            num_people = 0

            for person, age, source in zip(seg_rows[NAME_COL], seg_rows["final_age"], seg_rows["age_source"]):
                new_person = videoModels.Person(name=person, age=round(age, 2), source=source)
                persons.append(new_person)
                num_people += 1

            if persons:
                people = videoModels.People(persons=persons, number_people=num_people)
                matching_seg = tape.get_segment_by_id(seg_id)
                if matching_seg is not None: 
                    matching_seg.add_people(people)

        tape.save_to_json(src)        


        
def anchor_age(args):

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Get segment_people.csv
    seg_people = pd.read_csv(args.people)

    # In segment_people.csv, get the tape_id, segment_id, person, timestamp_date, and median_est_age columns
    required_columns = [TAPE_ID_COL, SEGMENT_ID_COL, NAME_COL, TIMESTAMP_DATE_COL, EST_AGE_COL]
    missing_columns = [c for c in required_columns if c not in seg_people.columns]
    if missing_columns:
        raise ValueError(f"{args.people} is missing columns: {missing_columns}")

    # Use pandas errors="coerce" if the timestamp_date is unreadable or not present
    seg_people[TIMESTAMP_DATE_COL] = pd.to_datetime(seg_people[TIMESTAMP_DATE_COL], errors="coerce")
    seg_people[EST_AGE_COL] = pd.to_numeric(seg_people[EST_AGE_COL])
    seg_people[SEGMENT_ID_COL] = seg_people[SEGMENT_ID_COL].str.strip()
    # Strip whitespace from "person" column so extra spaces don't affect name matching
    seg_people[NAME_COL] = seg_people[NAME_COL].str.strip().str.lower().str.replace(" ", "_")


    # Correlate the person's name to their birthday using birthdays.json
    # The "person" column in segment_people.csv (name) correlates to the Key(s) in birthdays.json 
    birthdays = load_birthdays(Path(args.birthdays))

    seg_people["birth_date_used"] = pd.to_datetime(seg_people[NAME_COL].map(birthdays))
    matched_birthday = seg_people["birth_date_used"].notna()

    missed_timestamps = seg_people[TIMESTAMP_DATE_COL].isna()
    found_timestamps = seg_people[TIMESTAMP_DATE_COL].notna()

    correlation = found_timestamps & matched_birthday
    # If the row has a timestamp and a matched_birthday, then use the date-anchored age
    seg_people["anchored_age"] = np.where(correlation,
        (seg_people[TIMESTAMP_DATE_COL] - seg_people["birth_date_used"]).dt.days / DAYS_PER_YEAR,
        np.nan)

    seg_people["age_source"] = np.where(correlation, "birthday", "")

    needs_estimation = missed_timestamps & matched_birthday

    if needs_estimation.any():
        seg_people = estimate_with_neighbors(seg_people, needs_estimation, correlation)

    # Create final_age column
    # "final_age" should contain a value for each row
    # "final_age" contains the age value regardless of estimation method: 
    # birthday, neighbor_average, neighbor_single_sided, and visual representation - EST_AGE_COL (estimate_only)
    seg_people["final_age"] = seg_people["anchored_age"].fillna(seg_people[EST_AGE_COL])
    fallback = seg_people["anchored_age"].isna() & seg_people[EST_AGE_COL].notna()
    seg_people.loc[fallback, "age_source"] = "estimate_only"
    seg_people.loc[seg_people["final_age"].isna(), "age_source"] = "none"

    # Calculate the error for age estimation performed by InsightFace's genderage model 
    calc_vs_est = (seg_people["age_source"] == "birthday") & (seg_people[EST_AGE_COL].notna())
    seg_people["age_error"] = np.where(calc_vs_est,
        seg_people[EST_AGE_COL] - seg_people["anchored_age"],
        np.nan)

    if calc_vs_est.any():
        summary = (seg_people.loc[calc_vs_est].groupby(NAME_COL)["age_error"]
                   .agg(n_segments="count",
                        mean_error="mean",
                        mae=lambda e: e.abs().mean())
                    .reset_index())
        summary.to_csv(out / "age_error_summary.csv", index=False)
    
    # Save updated segment_people to csv
    seg_people.to_csv(out / "csv" / "segment_people_ages.csv", index=False)

    # from anchor_eval import evaluate_anchoring

    # Update the tape JSONs
    if (args.json):
        update_jsons(seg_people, Path(args.json))

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--out", default=config.CACHE_CSV_DIR, help="output directory for the updated files")
    p.add_argument("--people", required=config.PEOPLE_CSV, help="path to CSV for labeled people per segment (segment_people.csv)")
    p.add_argument("--birthdays", default=config.BIRTHDAYS_JSON, help="path to birthdays.json")
    p.add_argument("--json", default=config.JSON_DIR, help="path to directory containing tape JSONs")

    p.set_defaults(func=anchor_age)

    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
