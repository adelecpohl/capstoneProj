import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import subprocess
import logging
import argparse
import re
import config
from jsonHelper import load_json

import numpy as np
import pandas as pd
import cv2
import torch
from PIL import Image
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

import clip
import whisper
from pydub import AudioSegment


TAPE_ID_COL = "tape_id"
TAPE_PATH_COL = "tape_path"
SEGMENT_INDEX_COL = "segment_index"
SEGMENT_PATH_COL = "segment_path"
SEGMENT_ID_COL = "segment_id"
TIMESTAMP_DATE_COL = "timestamp_date"
START_SEC_COL = "start_sec"
END_SEC_COL = "end_sec" 
OCCASION_COL = "occasion"

FEATURE_GROUPS = load_json("feature_groups")
OCCASIONS = load_json("occasions")
KEYWORDS = load_json("keywords")

# Held-out test tapes. They are removed before cross-validation and never used to
# choose a feature set or C. Must match the tape_id values in the segments CSV.

TAPE_SPLIT = load_json("tape_split")
TEST_TAPES = tuple(TAPE_SPLIT["test"])

# Tapes that continue the same event (they share a recording day) must land in the
# same CV fold. Otherwise the same day's footage is on both sides of a fold and the
# CV score is inflated. 

TAPE_GROUP = TAPE_SPLIT["train_groups"]
TRAIN_TAPES = tuple(TAPE_GROUP)

# Regularization strengths to try. Small C = strong regularization.
# Spaced by factors of 10 because C matters on a log scale.
C_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)

# Feature-set ablations, in the order they are reported
FEATURE_SET_ABLATIONS = (
    ("image",),
    ("image", "date"),
    ("image", "date", "text"),
)

CHUNK_AUDIO_SEC = 6000
WHISPER_SAMPLE_RATE = 16000

log = logging.getLogger("event_classification")
_WHISPER_MODEL = None


### Config Class ###
@dataclass
class Config:
    truth_csv: Path

    cache_dir: Path
    model_name: str = "ViT-B/32"

    # Use 16 frames from each segment to each segment has equal weight and bounded compute
    num_frames_sampled: int = 16

    skip_edge_seconds: float = 2.0

    test_tapes: tuple = TEST_TAPES

    # Create a seed value for randomness consistency
    seed: int = 42

    cv_n_splits: int = 4
    
def load_truth_data(config):
    truth_data = pd.read_csv(config.truth_csv)

    # In the truth file, get the tape_id, segment_id, person, timestamp_date, and median_est_age columns
    required_columns = [SEGMENT_ID_COL, TIMESTAMP_DATE_COL, START_SEC_COL, END_SEC_COL, OCCASION_COL]
    missing_columns = [c for c in required_columns if c not in truth_data.columns]
    if missing_columns:
        raise ValueError(f"{config.truth_csv} is missing columns: {missing_columns}")
    
    truth_data[TIMESTAMP_DATE_COL] = pd.to_datetime(truth_data[TIMESTAMP_DATE_COL], errors="coerce")
    
    truth_data[OCCASION_COL] = truth_data[OCCASION_COL].str.strip().str.lower()
    # Find rows that are missing an "occasion" value
    missing_occasion = truth_data[truth_data[OCCASION_COL].isna() | (truth_data[OCCASION_COL] == "")]

    if not missing_occasion.empty:
        raise ValueError(f"Unlabeled occasion for segments: {missing_occasion[SEGMENT_PATH_COL].tolist()}")\

    # Find rows that do not have an occasion value that corresponds to one in config.OCCASIONS
    unknown_occasions = truth_data[~truth_data[OCCASION_COL].isin(OCCASIONS)]

    if not unknown_occasions.empty:
        raise ValueError("Labels not in OCCASIONS:\n"
                         + unknown_occasions[[SEGMENT_ID_COL, OCCASION_COL]].to_string(index=False))

    if truth_data[SEGMENT_ID_COL].duplicated().any():
        raise ValueError(f"Duplicate segment_id values in {config.truth_csv}")

    
    return truth_data

def sample_times(start_sec, end_sec, num_frames):

    step = (end_sec - start_sec) / num_frames
    return [start_sec + k * step for k in range(num_frames)]



def iter_frames(video_path, num_frames, start_sec=0.0, end_sec=None, edge_seconds=2.0):
    """Yield (timestamp_sec, BGR frame) every `sample_interval_sec` seconds.
    By default reads the whole file (one pre-cut clip per segment).
    start_sec / end_sec are only needed when reading part of a longer file.
    Reads frames in order with grab(), which skips decoding the frames we
    don't sample, so it's much faster than decoding every frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video_path}")
    
    try:
        if end_sec is None:
            fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if frame_count <= 0:
                raise ValueError(f"Can't determine the length of {video_path}")
            end_sec = (frame_count / fps ) - edge_seconds

        for t in sample_times((start_sec + edge_seconds), end_sec, num_frames):
            
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)   # jump to a specific time
            ok, frame = cap.retrieve()
            if ok:
                yield t, frame
    finally:
        cap.release()

def load_clip(config):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(config.model_name, device=device)
    model.eval()

    return device, model, preprocess


def load_segments(tape_csv):
    # Get the tape CSV with segments (same data as tape JSON)
    df_segments = pd.read_csv(tape_csv)
    # required_columns = [TAPE_ID_COL, SEGMENT_ID_COL, TIMESTAMP_DATE_COL, SEGMENT_PATH_COL]

    df_segments[TIMESTAMP_DATE_COL] = pd.to_datetime(df_segments[TIMESTAMP_DATE_COL], errors="coerce")

    return df_segments.sort_values([TAPE_ID_COL, SEGMENT_ID_COL]).reset_index(drop=True)
    

@torch.no_grad()
def embed_segments(model, preprocess, config, df, device, batch_size=16):
    cache_dir = Path(config.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    segment_embeddings, failed = [], []
    for k, seg in enumerate(df.itertuples(index=False), 1):

        images = []
        for t, frame in iter_frames(seg.segment_path, config.num_frames_sampled, 0, None, config.skip_edge_seconds):

            # Covert frame to RGB for CLIP
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            images.append(preprocess(Image.fromarray(rgb)))

        if not images:
            failed.append(seg.segment_id)
            segment_embeddings.append(np.full(512, np.nan, dtype=np.float32))
            continue

        images = torch.stack(images)
        image_features = []
        for i in range(0, len(images), batch_size):
            img_feat = model.encode_image(images[i:i + batch_size].to(device)).float()
            # L2 normalization (p=2) for embeddings along feature dimension (dim=1)
            image_features.append(F.normalize(img_feat, p=2, dim=1))
        image_features = torch.cat(image_features)

        seg_emb = F.normalize(image_features.mean(dim=0), p=2, dim=-1)
        segment_embeddings.append(seg_emb.cpu().numpy())

    if failed:
        log.warning(f"No frames extracted for {len(failed)} segments: {failed}")
    
    X = np.stack(segment_embeddings)
    np.savez(config.cache_dir / "clip_embeddings" / "embeddings.npz", X=X, segment_id=df[SEGMENT_ID_COL].to_numpy(dtype=str))

    return X


def cmd_extract(args):
    
    cfg = Config(truth_csv=args.truth, cache_dir=Path(args.cache))

    device, model, preprocess = load_clip(cfg)

    df_segments = load_segments(Path(args.segments))

    X = embed_segments(model, preprocess, cfg, df_segments, device)


def load_holiday_dates(holidays_json):
    """Load JSON for holiday dates"""
    with open(holidays_json) as f:
        raw_year = json.load(f)

    rows = [(pd.Timestamp(date_str), name) 
            for year, days in raw_year.items()
            for date_str, name in days.items()]
    
    return(pd.DataFrame(rows, columns=["date", "name"])
           .sort_values("date")
           .reset_index(drop=True))

def date_features_qual(args):

    df_holidays = load_holiday_dates(Path(args.json))

    df_tape_segs = load_segments(Path(args.segments))

    names_by_date = df_holidays.set_index("date")["name"].to_dict()

    has_timestamps = df_tape_segs[TIMESTAMP_DATE_COL].notna()

    segs_w_timestamps = df_tape_segs.loc[has_timestamps, TIMESTAMP_DATE_COL]


    df_tape_segs["matching_holiday"] = segs_w_timestamps.map(names_by_date)


    df_tape_segs.to_csv(f"test_json/{Path(args.segments).stem}_holidays.csv")

    return df_tape_segs

def signed_days_to_nearest(seg_date, event_dates):
    """Days from the nearest event to seg_date: negative = before it, positive = after."""
    diffs = (seg_date - event_dates).days
    return int(diffs[np.abs(diffs).argmin()])

def holiday_features(seg_ts_date, event_dates, window=3):
    # For the timestamp dates within a tape, determine closeness to a holiday date
    # Return a tuple - (closeness, signed)
    # closeness = 1 on the day; closeness = 0 at +/- window days
    # signed: (-1, 1) to indicate before vs after the date 

    if pd.isna(seg_ts_date):
        # No timestamp date for segement
        return 0.0, 0.0
    days_signed = signed_days_to_nearest(seg_ts_date, event_dates)

    closeness = max(0.0, 1 - (abs(days_signed) / window))
    signed = np.clip(days_signed, -window, window) / window
    return closeness, signed

def date_features_quant(df_segs, hol_json, window=3):
    # Called from cmd_alignment
    df_holidays = load_holiday_dates(Path(hol_json))

    seg_ts_dates = df_segs[TIMESTAMP_DATE_COL]
    cols = {}

    for group, names in FEATURE_GROUPS.items():
        event_dates = pd.DatetimeIndex(df_holidays.loc[df_holidays["name"].isin(names), "date"])
        # A list of touples 
        pairs = [holiday_features(d, event_dates, window) for d in seg_ts_dates]

        cols[f"{group}_close"] = [p[0] for p in pairs]
        cols[f"{group}_signed"] = [p[1] for p in pairs]

    cols["ts_date_missing"] = seg_ts_dates.isna().astype(float)

    return pd.DataFrame(cols, index=df_segs.index)

def load_text_features(text_features_csv, segment_ids):
    """Load the per-segment text features written by match_transcripts, in the
    same row order as segment_ids. Segments without a row count as no speech."""
    df_text = pd.read_csv(text_features_csv, index_col=SEGMENT_ID_COL)
    # df_text.index = df_text.index.astype(str)
    # aligned = df_text.reindex(pd.Series(segment_ids).astype(str))
    
    aligned = df_text.reindex(pd.Series(segment_ids))

    missing = aligned.isna().any(axis=1)
    if missing.any():
        log.warning(f"{missing.sum()} segments have no text-feature row; treating them as "
                    f"no speech. First few: {list(aligned.index[missing][:5])}")

    return aligned.fillna(0.0).reset_index(drop=True)

def cv_groups(tape_ids):
    """Groups for cross-validation: the event group from TAPE_GROUP, else the tape itself."""
    tape_ids = pd.Series(tape_ids).astype(str)
    return tape_ids.map(TAPE_GROUP).fillna(tape_ids).to_numpy()

def build_features(img_X, date_df, text_df=None, feature_sets=("image", "date")):
    """Join image and date features side by side: (n, 512) + (n, 12) -> (n, 524).
    Also returns column names so model weights can be read later."""
    
    # if len(clip_X) != len(date_df):
    #     raise ValueError(f"Row mismatch: {len(clip_X)} embeddings vs {len(date_df)} date rows")

    parts = {"image": img_X, "date": date_df, "text": text_df}
    # Join the clip_X, data_df, and text_df (if provided) arrays side by side
    combined_features = np.hstack([np.asarray(parts[name], dtype=np.float32) for name in feature_sets])
    
    names = [f"feature_{i}" for i in range(combined_features.shape[1])] 

    return combined_features, names

def make_head(C, seed):
    # Create the lightweight classification head

    # StandardScaler + LogisticRegression
    # StandardScaler rescales each column to have a mean=0 and std_dev=1
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed),
    )
    return pipeline


def print_detailed_report(title, y, predictions, labels):
    print(f"\n=== {title} ===")
    print(f"macro-F1: {f1_score(y, predictions, labels=labels, average='macro', zero_division=0):.3f}")
    print(classification_report(y, predictions, labels=labels, zero_division=0))
    print(pd.crosstab(pd.Series(y, name="true"), pd.Series(predictions, name="predicted")).to_string())


def oof_probabilities(cfg, X_train, y_train, groups, C, cv):
    head = make_head(C, cfg.seed)
    probs = cross_val_predict(head, X_train, y_train, groups=groups, cv=cv,
                              method="predict_proba")
    classes = np.unique(y_train)   # cross_val_predict orders columns this way
    return probs, classes


def final_test_probabilities(cfg, segment_id, img_X, date_df, text_df, is_test_tape, y_train, best_features, best_C):

    # Same feature set as the winning ablation, for every segment
    X, _ = build_features(img_X, date_df, text_df, feature_sets=best_features)

    segment_embeddings_dir = cfg.cache_dir / "segment_embeddings"
    segment_embeddings_dir.mkdir(parents=True, exist_ok=True)
    np.savez(segment_embeddings_dir / "segment_embeddings.npz", 
             segment_id=segment_id)

    
    X_train, X_test = X[~is_test_tape], X[is_test_tape]
    # y_train = df.loc[~is_test, "occasion"].to_numpy()

    # Fit once on the whole training pool, with the chosen C
    final_head = make_head(best_C, cfg.seed).fit(X_train, y_train)

    test_probs = final_head.predict_proba(X_test)   # [n_test_segments, n_classes]
    test_classes = final_head.classes_              # column order of test_probs

    return X, test_probs, test_classes     # df[is_test], df[~is_test]


def run_ablations(cfg, img_X, date_df, text_df, y, groups, zs_pred=None, c_grid=C_GRID):
    """Cross-validate every (feature set, C) pair on the training pool.

    All configurations use the SAME folds, so their scores are directly comparable.
    Predictions are pooled out-of-fold predictions: every segment is predicted by a
    model that never saw its event group during training."""

    n_groups = len(np.unique(groups))
    # 
    n_splits = min(cfg.cv_n_splits, n_groups)
    if n_splits < 2:
        raise ValueError(f"Need at least 2 CV groups, found {n_groups}")

    # Compute the folds once and reuse them for every configuration
    folds = list(GroupKFold(n_splits=n_splits).split(img_X, y, groups))
    all_classes = set(y)
    for k, (tr, va) in enumerate(folds):
        unseen = sorted(all_classes - set(y[tr]))
        print(f"fold {k}: validate on groups {sorted(set(groups[va]))} "
              f"({len(va)} segments); classes missing from training: {unseen or 'none'}")

    # Score only the classes that actually occur in the training pool
    labels = sorted(all_classes)
    rows, per_class, oof_preds = [], {}, {}

    def config_key(features, C):
        """Dict key for a configuration. Zero-shot has no C; NaN can't be used as a key."""
        return (features, None if pd.isna(C) else float(C))
    
    def record(features, C, predictions):
        macro = f1_score(y, predictions, labels=labels, average="macro", zero_division=0)
        rows.append({"features": features, "C": C, "macro_f1": macro})
        key = config_key(features, C)
        per_class[key] = f1_score(y, predictions, labels=labels,
                                            average=None, zero_division=0)
        # Out-of-fold predictions
        oof_preds[key] = predictions

    # Baseline: zero-shot CLIP needs no training, so there is no C and no folds
    if zs_pred is not None:
        record("zero-shot", np.nan, zs_pred)

    for fs in FEATURE_SET_ABLATIONS:
        if "text" in fs and text_df is None:
            log.warning("No text features loaded; skipping the image+date+text ablation")
            continue

        X, _ = build_features(img_X, date_df, text_df, feature_sets=fs)
        name = "+".join(fs)
        for C in c_grid:
            # Predict with cross validation
            # Each fold calls pipe.fit on the training tapes, which fits the scaler and then the classifier
            # pipe.predict is called on the validation tapes - 
            # transforms with the scaler and then predicts
            predictions = cross_val_predict(make_head(C, cfg.seed), X, y, cv=folds)
            record(name, C, predictions)
            log.info(f"{name:<18} C={C:<7g} macro-F1={rows[-1]['macro_f1']:.3f}")

    results = pd.DataFrame(rows)

    # Table 1: macro-F1 for every C (rows) and feature set (columns)
    trained = results.dropna(subset=["C"])
    print("\n=== Macro-F1 by C and feature set (cross-validated, training tapes only) ===")
    print(trained.pivot(index="C", columns="features", values="macro_f1")
          .reindex(columns=["+".join(fs) for fs in FEATURE_SET_ABLATIONS
                            if "+".join(fs) in set(trained["features"])])
          .round(3).to_string())

    # Best C per feature set
    best = results.loc[results.groupby("features", sort=False)["macro_f1"].idxmax()]
    print("\n=== Best C per feature set ===")
    print(best.round(3).to_string(index=False))

    for _, row in best.iterrows():
        if not np.isnan(row["C"]) and row["C"] in (min(c_grid), max(c_grid)):
            log.warning(f"Best C for {row['features']} is at the edge of C_GRID ({row['C']}); "
                        f"try extending the grid in that direction")

    # Table 2: per-class F1 for each feature set at its best C. Shows which classes
    # the date and text features help.
    per_class_df = pd.DataFrame(
        {row["features"]: per_class[config_key(row["features"], row["C"])] for _, row in best.iterrows()},
        index=labels,
    )
    support = pd.Series(y).value_counts().reindex(labels).fillna(0).astype(int)
    per_class_df.insert(0, "support", support)
    print("\n=== Per-class F1 at each feature set's best C ===")
    print(per_class_df.round(3).to_string())

    # Detailed report for the overall best trained configuration
    top = best.dropna(subset=["C"]).sort_values("macro_f1", ascending=False).iloc[0]
    top_C = float(top["C"])
    top_features = tuple(top["features"].split("+"))     # "image+date" -> ("image", "date")
    print_detailed_report(f"Best configuration: {top['features']}, C={top_C:g}",
                          y, oof_preds[config_key(top["features"], top_C)], labels)

    # Get the out-of-fold probabilities
    # Use the best value of C
    
    top_X, _ = build_features(img_X, date_df, text_df, feature_sets=top_features)
    oof_probs, oof_classes = oof_probabilities(cfg, top_X, y, groups, top_C, cv=folds)

    # Save for the report
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(cfg.cache_dir / "csv" / "ablation_results.csv", index=False)
    per_class_df.to_csv(cfg.cache_dir / "csv" / "ablation_per_class_f1.csv", index_label="occasion")
    log.info(f"Saved ablation tables to {cfg.cache_dir}")

    return top_X, top_C, top_features, oof_probs, oof_classes

def predictions_frame(df_part, probs, classes, source):
    out = pd.DataFrame({"segment_id": df_part["segment_id"].to_numpy()})
    out["occasion_pred"] = classes[probs.argmax(axis=1)]
    out["pred_confidence"] = probs.max(axis=1)
    for i, c in enumerate(classes):
        out[f"prob_{c}"] = probs[:, i]
    out["pred_source"] = source
    return out

def save_predictions(cfg, df_train, oof_probs, oof_classes,
                     df_test, test_probs, test_classes):
    # Both models must use the same class columns in the same order
    if list(oof_classes) != list(test_classes):
        raise ValueError(f"Class order differs: {oof_classes} vs {test_classes}")

    preds = pd.concat([
        predictions_frame(df_train, oof_probs, oof_classes, "oof"),
        predictions_frame(df_test, test_probs, test_classes, "test"),
    ], ignore_index=True)

    if preds["segment_id"].duplicated().any():
        raise ValueError("A segment_id appears in both train and test predictions")

    # out_path = Path("csv/outputs/occasion_predictions.csv")
    # out_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(cfg.cache_dir / "csv" / "occasion_predictions.csv", index=False, float_format="%.4f")
    print(f"Wrote {len(preds)} rows to {cfg.cache_dir / "csv"}")

def cmd_alignment(args):
    df_tape_segs = load_segments(Path(args.segments))

    cfg = Config(truth_csv=args.truth, cache_dir=Path(args.cache))
    df_truth = load_truth_data(cfg)


    df_truth = df_truth[[SEGMENT_ID_COL, OCCASION_COL]]

    # Merge the segment data with the truth data that has the occassion

    df_segs_labels = df_tape_segs.merge(df_truth, on=SEGMENT_ID_COL, how="inner")

    # Get the CLIP embeddings
    with np.load(cfg.cache_dir / "clip_embeddings" / "embeddings.npz") as embs:
        X_all, seg_ids = embs["X"], embs["segment_id"]

    # Match the rows of df_segs_labels to the rows of the embeddings
    row_of = pd.Series(np.arange(len(seg_ids)), index=seg_ids)
    # Find the labeled segments that do not have cached embeddings
    not_embedded = ~df_segs_labels[SEGMENT_ID_COL].isin(row_of.index)
    if not_embedded.any():
        log.warning(f"{not_embedded.sum()} labeled segments have no cached embedding; dropping them")
        df_segs_labels = df_segs_labels[~not_embedded].reset_index(drop=True)
        
    clip_X_all = X_all[row_of.loc[df_segs_labels[SEGMENT_ID_COL]].to_numpy()]

    failed_embs = np.isnan(clip_X_all).any(axis=1)
    if failed_embs.any():
        log.warning(f"Dropping {failed_embs.sum()} segments with failed embeddings")
    successful_embs = ~failed_embs
    df_segs_labels = df_segs_labels[successful_embs].reset_index(drop=True)
    clip_X_all = clip_X_all[successful_embs]


    is_test_tape = df_segs_labels[TAPE_ID_COL].isin(cfg.test_tapes).to_numpy()
    if not is_test_tape.any():
        raise ValueError(f"None of the test tapes {cfg.test_tapes} appear in the data")
    
    # Create a Dataframe containing segments that are on training tapes
    df_train = df_segs_labels[~is_test_tape].reset_index(drop=True)
    # Create a Dataframe containing segments that are on test tapes
    df_test = df_segs_labels[is_test_tape].reset_index(drop=True)
    
    log.info(f"Holding out {cfg.test_tapes}."
            f"Cross-validating will be peformed with {sorted(df_train[TAPE_ID_COL].unique())}")
    clip_X = clip_X_all[~is_test_tape]
    

    # Get the Date features
    df_hol_feat_all = date_features_quant(df_segs_labels, args.json, window=3)
    df_hol_feat = df_hol_feat_all[~is_test_tape].reset_index(drop=True)   
    
    # Get the Text features
    df_text = None
    if args.text_features and Path(args.text_features).exists():
        df_text_all = load_text_features(args.text_features, df_segs_labels[SEGMENT_ID_COL])
        df_text = df_text_all[~is_test_tape].reset_index(drop=True)
    else:
        log.warning(f"Text features file not found ({args.text_features}); "
                    f"run matc _transcripts first to include the text ablation")

    # Zero-shot baseline with CLIP (optional)
    zs_all = zs_predict = None
    if args.prompts and Path(args.prompts).exists():
        prompts = load_json(args.prompts)
        device, model, _ = load_clip(cfg)
        zs_all, _, _ = zero_shot_predict(model, device, prompts, clip_X_all)
        zs_all = np.asarray(zs_all)
        zs_predict = zs_all[~is_test_tape]
    
    # Truth output class 
    y = df_train[OCCASION_COL].to_numpy()

    # Groups for cross-validation
    groups = cv_groups(df_train[TAPE_ID_COL])

    top_X, top_C, top_features, oof_probs, oof_classes = run_ablations(
        cfg, clip_X, df_hol_feat, df_text, y, groups, zs_pred=zs_predict)

    X_all, test_probs, test_classes = final_test_probabilities(
                                            cfg, 
                                            seg_ids, 
                                            clip_X_all, 
                                            df_hol_feat_all, 
                                            df_text_all,
                                            is_test_tape, 
                                            y, 
                                            top_features, 
                                            top_C)

    save_predictions(
        cfg, df_train, oof_probs, oof_classes, df_test, test_probs, test_classes)
    
    save_monte_carlo_inputs(cfg, df_segs_labels, X_all, zs_all)
    
def save_monte_carlo_inputs(cfg, df_all, X_all, zs_all=None):
    """Inputs for monte_carlo.py: one row per labeled segment on ALL tapes,
    with the reported feature set and (optionally) zero-shot predictions."""
    if len(df_all) != len(X_all) or (zs_all is not None and len(zs_all) != len(df_all)):
        raise ValueError("df_all, X_all and zs_all must be row-aligned")

    train_groups = load_json("tape_split")["train_groups"]
    mc_group = {**train_groups, "2446683-04": "g2004", "2446683-14": "g2004"}

    out = pd.DataFrame({
        "segment_id": df_all[SEGMENT_ID_COL].astype(str).to_numpy(),
        "tape_id": df_all[TAPE_ID_COL].to_numpy(),
        "occasion_true": df_all[OCCASION_COL].to_numpy(),
    })
    if zs_all is not None:
        out["occasion_zeroshot"] = zs_all
    out["mc_group"] = out["tape_id"].map(mc_group).fillna(out["tape_id"])

    out_dir = Path(cfg.cache_dir) / "montecarlo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "mc_segments.csv", index=False)
    np.savez(out_dir / "segment_features.npz", segment_id=out["segment_id"].to_numpy(), X=X_all)
    log.info(f"Wrote Monte Carlo inputs: {len(out)} segments, "
             f"{out['mc_group'].nunique()} groups -> {out_dir}") 

@torch.no_grad()
def build_class_text_embs(model, device, prompts, classes=None):

    # Occassion classes
    occ_classes = classes or list(prompts.keys())

    text_embeddings = []

    for occ in occ_classes:
        texts = [d for d in prompts[occ]]

        text_tokens = clip.tokenize(texts).to(device)
        txt_feat = model.encode_text(text_tokens).float()
        text_feature = (F.normalize(txt_feat, p=2, dim=1))
        text_emb = F.normalize(text_feature.mean(dim=0), p=2, dim=-1)

        text_embeddings.append(text_emb.cpu().numpy())

    T = np.stack(text_embeddings)

    return T, occ_classes


def zero_shot_predict(model, device, prompts, image_embeddings, classes=OCCASIONS):
    """Zero-shot CLIP: predict the class whose averaged prompt embedding is most
    similar to each segment's image embedding. Returns (labels, probs, classes)."""
    missing = set(classes) - set(prompts)
    if missing:
        raise ValueError(f"No prompts for: {sorted(missing)}")

    text_embeddings, occasion_classes = build_class_text_embs(
        model, device, prompts, classes=list(classes))

    X = image_embeddings / np.linalg.norm(image_embeddings, axis=1, keepdims=True)
    scores = X @ text_embeddings.T          # cosine similarities, [n_segments, n_classes]
    pred_idx = scores.argmax(axis=1)

    logits = scores * model.logit_scale.exp().item()
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)

    return np.array([occasion_classes[i] for i in pred_idx]), probs, occasion_classes


def cmd_text(args):

    cfg = Config(truth_csv=args.truth, cache_dir=Path(args.cache))
    device, model, preprocess = load_clip(cfg)

    prompts = load_json(args.prompts)


    with np.load(cfg.cache_dir / "clip_embeddings" / "embeddings.npz") as embs:
        image_embeddings, seg_ids = embs["X"], embs["segment_id"]
    zs_labels, probs, occasion_classes = zero_shot_predict(model, device, prompts, image_embeddings)


    pred_df = pd.DataFrame({
        "segment_id": seg_ids,
        "zs_pred": zs_labels,
        "zs_conf": probs.max(axis=1),
    })

    # Evaluate against hand labels
    truth = load_truth_data(cfg)               # segment_id, tape_id, occasion
    merged = truth.merge(pred_df, on="segment_id", how="inner")
    print(f"Matched {len(merged)} of {len(truth)} labeled segments")
    print(classification_report(merged["occasion"], merged["zs_pred"],
                                labels=occasion_classes, zero_division=0))
    print("Macro-F1:", f1_score(merged["occasion"], merged["zs_pred"],
                                labels=occasion_classes, average="macro"))

    pred_df.to_csv(cfg.cache_dir / "zeroshot_predictions.csv", index=False)
    return pred_df

def get_whisper_model(model_name="small"):

    # Define the Whisper Model
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Whisper '{model_name}' on {device}")
        _MODEL = whisper.load_model(model_name, device=device)
    return _MODEL


def get_audio(tape_path, out_dir):

    # Get audio from the tape
    # out_dir.mkdir(parents=True, exist_ok=True)

    # Convert audio to .wav format
    tape_audio_path = out_dir / f"{tape_path.stem}.wav"

    if not tape_audio_path.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tape_path),
                        "-vn", "-ac", "1", "-ar", "16000", str(tape_audio_path)],
                        check=True,
                        )
    return tape_audio_path

def chunk_transcribe(model, tape_audio_path, chunk_sec=CHUNK_AUDIO_SEC):

    audio = whisper.load_audio(str(tape_audio_path))
    chunk = chunk_sec * WHISPER_SAMPLE_RATE
    audio_segments = []

    for start in range(0, len(audio), chunk):
        # The piece of audio for this chunk
        piece = audio[start:start + chunk]
        # The start time in seconds for this chunk
        offset = start / WHISPER_SAMPLE_RATE
        result = model.transcribe(
            piece,
            language="en",                     # skip language detection
            fp16=torch.cuda.is_available(),    # fp16 only works on GPU
            condition_on_previous_text=False,  # fewer repeated/hallucinated lines on long noisy audio
        )
        for s in result["segments"]:
            s["start"] += offset
            s["end"] += offset
            audio_segments.append(s)

    return audio_segments

def transcription_to_csv(transcription, transcript_csv, tape_id):

    # Convert audio date to pandas DF

    # "transcription" is a list of dictionaries - 
    # each short stretch of speech is a dictionary
    df_transcript = pd.DataFrame(
        [{"tape_id": tape_id, 
        "start_s": t["start"], 
        "end_s": t["end"],
        "text": t["text"].strip(),
        "no_speech_prob": t["no_speech_prob"],
        "avg_logprob": t["avg_logprob"]} for t in transcription]
    )

    df_transcript.to_csv(transcript_csv, index=False)

    return

def cmd_transcribe(args):

    tape_dir = Path(args.tapes)
    tapes = sorted(p.resolve() for p in tape_dir.iterdir()
                       if p.is_file() and p.suffix.lower() == ".mp4")

    out = Path(args.out)
    transcript_dir = out / "transcripts"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    whisp_model = get_whisper_model()

    if not tapes:
        logging.warning(f"No .mp4 tapes found in {tape_dir}")
        return
    
    done, failed = [], [] 
    for k, tape_path in enumerate(tapes, 1):
        tape_id = tape_path.stem

        log.info(f"[{k}/{len(tapes)}] Transcribing {tape_id}")
        try:
            tape_audio_path = get_audio(tape_path, audio_dir)
            transcript_csv = transcript_dir / f"transcript_{tape_id}.csv"
            if not transcript_csv.exists():
                audio_segments = chunk_transcribe(whisp_model, tape_audio_path)
                transcription_to_csv(audio_segments, transcript_csv, tape_id)
            done.append(tape_id)
        except Exception as e:
            # Transcription failure 
            log.error(f"Failed on {tape_id}: {e}")
            failed.append(tape_id)

    return 

def get_transcript_features(text):

    lower = text.str.lower()
    patterns = {name: re.compile("|".join(rf"\b{re.escape(p)}s?\b" for p in phrases))
                for name, phrases in KEYWORDS.items()}
    feats = pd.DataFrame(
        {name: lower.str.contains(pat).astype(float) for name, pat in patterns.items()},
        index=text.index,
    )
    
    feats["has_speech"] = (text.str.len() > 0).astype(float)
    return feats

def cmd_match(args):

    # Find all the cached transcript CSVs 
    transcripts = pd.concat(
        [pd.read_csv(p) for p in Path(args.transcripts).glob("*.csv")],
        ignore_index=True,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_dir = out / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)


    # Replace NaN with empty text
    transcripts["text"] = transcripts["text"].fillna("")

    # Filter noise or unlikely speech based on Whisper evaluation
    transcripts = transcripts[~((transcripts["no_speech_prob"] > args.max_no_speech) & 
                                (transcripts["avg_logprob"] < args.min_log_prob))]

    # Assign each Whisper chunk / sub-dictionary to a tape segment containing its midpoint

    # Find the mid-point time (seconds) for every Whisper dictionary
    transcripts["mid_s"] = (transcripts["start_s"] + transcripts["end_s"]) / 2

    # Sort by "transcripts" by the mid_s value
    transcripts = transcripts.sort_values("mid_s")    

    # Segment start/end are renamed so they can't collide with the transcript's start_s/end_s
    tape_seg_df = load_segments(args.segments)
    segs = (tape_seg_df[[SEGMENT_ID_COL, TAPE_ID_COL, START_SEC_COL, END_SEC_COL]]
            .rename(columns={START_SEC_COL: "seg_start_s", END_SEC_COL: "seg_end_s"})
            .dropna(subset=["seg_start_s", "seg_end_s"])
            .astype({"seg_start_s": float, "seg_end_s": float})
            .sort_values("seg_start_s"))

    matched = pd.merge_asof(transcripts, segs, 
                            left_on="mid_s", 
                            right_on="seg_start_s", 
                            by=TAPE_ID_COL,
                            direction="backward")

    # Remove rows where "mid_s" is greater than "end_sec_seg"
    matched = matched[matched["mid_s"] < matched["seg_end_s"]]
    log.info(f"{matched[SEGMENT_ID_COL].nunique()} of +{len(tape_seg_df)} segments have speech")

    # Group by "segment_id" and and merge then string of texts together for each segment
    text = matched.groupby(SEGMENT_ID_COL)["text"].apply(" ".join)

    text = text.reindex(tape_seg_df[SEGMENT_ID_COL], fill_value="")

    text.to_csv(csv_dir / "combined_transcripts.csv")

    text_df = get_transcript_features(text)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_dir = out / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    text_df.to_csv(csv_dir / "text_features.csv" , index_label=SEGMENT_ID_COL)
    log.info(f"Saved text features for {len(text_df)} segments to {csv_dir / "text_features.csv"}")




    
def main(argv=None):

    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    
    e = sub.add_parser("extract")
    e.add_argument("--segments", default=config.COMBO_SEGMENTS_CSV, help="path to CSV for segments")
    e.add_argument("--truth", default=config.CSV_LABEL_DIR, help="path to CSV for truth data")
    e.add_argument("--cache", default=config.CACHE_DIR, help="path to cached directory")
    e.set_defaults(func=cmd_extract)


    t = sub.add_parser("text")
    t.add_argument("--prompts", default=config.PROMPTS_JSON, help="path to JSON for CLIP text prompts")
    t.add_argument("--cache", default=config.CACHE_DIR, help="path to cached clip embeddings")
    t.add_argument("--truth", required=True, help="path to CSV for truth data")
    t.set_defaults(func=cmd_text)

    w = sub.add_parser("transcribe")
    w.add_argument("--tapes", type=str, default=config.TAPE_DIR, help="transcribe audio from this tape (path)")
    w.add_argument("--out", type=str, default=config.CACHE_DIR)
    w.set_defaults(func=cmd_transcribe)

    m = sub.add_parser("match")
    m.add_argument("--transcripts", default=f"{config.CACHE_DIR}/transcripts", help="path to transcript CSVs")
    m.add_argument("--segments", default=config.COMBO_SEGMENTS_CSV, help="path(s) to segment CSVs")
    m.add_argument("--out", default=config.CACHE_DIR,
                   help="where to write the per-segment text features")
    m.add_argument("--max-no-speech", default=0.6, type=float, help="max probability for no speech")
    m.add_argument("--min-log-prob", default=-1.0, type=float, help="min log probability")
    m.set_defaults(func=cmd_match)

    b = sub.add_parser("alignment")
    b.add_argument("--cache", default=config.CACHE_DIR, help="path to cache directory")
    b.add_argument("--segments", default=config.COMBO_SEGMENTS_CSV,
                   help="path(s) to segment CSVs; pass every tape so CV has groups to rotate")
    b.add_argument("--truth", default=config.LABELS_CSV, help="path to CSV for truth data")
    b.add_argument("--text-features", default=config.TEXT_FEATURES_CSV,
                   help="path to the text features CSV from match_transcripts")
    b.add_argument("--json", default=config.HOLIDAYS_JSON, help="path to holidays JSON")
    b.add_argument("--prompts", default=config.PROMPTS_JSON,
                   help="path to prompts JSON; if given, adds the zero-shot CLIP baseline")
    b.add_argument("--test-tapes", nargs="+", default=None,
                   help="tape_id values held out for the final test (default: TEST_TAPES)")
    b.set_defaults(func=cmd_alignment)



    args = p.parse_args(argv)
    args.func(args)

if __name__ == "__main__":
    main()