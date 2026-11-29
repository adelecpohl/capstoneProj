from pathlib import Path
import os

def create_dir(env_name, default_path):
    path = Path(os.environ.get(env_name, default_path)).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path

PROJECT_ROOT = Path(os.environ.get("HVO_PROJECT_ROOT", Path(__file__).resolve().parent))

TAPE_DIR        = create_dir("HVO_TAPE_DIR",        PROJECT_ROOT / "tapes")
SEGMENT_DIR     = create_dir("HVO_SEGMENT_DIR",     PROJECT_ROOT / "segments")
JSON_DIR        = create_dir("HVO_JSON_DIR",        PROJECT_ROOT / "json")
DEBUG_DIR       = create_dir("HVO_DEBUG_DIR",       PROJECT_ROOT / "debug")
CSV_DIR         = create_dir("HVO_CSV_DIR",         PROJECT_ROOT / "csv")
CSV_DATA_DIR    = create_dir("HVO_CSV_DATA_DIR",    CSV_DIR / "data")
CSV_LABEL_DIR   = create_dir("HVO_CSV_LABEL_DIR",   CSV_DIR / "truth")
CACHE_DIR       = create_dir("HVO_CACHE_DIR",       PROJECT_ROOT / "cache")
AUDIO_DIR       = create_dir("HVO_AUDIO_DIR",       CACHE_DIR / "audio")
CLIP_EMBS_DIR   = create_dir("HVO_CLIP_EMBS_DIR",   CACHE_DIR / "clip_embeddings")
CACHE_CSV_DIR   = create_dir("HVO_CACHE_CSV_DIR",   CACHE_DIR / "csv")
TRANSCRIPTS_DIR = create_dir("HVO_TRANSCRIPTS_DIR", CACHE_DIR / "transcripts")
FACE_EMBS_DIR   = create_dir("HVO_FACE_EMBS_DIR",   CACHE_DIR / "face_embeddings")
SHEETS_DIR      = create_dir("HVO_SHEETS_DIR",      CACHE_DIR / "sheets")
CROPS_DIR       = create_dir("HVO_CROPS_DIR",       CACHE_DIR / "crops")
CHROMA_DIR      = create_dir("HVO_CHROMA_DIR",      PROJECT_ROOT / "chroma_db")
CONFIG_DIR      = create_dir("HVO_CONFIG_DIR",      PROJECT_ROOT / "config")

COMBO_SEGMENTS_CSV   = CSV_DATA_DIR  / "combined_segments.csv"
LABELS_CSV           = CSV_LABEL_DIR / "labeled_segments_occasions.csv"
PEOPLE_CSV           = CACHE_CSV_DIR / "segment_people.csv"
TEXT_FEATURES_CSV    = CACHE_CSV_DIR / "text_features.csv"
OCCASION_PREDS_CSV   = CACHE_CSV_DIR / "occasion_predictions.csv"
PEOPLE_WITH_AGES_CSV = CACHE_CSV_DIR / "segment_people_ages.csv"
TRANSCRIPTS_CSV      = CACHE_CSV_DIR / "combined_transcripts.csv"
BIRTHDAYS_JSON       = CONFIG_DIR    / "birthdays.json"
PROMPTS_JSON         = CONFIG_DIR    / "prompts.json"
HOLIDAYS_JSON        = PROJECT_ROOT  / "holidays_1995_2012.json"
SEGMENT_TABLE        = CACHE_CSV_DIR / "segment_table.csv"

COLLECTION_NAME = "segments"