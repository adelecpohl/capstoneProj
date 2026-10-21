from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
TAPE_DIR = PROJECT_ROOT/ "tapes"
TAPE_DIR.mkdir(parents=True, exist_ok=True)
SEGMENT_DIR = PROJECT_ROOT / "segments"
SEGMENT_DIR.mkdir(parents=True, exist_ok=True)
JSON_DIR = PROJECT_ROOT / "json"
JSON_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_DIR = PROJECT_ROOT / "debug"
DEBUG_DIR.mkdir(parents=True, exist_ok=True)