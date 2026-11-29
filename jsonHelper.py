import json
from pathlib import Path
import config

CONFIG_DIR = config.CONFIG_DIR

def _resolve(name_or_path):
    # Resolve the path based on whether the name of the JSON
    # or full file name was specified.
    path = Path(name_or_path)
    if path.suffix == ".json":
        return path
    return CONFIG_DIR / f"{name_or_path}.json"


def load_json(name_or_path):
    """Load a JSON file by name (from config/) or by path."""
    with open(_resolve(name_or_path), encoding="utf-8") as f:
        return json.load(f)

def save_json(name, data):
    """Save data to config/<name>.json."""
    CONFIG_DIR.mkdir(exist_ok=True)
    with open(CONFIG_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
