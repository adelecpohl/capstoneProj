#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

source "${SCRIPT_DIR}/.venv_proj/bin/activate"

harness() { python3 "${SCRIPT_DIR}/harness.py" "$@"; }

# Pause until the user confirms a manual step.
# Enter (or y/yes) continues; anything else exits the pipeline.
confirm_step() {
    local prompt="$1"
    local reply=""
    # Read from the terminal so this works even if stdin is redirected.
    # "|| true" keeps set -e from killing the script on EOF (Ctrl-D).
    read -r -p "${prompt} [Enter = yes, n = quit]: " reply < /dev/tty || true
    case "${reply,,}" in
        ""|y|yes) echo "Continuing..." ;;
        *)        echo "Stopping. Re-run from this stage when ready."; exit 1 ;;
    esac
}


export HVO_TAPE_DIR=${SCRIPT_DIR}/tapes
export HVO_SEGMENT_DIR=${SCRIPT_DIR}/test/segments
export HVO_JSON_DIR=${SCRIPT_DIR}/test/json
export HVO_DEBUG_DIR=${SCRIPT_DIR}/test/debug
export HVO_CSV_DIR=${SCRIPT_DIR}/test/csv
export HVO_CSV_DATA_DIR=${SCRIPT_DIR}/test/csv/data
export HVO_CSV_LABEL_DIR=${SCRIPT_DIR}/test/csv/truth
export HVO_CACHE_DIR=${SCRIPT_DIR}/test/cache
export HVO_AUDIO_DIR=${SCRIPT_DIR}/test/cache/audio
export HVO_CLIP_EMBS_DIR=${SCRIPT_DIR}/test/cache/clip_embeddings
export HVO_CACHE_CSV_DIR=${SCRIPT_DIR}/test/cache/csv
export HVO_TRANSCIRPTS_DIR=${SCRIPT_DIR}/test/cache/transcripts
export HVO_FACE_EMBS_DIR=${SCRIPT_DIR}/test/cache/face_embeddings
export HVO_SHEETS_DIR=${SCRIPT_DIR}/test/cache/sheets
export HVO_CROPS_DIR=${SCRIPT_DIR}/test/cache/crops
export HVO_CHROMA_DIR=${SCRIPT_DIR}/test/chroma_db
export HVO_CONFIG_DIR=${SCRIPT_DIR}/config


START_SECONDS=$SECONDS

# Extract timestamps from tapes
harness timestamps

# Segment tapes
harness segment

# Convert tape JSONs to CSVs
harness csv

# Extract faces

harness faces extract --cpu

harness faces cluster --pca 0

# Manual step: label clusters with label_clusters.py before matching
confirm_step "Have you labeled the face clusters cache/csv/cluser_labels.csv?"

harness faces match

harness faces propagate

# Anchor people's ages
harness ages

# Occasion classification

# Manual step: hand-label occasion training data before extraction
confirm_step "Have you labeled the occasion training data csv/truth/labeled_segments_occasions.csv?"

harness occasion extract

harness occasion transcribe

harness occasion match

harness occasion alignment

# Create the metadata segment table

harness table

harness chroma