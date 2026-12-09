#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate the virtual environment (venv_SAM2_py3.8, in the venvs/ folder of the cdip root)
# source "${CDIP_VENV:?Set CDIP_VENV to the activate script of your Python environment}"
source "$SCRIPT_DIR/../../../venvs/venv_SAM2_py3.8/bin/activate"
# Export the CDIP paths (CDIP_RESULTS, CDIP_YOLO_SAM2, ...) from cdip_paths.yaml
eval "$(cd "$SCRIPT_DIR" && python3 -m cdip_core.paths)"
cd "$CDIP_YOLO_SAM2"

python3 "$SCRIPT_DIR/Train_SAM2_Optuna.py" "$@"