#!/bin/bash
# One GDTT run (Train_DT_Main_Func.py). Example: LRB DT at 1.00 bpp, guided by the SAM 2 trained on the decoded images
# of that rate, with the learning rate of the paper's LRB DT at 1.00 bpp. The paper's searches are run with
# Train_DT_Optuna.py (run_Train_DT_Optuna.sh). Evaluation only:
# --General.Train "" (evaluates <base_algorithm_dir><Experiment_Name>/checkpoints/best_model.pt).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate the virtual environment (venv_SAM2_py3.8, in the venvs/ folder of the cdip root)
source "$SCRIPT_DIR/../../../venvs/venv_SAM2_py3.8/bin/activate"
# Export the CDIP paths (CDIP_RESULTS, CDIP_YOLO_SAM2, ...) from cdip_paths.yaml
eval "$(cd "$SCRIPT_DIR" && python3 -m cdip_core.paths)"
cd "$CDIP_YOLO_SAM2"

# Your trained model (the checkpoints of the article are available on request, see the README):
SAM2_DECODED=""    # SAM 2 trained on the decoded images of the rate (Train_SAM2_Optuna.py mode "decoded", checkpoints/best_model.pt)
[ -n "$SAM2_DECODED" ] || { echo "Set SAM2_DECODED at the top of $0"; exit 1; }

python3 "$SCRIPT_DIR/Train_DT_Main_Func.py" \
                --config "$SCRIPT_DIR/cfgs/parameters_SAM2_GDTT.json" \
                --Hardware.GPU 0 \
                --General.Experiment_Name Train_GDTT_LRB_bpp100_Example \
                --General.Train true \
                --General.Plot_Pairs true \
                --General.Plot_Segmentation true \
                --Dataset.latRepCfg.Formatting.Input_bpp 100 \
                --Dataset.latRepCfg.load_PD_data.Formatting.Input_bpp 100 \
                --Dataset.latRepCfg.Domain_Translator.arch_idx 1 \
                --MODEL.weights "$SAM2_DECODED" \
                --SOLVER.IMS_PER_BATCH 1 \
                --SOLVER.BASE_LR 0.2594814039899528
