#!/bin/bash
# One SAM 2 run (Train_SAM2_Main_Func.py). Example: ProMIC MFT at 1.00 bpp, starting from the GDTT DT and the SAM 2
# trained on the decoded images of that rate, with the learning rates of the paper's ProMIC run at 1.00 bpp
# (data-loader seed 101). The paper's searches are run with Train_SAM2_Optuna.py (run_Train_SAM2_Optuna.sh). Evaluation only: --General.Train "" (evaluates
# <base_algorithm_dir><Experiment_Name>/checkpoints/best_model.pt).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate the virtual environment (venv_SAM2_py3.8, in the venvs/ folder of the cdip root)
source "$SCRIPT_DIR/../../../venvs/venv_SAM2_py3.8/bin/activate"
# Export the CDIP paths (CDIP_RESULTS, CDIP_YOLO_SAM2, ...) from cdip_paths.yaml
eval "$(cd "$SCRIPT_DIR" && python3 -m cdip_core.paths)"
cd "$CDIP_YOLO_SAM2"

# Your trained models (the checkpoints of the article are available on request, see the README):
GDTT_DT=""         # GDTT-trained LRB DT of the rate (Train_DT_Optuna.py / run_Train_DT_Main_Func.sh, checkpoints/best_model.pt)
SAM2_DECODED=""    # SAM 2 trained on the decoded images of the rate (Train_SAM2_Optuna.py mode "decoded", checkpoints/best_model.pt)
[ -n "$GDTT_DT" ] && [ -n "$SAM2_DECODED" ] || { echo "Set GDTT_DT and SAM2_DECODED at the top of $0"; exit 1; }

python3 "$SCRIPT_DIR/Train_SAM2_Main_Func.py" \
                --config "$SCRIPT_DIR/cfgs/parameters_LatRep_Train.json" \
                --Hardware.GPU 0 \
                --General.Experiment_Name Train_SAM2_ProMIC_bpp100_Example \
                --General.Train true \
                --General.Plot_Segmentation true \
                --Dataset.latRepCfg.Formatting.Input_bpp 100 \
                --Dataset.latRepCfg.load_PD_data.Formatting.Input_bpp 100 \
                --Dataset.latRepCfg.Domain_Translator.arch_idx 1 \
                --Dataset.latRepCfg.Domain_Translator.weights.model_y "$GDTT_DT" \
                --MODEL.weights "$SAM2_DECODED" \
                --Fine_Tuning.enable true \
                --SOLVER.IMS_PER_BATCH 1 \
                --SOLVER.BASE_LR 1.6331543477013285e-07 \
                --SOLVER.2ndPhase_LR 1.981175327133877e-05
