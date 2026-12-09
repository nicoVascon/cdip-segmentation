"""Paths of your SAM 2 results and trained models (CVC-ClinicDB), read by the scripts of ``SAM2/``.

The trained checkpoints and the result files of the paper are not distributed (see the README), so these dicts are
empty: fill them with the paths of your own runs, then run the analysis scripts. Build the paths with ``cdip_paths``
(e.g. ``cdip_paths.RESULTS + "/Segmentation/SAM2/results/optuna/<study>/trial_<n>/..."``). A script that reads an entry
you did not fill stops with an error (``KeyError`` or file not found).

Rates: the JPEG AI target rates x 100, as ``"012" "025" "050" "075" "100"``, or ``"12" "25" "50" "75" "100"`` where
noted. Test results:
- box prompts from the ground-truth masks: the ``inference_results.json`` that ``Train_SAM2_Main_Func.py`` writes in
  ``<run>/[phase_<k>/]inference_test/`` (``Train_DT_Main_Func.py``: ``<run>/inference_test/``);
- box prompts from YOLO ("FullCD"): the ``results.json`` of the YOLO + SAM 2 test of cdip-sam2 (``Test.py``).
"""
from cdip_core import paths as cdip_paths

# Pixel-domain reference of the BD metrics: SAM 2 trained and tested on the decoded images of each rate.
# "csv_file": the results_summary.csv of the JPEG AI encoding of the test set (columns "Target Bpp", "Bpp Mean"),
# then rate -> test result: ground-truth box prompts ("012" ... "100") / YOLO box prompts ("12" ... "100").
# e.g. {"csv_file": "...", "012": "...", "025": "...", "050": "...", "075": "...", "100": "..."}
# Read by BD_AP_Calculation_MultiRun.py, BD_AP_Calculation_AbSt.py (ground-truth prompts) and plot_results_tikz.py.
reference_paths_CVC_Seg = {}
reference_paths_CVC_Seg_FullCD = {}

# SAM 2 trained and tested on the uncompressed images (one test result each; dashed line of Figures 15 / 16),
# ground-truth / YOLO box prompts. Read by plot_results_tikz.py.
orig_images_path_CVC_Seg = ""
orig_images_path_CVC_Seg_FullCD = ""

# Ablation study (Table 6, rows C-H, one run each, ground-truth box prompts): group -> rate ("012" ... "100") -> test
# result. Groups: "Baseline_MFT", "Baseline_GDTT", "Baseline_GDTT_MFT", "LRB", "LRB_MFT", "LRB_GDTT"
# (Train_SAM2_Optuna.py mode "ablation"; the GDTT-only rows are Train_DT_Optuna.py runs).
# Read by BD_AP_Calculation_AbSt.py.
ablation_paths_CVC_Seg = {}

# Seed runs behind the mean ± std results, BD metrics and p-values (Tables 7, 8 and 13; Figures 15-16):
# group -> rate ("012" ... "100") -> seed ("seed_1" ... "seed_5" = data-loader seeds 101 ... 105) -> test result.
# Groups: "ProMIC (2 Phases)" (Train_SAM2_Optuna.py mode "promic", test result of phase_2/) and "CD_Baseline" (mode
# "baseline", phase_1/), ground-truth box prompts; "ProMIC_2Phases_FullCD" and "CD_Baseline_FullCD": the same models
# with YOLO box prompts.
# e.g. {"ProMIC (2 Phases)": {"012": {"seed_1": "...", ..., "seed_5": "..."}, ...}, "CD_Baseline": {...}, ...}
# Read by get_stddev_seeds.py and get_stddev_seeds_SigTests.py.
paths_dict_CVC_Seg = {}

# SAM 2 checkpoints of the qualitative figure (Figure 20): model ("ProMIC", "Baseline") -> rate ("012" ... "100") ->
# checkpoint (checkpoints/best_model.pt of a run; ProMIC: phase_2/, baseline: phase_1/). Read by get_visualizations.py.
figure_models_CVC_Seg = {}

# Trained models that later stages start from: rate ("012" ... "100") -> checkpoint (checkpoints/best_model.pt).
#   bestImgDomModels_dict:  SAM 2 trained on the decoded images of the rate (Train_SAM2_Optuna.py mode "decoded");
#                           the GDTT teacher (Train_DT_Optuna.py) and the starting SAM 2 of ProMIC (Train_SAM2_Optuna.py)
#   GDTT_weights_dict:      GDTT-trained LRB DT of the rate (Train_DT_Optuna.py); initialises the ProMIC DT
#   Base_GDTT_weights_dict: GDTT-trained baseline DT of the rate (Train_DT_Optuna.py with baseline = True; ablation)
bestImgDomModels_dict = {}
GDTT_weights_dict = {}
Base_GDTT_weights_dict = {}

# YOLO models that give the box prompts of the qualitative figure (Figure 20; cdip-detection YOLO models):
# model ("ProMIC", "Baseline") -> rate ("012" ... "100") -> YOLO checkpoint. Read by get_visualizations.py.
yolo_figure_models_CVC_Seg = {}
