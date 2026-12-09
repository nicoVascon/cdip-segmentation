"""Optuna search for SAM 2 training on CVC-ClinicDB (``Train_SAM2_Main_Func.main``), objective: val mDice.

Batch size 1; the learning rate(s) are searched (1e-7 to 1e-4, log scale; with MFT one per phase). ``mode`` selects
the experiment:

- ``"promic"``: ProMIC; LRB DT (``arch_idx`` 1) initialised with the GDTT DT of the rate (``GDTT_weights_dict``),
  SAM 2 of the decoded images of the rate (``bestImgDomModels_dict``), MFT (two phases);
- ``"baseline"``: baseline DT (``arch_idx`` 0), one phase;
- ``"decoded"``: SAM 2 on the decoded images of the rate;
- ``"original"``: SAM 2 on the original images;
- ``"ablation"``: DT, GDTT initialisation and MFT chosen in ``ablation`` (with GDTT or MFT the model starts from the
  SAM 2 of the decoded images of the rate; baseline GDTT DTs: ``Base_GDTT_weights_dict``).

``--setup`` (command line) names the experiments by the rows of the ablation table (``SETUPS``): ``Baseline`` (B),
``Baseline_MFT`` (C), ``Baseline_GDTT_MFT`` (E), ``LRB`` (F), ``LRB_MFT`` (G), ``ProMIC`` (Proposed), plus ``Decoded`` and
``Original`` (pixel-domain references); rows D and H (GDTT only) are ``Train_DT_Optuna.py``.

``seed`` is the data-loader seed (``latRepCfg.DL_Seed``). A failed trial writes ``error.txt`` in its folder and is
pruned. Settings: the variables under ``if __name__ == "__main__":``, overridden by the command-line options, e.g.
``./run_Train_SAM2_Optuna.sh --setup LRB_MFT --bpp 050 --seed 123`` (the script runs from the cdip-sam2 folder). Trials go to ``<base_algorithm_dir>optuna/<study>/trial_<n>/``; studies are stored in
``cdip_paths.OPTUNA_DB`` and resumed when they exist. The per-rate models (``bestImgDomModels_dict``,
``GDTT_weights_dict``, ``Base_GDTT_weights_dict``) are read from ``SAM2/Utils/results_paths.py``: fill them with your
trained models.
"""
from cdip_core import paths as cdip_paths
from cdip_segmentation.SAM2.Training.Train_SAM2_Main_Func import main
from cdip_segmentation.SAM2.Utils.results_paths import bestImgDomModels_dict, GDTT_weights_dict, Base_GDTT_weights_dict
import argparse
import optuna
from optuna.samplers import TPESampler
from copy import deepcopy
import os
import traceback
import datetime

# Config template of each mode
CONFIG_FILES = {
    "promic": "cfgs/parameters_LatRep_Train.json",
    "baseline": "cfgs/parameters_LatRep_Train.json",
    "ablation": "cfgs/parameters_LatRep_Train.json",
    "decoded": "cfgs/parameters_ImgDom_Train.json",
    "original": "cfgs/parameters_ImgDom_OrigImgs_Train.json",
}

# setup (row of the ablation table) -> (mode, ablation)
SETUPS = {
    "Baseline":          ("baseline", None),                                        # B
    "Baseline_MFT":      ("ablation", {"dt": "Baseline", "gdtt": False, "mft": True}),   # C
    "Baseline_GDTT_MFT": ("ablation", {"dt": "Baseline", "gdtt": True, "mft": True}),    # E
    "LRB":               ("ablation", {"dt": "LRB", "gdtt": False, "mft": False}),       # F
    "LRB_MFT":           ("ablation", {"dt": "LRB", "gdtt": False, "mft": True}),        # G
    "ProMIC":            ("promic", None),                                          # Proposed
    "Decoded":           ("decoded", None),
    "Original":          ("original", None),
}


def seed_arg(s):
    """Command-line seed: an integer or "None"."""
    return None if s.lower() == "none" else int(s)


def experiment(mode, ablation=None):
    """DT (``"LRB"``, ``"Baseline"`` or ``None`` for images), GDTT initialisation, MFT and start from the SAM 2 of the
    decoded images, for a mode."""
    if mode == "promic":
        return {"dt": "LRB", "gdtt": True, "mft": True, "pretrained": True}
    if mode == "baseline":
        return {"dt": "Baseline", "gdtt": False, "mft": False, "pretrained": False}
    if mode in ("decoded", "original"):
        return {"dt": None, "gdtt": False, "mft": False, "pretrained": False}
    if mode == "ablation":
        return {"dt": ablation["dt"], "gdtt": ablation["gdtt"], "mft": ablation["mft"],
                "pretrained": ablation["gdtt"] or ablation["mft"]}
    raise ValueError(f"Unknown mode: {mode}")


def get_study_name(mode, bpp, seed, ablation=None):
    if mode == "promic":
        return f"Train_CVC_ClinicDB_LatRep_SAM2_bpp{bpp}_2Phases_2LR_DLSeed{seed}"
    if mode == "baseline":
        return f"Train_CVC_ClinicDB_LatRep_SAM2_bpp{bpp}_Baseline_DLSeed{seed}"
    if mode == "decoded":
        return f"Train_CVC_ClinicDB_SAM2_bpp{bpp}_v5"
    if mode == "original":
        return "Train_CVC_ClinicDB_ImgDom_OrigImgs_SAM2"
    if mode == "ablation":
        return (f"Train_CVC_ClinicDB_LatRep_SAM2_bpp{bpp}_{ablation['dt']}"
                f"{'_GDTT' if ablation['gdtt'] else ''}{'_MFT' if ablation['mft'] else ''}")
    raise ValueError(f"Unknown mode: {mode}")


def build_config(trial, orig_config_dict, study_name, mode, gpu, bpp, seed, ablation=None):
    """Config of one trial (``trial``: an Optuna trial, or ``optuna.trial.FixedTrial`` to rebuild a run's config)."""
    exp = experiment(mode, ablation)
    config_dic = deepcopy(orig_config_dict)
    config_dic["General"]["Experiment_Name"] = "optuna/" + study_name + "/trial_" + str(trial.number)
    config_dic["Hardware"]["GPU"] = gpu
    config_dic["General"]["Train"] = True
    config_dic["General"]["Plot_Segmentation"] = True
    config_dic["SOLVER"]["IMS_PER_BATCH"] = 1
    config_dic["Dataset"]["latRepCfg"]["DL_Seed"] = seed
    if mode != "original":
        config_dic["Dataset"]["latRepCfg"]["Formatting"]["Input_bpp"] = bpp
        config_dic["Dataset"]["latRepCfg"]["load_PD_data"]["Formatting"]["Input_bpp"] = bpp

    if exp["pretrained"]:
        config_dic["MODEL"]["weights"] = bestImgDomModels_dict[bpp]
    if exp["dt"] is not None:
        dt_cfg = config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]
        # dt_cfg["arch_idx"] = 8 if exp["dt"] == "Baseline" else 1  (previous numbering)
        dt_cfg["arch_idx"] = 0 if exp["dt"] == "Baseline" else 1
        if exp["gdtt"]:
            dt_cfg["weights"]["model_y"] = (Base_GDTT_weights_dict if exp["dt"] == "Baseline" else GDTT_weights_dict)[bpp]

    if exp["dt"] is None:  # images: one learning rate
        config_dic["SOLVER"]["BASE_LR"] = trial.suggest_float("Learning_Rate", 1e-7, 1e-4, log=True)
    else:
        config_dic["SOLVER"]["BASE_LR"] = trial.suggest_float("Learning_Rate_1stPhase", 1e-7, 1e-4, log=True)
    config_dic["Fine_Tuning"]["enable"] = exp["mft"]
    if exp["mft"]:
        config_dic["SOLVER"]["2ndPhase_LR"] = trial.suggest_float("Learning_Rate_2ndPhase", 1e-7, 1e-4, log=True)
    else:
        config_dic["SOLVER"].pop("2ndPhase_LR", None)
    return config_dic


if __name__ == "__main__":
    mode = "promic"     # "promic", "baseline", "decoded", "original" or "ablation"
    ablation = {"dt": "LRB", "gdtt": False, "mft": True}   # mode "ablation": dt "LRB" or "Baseline"
    gpu = 1
    bpp = "012"         # "012", "025", "050", "075" or "100" (not used by "original")
    seed = 101          # data-loader seed (published: 101 to 105; "ablation": 123; images: None)
    n_trials = 30

    # Command-line options override the settings above (--setup replaces mode and ablation)
    parser = argparse.ArgumentParser(description="Optuna search for SAM 2 (see the module docstring)")
    parser.add_argument("--setup", default=None, choices=list(SETUPS))
    parser.add_argument("--bpp", default=bpp, choices=["012", "025", "050", "075", "100"])
    parser.add_argument("--gpu", type=int, default=gpu)
    parser.add_argument("--seed", type=seed_arg, default=seed)
    parser.add_argument("--n_trials", type=int, default=n_trials)
    args = parser.parse_args()
    if args.setup is not None:
        mode, ablation = SETUPS[args.setup]
    bpp, gpu, seed, n_trials = args.bpp, args.gpu, args.seed, args.n_trials

    config_path = cdip_paths.here(__file__, CONFIG_FILES[mode])
    orig_config_dict = cdip_paths.load_config(config_path)
    study_name = get_study_name(mode, bpp, seed, ablation)
    study = optuna.create_study(direction='maximize',
                                storage=("sqlite:///" + cdip_paths.OPTUNA_DB),
                                study_name=study_name,
                                sampler=TPESampler(multivariate=True),
                                load_if_exists=True)

    def objective(trial):
        config_dic = build_config(trial, orig_config_dict, study_name, mode, gpu, bpp, seed, ablation)
        try:
            results = main(config_dic)
            print("Results: ", results)
            return results["val"]["mDice"]
        except Exception:
            output_dir = config_dic["Directories"]["base_algorithm_dir"] + config_dic["General"]["Experiment_Name"]
            os.makedirs(output_dir, exist_ok=True)
            with open(output_dir + "/error.txt", "w") as f:
                f.write("\nDate: " + str(datetime.datetime.now()) + '\n\n')
                f.write("Exception in user code:\n")
                f.write("-" * 60 + '\n')
                traceback.print_exc(file=f)
                f.write("-" * 60 + '\n')
            raise optuna.TrialPruned()

    study.optimize(objective, n_trials=n_trials)
    print("Script Finished")
