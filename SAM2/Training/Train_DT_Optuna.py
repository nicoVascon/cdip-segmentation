"""Optuna search for GDTT with SAM 2 on CVC-ClinicDB latents (``Train_DT_Main_Func.main``), objective: val mDice.

Batch size 1; the learning rate is searched (1e-3 to 1, log scale). The DT is ``arch_idx`` 0 (``baseline=True``) or 1
(LRB), and the teacher is the SAM 2 trained on the decoded images of the rate (``bestImgDomModels_dict`` of
``SAM2/Utils/results_paths.py``: fill it with your models). A failed trial writes ``error.txt`` in its folder and is
pruned.

The GDTT-trained DTs are rows D (``--dt Baseline``) and H (``--dt LRB``) of the ablation table (the DT with the frozen
SAM 2 of the decoded images), and initialise the DT of the setups ``Baseline_GDTT_MFT`` and ``ProMIC`` of
``Train_SAM2_Optuna.py``.

Settings: the variables under ``if __name__ == "__main__":``, overridden by the command-line options, e.g.
``./run_Train_DT_Optuna.sh --bpp 050 --dt Baseline`` (the script runs from the cdip-sam2 folder). Trials go to ``<base_algorithm_dir>optuna/<study>/trial_<n>/``; studies are stored in
``cdip_paths.OPTUNA_DB`` and resumed when they exist.
"""
from cdip_core import paths as cdip_paths
from cdip_segmentation.SAM2.Training.Train_DT_Main_Func import main
from cdip_segmentation.SAM2.Utils.results_paths import bestImgDomModels_dict
import argparse
import optuna
from optuna.samplers import TPESampler
from copy import deepcopy
import os
import traceback
import datetime


def get_study_name(bpp, baseline, suffix=""):
    """``suffix``: e.g. ``"_v2"`` (the published LRB study of 1.00 bpp is ``..._bpp100_v2``)."""
    return f"Train_CVC_ClinicDB_GDTT_SAM2Trained_bpp{bpp}{'_Base' if baseline else ''}{suffix}"


def build_config(trial, orig_config_dict, study_name, gpu, bpp, baseline):
    """Config of one trial (``trial``: an Optuna trial, or ``optuna.trial.FixedTrial`` to rebuild a run's config)."""
    config_dic = deepcopy(orig_config_dict)
    config_dic["General"]["Experiment_Name"] = "optuna/" + study_name + "/trial_" + str(trial.number)
    config_dic["Hardware"]["GPU"] = gpu
    config_dic["Dataset"]["latRepCfg"]["Formatting"]["Input_bpp"] = bpp
    config_dic["Dataset"]["latRepCfg"]["load_PD_data"]["Formatting"]["Input_bpp"] = bpp
    config_dic["General"]["Train"] = True
    config_dic["General"]["Plot_Pairs"] = True
    config_dic["General"]["Plot_Segmentation"] = True
    # config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["arch_idx"] = 8 if baseline else 1  (previous numbering)
    config_dic["Dataset"]["latRepCfg"]["Domain_Translator"]["arch_idx"] = 0 if baseline else 1  # baseline / LRB DT
    config_dic["Dataset"]["latRepCfg"]["PD_PL"]["arch_idx"] = 0

    config_dic["SOLVER"]["IMS_PER_BATCH"] = 1
    config_dic["SOLVER"]["BASE_LR"] = trial.suggest_float("Learning_Rate", 1e-3, 1, log=True)
    config_dic["SOLVER"]["MOMENTUM"] = 0.949
    config_dic["MODEL"]["weights"] = bestImgDomModels_dict[bpp]
    return config_dic


if __name__ == "__main__":
    config_path = cdip_paths.here(__file__, "cfgs/parameters_SAM2_GDTT.json")
    gpu = 1
    bpp = "012"         # "012", "025", "050", "075" or "100"
    baseline = False    # True: baseline DT (arch_idx 0); False: LRB DT (arch_idx 1)
    suffix = ""         # appended to the study name
    n_trials = 30

    # Command-line options override the settings above
    parser = argparse.ArgumentParser(description="Optuna search for GDTT with SAM 2 (see the module docstring)")
    parser.add_argument("--bpp", default=bpp, choices=["012", "025", "050", "075", "100"])
    parser.add_argument("--dt", default="Baseline" if baseline else "LRB", choices=["LRB", "Baseline"])
    parser.add_argument("--gpu", type=int, default=gpu)
    parser.add_argument("--suffix", default=suffix)
    parser.add_argument("--n_trials", type=int, default=n_trials)
    args = parser.parse_args()
    bpp, baseline, gpu, suffix, n_trials = args.bpp, args.dt == "Baseline", args.gpu, args.suffix, args.n_trials

    orig_config_dict = cdip_paths.load_config(config_path)
    study_name = get_study_name(bpp, baseline, suffix)
    study = optuna.create_study(direction='maximize',
                                storage=("sqlite:///" + cdip_paths.OPTUNA_DB),
                                study_name=study_name,
                                sampler=TPESampler(multivariate=False),
                                load_if_exists=True)

    def objective(trial):
        config_dic = build_config(trial, orig_config_dict, study_name, gpu, bpp, baseline)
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
