# SAM 2: ProMIC segmentation on CVC-ClinicDB

SAM 2 with box prompts ([cdip-sam2](https://github.com/nicoVascon/cdip-sam2)) whose Hiera `patch_embed` is replaced
by a Domain Translator reading the JPEG AI latents. Dataset: CVC-ClinicDB (colonoscopy polyps). Box prompts come from
the ground-truth masks or, for the fully compressed-domain pipeline ("FullCD"), from the compressed-domain YOLO detector.

Analysis scripts are run from the repository's parent folder as modules
(`python -m cdip_segmentation.SAM2.Utils.<script>`). Scripts that write results have an `out_suffix` setting
(default `_Check`) so that a rerun does not overwrite earlier outputs; set it to `""` to write the final files.

## Training the models

Training scripts are in `Training/` and run from the cdip-sam2 folder (`${CDIP_YOLO_SAM2}`, where the SAM 2 configs
and the `./checkpoints/sam2_hiera_large.pt` weights are); the `run_*.sh` scripts activate the environment and `cd`
there. The Optuna scripts take their settings from the command line (defaults: the `if __name__ == "__main__":` block),
e.g. `./run_Train_SAM2_Optuna.sh --setup ProMIC --bpp 050 --seed 101`. Each trial is a full training (early stopping on
the val mDice) followed by the evaluation of its best model; the studies maximise the val mDice. Trials are written to
`${CDIP_RESULTS}/Segmentation/SAM2/results/optuna/<study>/trial_<n>/` and the studies are stored in
`cdip_paths.OPTUNA_DB`.

Pixel-domain models and GDTT (run first; the later setups start from them):

| Step | Command (in `Training/`) | Study | Next |
|---|---|---|---|
| 1. SAM 2 on the decoded images of each rate | `./run_Train_SAM2_Optuna.sh --setup Decoded --bpp <rate> --seed None` | `Train_CVC_ClinicDB_SAM2_bpp<rate>_v5` | best trial → `Utils/results_paths.py` `bestImgDomModels_dict` |
| 2. SAM 2 on the original images | `./run_Train_SAM2_Optuna.sh --setup Original --seed None` | `Train_CVC_ClinicDB_ImgDom_OrigImgs_SAM2` | reference |
| 3. GDTT of the LRB DT (row H) | `./run_Train_DT_Optuna.sh --dt LRB --bpp <rate>` | `Train_CVC_ClinicDB_GDTT_SAM2Trained_bpp<rate>` | best trial → `GDTT_weights_dict` |
| 4. GDTT of the baseline DT (row D) | `./run_Train_DT_Optuna.sh --dt Baseline --bpp <rate>` | `…_GDTT_SAM2Trained_bpp<rate>_Base` | best trial → `Base_GDTT_weights_dict` |

Rows of the ablation table (Table 6; B and Proposed: one study per data-loader seed 101 … 105, the other rows one run
each):

| Row | DT | GDTT | MFT | Command (in `Training/`) |
|---|---|---|---|---|
| B (baseline) | baseline | — | — | `./run_Train_SAM2_Optuna.sh --setup Baseline --bpp <rate> --seed <seed>` |
| C | baseline | — | ✓ | `./run_Train_SAM2_Optuna.sh --setup Baseline_MFT --bpp <rate> --seed <seed>` |
| D | baseline | ✓ | — | step 4 (the GDTT DT with the frozen SAM 2 of the decoded images) |
| E | baseline | ✓ | ✓ | `./run_Train_SAM2_Optuna.sh --setup Baseline_GDTT_MFT --bpp <rate> --seed <seed>` |
| F | LRB | — | — | `./run_Train_SAM2_Optuna.sh --setup LRB --bpp <rate> --seed <seed>` |
| G | LRB | — | ✓ | `./run_Train_SAM2_Optuna.sh --setup LRB_MFT --bpp <rate> --seed <seed>` |
| H | LRB | ✓ | — | step 3 |
| Proposed (ProMIC) | LRB | ✓ | ✓ | `./run_Train_SAM2_Optuna.sh --setup ProMIC --bpp <rate> --seed <seed>` |

With MFT or GDTT, SAM 2 starts from the model of step 1 and, with GDTT, the DT from the model of step 3 / 4; MFT trains
in two phases (`phase_1/`, `phase_2/`). Baseline DT = `arch_idx` 0, LRB DT = `arch_idx` 1.

`<rate>` is `012`, `025`, `050`, `075` or `100`. Each trial folder has `config.json`, `checkpoints/best_model.pt`
(SAM 2: the full model, Domain Translator included; GDTT: the Domain Translator) and
`inference_<split>/inference_results.json` (`mIoU`, `mDice`; with MFT under `phase_2/`).

After each step put the best model of each rate in the dict of `Utils/results_paths.py` named in the last column (each
entry says what to put in it); the next steps read it from there.

Single runs: `run_Train_SAM2_Main_Func.sh` (example: ProMIC MFT at 1.00 bpp) and `run_Train_DT_Main_Func.sh`
(example: GDTT at 1.00 bpp; set the paths of your models at the top of each script) call `Train_SAM2_Main_Func.py` / `Train_DT_Main_Func.py` with a config of `Training/cfgs/`
and `--Section.Key value` overrides. With `--General.Train ""` they only evaluate
`<base_algorithm_dir><Experiment_Name>/checkpoints/best_model.pt` on the train, val and test sets.

## Reproducing the tables and figures

First fill `Utils/results_paths.py` with the test results of your runs (the seed runs, the pixel-domain reference on
the decoded images and the result on the uncompressed images, for both kinds of box prompts; the ablation runs; each
entry says what to put in it). Outputs go to
`${CDIP_RESULTS}/Segmentation/SAM2/results/`.

| Step | Command (`python -m cdip_segmentation.SAM2.Utils.<script>`) | Settings | Output | Paper |
|---|---|---|---|---|
| Seed statistics (mean ± std over the 5 seeds) | `get_stddev_seeds` | — | `VarSeed_<metric>_Opt<out_suffix>.csv` | input of the BD seed means and the figures |
| BD metrics of the seed means | `BD_AP_Calculation_MultiRun` | `prompts` (`"gt"`, `"yolo"`) | `bd_metrics_from_means_bpp<out_suffix>.csv`, `bd_metrics_from_means_bpp_FullCD<out_suffix>.csv` | Tables 7, 8; Table 6 rows B, Proposed |
| BD metrics of the ablation runs | `BD_AP_Calculation_AbSt` | — | `bd_values_CVC_ClinicDB_SAM2_AbSt<out_suffix>.csv` | Table 6, rows C–H |
| Significance tests (paired t-test vs the baseline) | `get_stddev_seeds_SigTests` | `prompts`, `test_type` | `Significance_Tests/VarSeed_CVC_ClinicDB_SAM2[_FullCD]_<metric>_SigTests<out_suffix>.csv` | input of the p-value table |
| p-value table | `get_p-value_table` | `prompts` (`"gt"`, `"yolo"`) | `Significance_Tests/p_values_table_CVC_ClinicDB_SAM2[_FullCD]<out_suffix>.tex` | Table 13 (`"gt"`) |
| Complexity (GMACs) | `compute_flops` | `image_shape`, `latent_shape`, `dt_arch_idx` | printed | Table 9, segmentation row |
| Performance vs bpp | `plot_results_tikz` | `figures` (`fig15`, `fig16`) | `graphs/paper/CVC_ClinicDB_Seg/plot_CVC_ClinicDB_Seg_<metric>_stats[_FullCD].tex` | Figures 15–16 |
| Qualitative segmentation | `get_visualizations` | `model` (`"ProMIC"`, `"Baseline"`), `rates` | `Visualizations/CVC_ClinicDB_SAM2_<rate>bpp_<model><out_suffix>/<id>_sam2_mask.png` | Figure 20 (Baseline, Proposed columns) |

Run the steps in the order of the table; settings are in each script's `__main__` block. `prompts`: `"gt"` = box
prompts from the ground-truth masks, `"yolo"` = box prompts from the compressed-domain YOLO ("FullCD").
The p-value table script has a hyphen in its name: run it with `python -m "cdip_segmentation.SAM2.Utils.get_p-value_table"`.
