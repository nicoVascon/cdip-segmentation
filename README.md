# cdip-segmentation: ProMIC segmentation (SAM 2) on JPEG AI latents

Code of the segmentation experiments of

> N. D. Vasconcellos, L. M. N. Tavora, R. Miragaia, C. Grilo and L. A. Thomaz,
> **"Efficient Medical Image Analysis in the JPEG-AI Compressed Domain"**, *IEEE Access*, vol. 14, pp. 148358–148380, 2026.
> [IEEE Xplore](https://ieeexplore.ieee.org/document/11703593) · doi:[10.1109/ACCESS.2026.3736317](https://doi.org/10.1109/ACCESS.2026.3736317)

**ProMIC** (Processing of Medical Images in the Compressed domain) runs computer-vision models directly on the
JPEG AI (VM 6.1) luma latent representation ŷ (160 channels, 1/16 of the image resolution), without decoding the
image. A **Domain Translator** (DT) replaces the first layers of a pixel-domain model and maps ŷ to the feature space
at the cut point; ProMIC's DT has a Lightweight Residual Block (LRB). It is trained by **GDTT** (Guided DT Training,
against the frozen first layers of the pixel-domain model) and merged with the pruned model by **MFT** (Merging
Fine-Tuning, two phases). This repository holds the segmentation part: SAM 2 (Hiera-L) with box prompts on
**CVC-ClinicDB** (colonoscopy polyps), the DT in place of Hiera's `patch_embed`. Box prompts come from the
ground-truth masks or, for the fully compressed-domain pipeline, from the compressed-domain YOLOv8 detector of
[cdip-detection](https://github.com/nicoVascon/cdip-detection).

| Folder | Content |
|---|---|
| `SAM2/Models/` | `DomainTranslator.py`: the DT for SAM 2 (ProMIC `arch_idx` 1, baseline 0) |
| `SAM2/Training/` | SAM 2 and DT training (GDTT, MFT), Optuna searches, run scripts, `cfgs/` |
| `SAM2/Utils/` | seed statistics, BD metrics, p-values, figures, complexity, qualitative masks |

Instructions to train the models and reproduce the results: [SAM2/README.md](SAM2/README.md).

## Installation

```bash
git clone https://github.com/nicoVascon/cdip-segmentation.git cdip-segmentation
pip install -e cdip-segmentation
```

The package is `cdip_segmentation` (e.g. `from cdip_segmentation.SAM2.Models.DomainTranslator import DomainTranslator`).
Dependencies (installed with the package, pinned by git tag, except cdip-sam2):

- [`cdip-core`](https://github.com/nicoVascon/cdip-core): paths, shared training utilities;
- [`cdip-yolo`](https://github.com/nicoVascon/cdip-yolo): Ultralytics 8.3.148 fork that reads latent representations;
- [`cdip-sam2`](https://github.com/nicoVascon/cdip-sam2): YOLO-SAM 2 / SAM 2 fork that reads latent representations;
  not installed: its folder is given by `CDIP_YOLO_SAM2` and put on `sys.path` by the scripts (it holds the SAM 2
  configs and `checkpoints/sam2_hiera_large.pt`);
- the JPEG AI reference software (VM 6.1), to make the latents.

The published results were obtained with Python 3.8 (PyTorch, CUDA GPUs; the `run_*.sh` scripts activate
`venv_SAM2_py3.8`); Python 3.11 also works. The run scripts `cd` into the cdip-sam2 folder (`${CDIP_YOLO_SAM2}`),
because `MODEL.weights` = `./checkpoints/sam2_hiera_large.pt` is relative to it (download it with cdip-sam2's
`checkpoints/download_ckpts.sh`).

### Paths

Nothing is hard-coded: data, results and external software locations come from `cdip_core.paths`. Copy
[`cdip_paths.example.yaml`](https://github.com/nicoVascon/cdip-core/blob/main/cdip_paths.example.yaml) to
`cdip_paths.yaml` in this repository (or a parent folder, or `~/.config/cdip/`) and fill in your folders, or set the
matching `CDIP_<NAME>` environment variables. JSON configs use `${CDIP_<NAME>}` placeholders. The `run_*.sh` scripts
activate their environment from a `venvs/` folder next to the repositories (`source …/venvs/<venv>/bin/activate`);
edit that line for your environment.

## Data

The models read the JPEG AI VM 6.1 luma latents (`YHat_*.pt`) and, for the pixel-domain references and GDTT, the
decoded images (`VM_*.png`) of CVC-ClinicDB at five rates (0.12, 0.25, 0.50, 0.75 and 1.00 bpp, tagged `012` … `100`),
plus the JPEG AI `results_summary.csv` of the test set (target rate → measured bpp). The data are not distributed.
Dataset: CVC-ClinicDB with the YOLO-SAM 2 split, under `${CDIP_WORKSPACE}/Segmentation/datasets/CVC-ClinicDB/CVC_clinicdb/`:

| Folder | Content |
|---|---|
| `PNG/Ground Truth/<id>.png` | binary masks |
| `JPEG-AI/<bpp>bpp/LatRepYUV/images/<split>/YHat_<id>_640x480_8bit_sRGB_<bpp>.pt` | latent input: a dict whose luma latent is `["model_y"]["y_hat"]` (`[1, 160, 30, 40]`) |
| `JPEG-AI/<bpp>bpp/LatRepYUV/labels/<split>/*.txt` | YOLO boxes (`cls cx cy w h`, normalised), the ground-truth box prompts |
| `JPEG-AI/<bpp>bpp/ImgDom/images/<split>/VM_<id>_640x480_8bit_sRGB_<bpp>.png` | decoded images |
| `JPEG-AI/OrigImgs/ImgDom/images/<split>/<id>.png` | uncompressed images |

`###bpp` in the config paths is replaced by the rate. Masks and boxes use the original 384×288 size; JPEG AI was run on
640×480 versions.

**Outputs** (`${CDIP_RESULTS}/Segmentation/SAM2/results/<Experiment_Name>/`; Optuna trials: `optuna/<study>/trial_<n>`):
- `Train_SAM2_Main_Func.py`: `phase_1/` (and `phase_2/` with MFT), each with `checkpoints/best_model.pt` (full SAM 2
  state dict, DT included) and `inference_<split>/inference_results.json` (`mIoU`, `mDice`);
- `Train_DT_Main_Func.py` (GDTT): `checkpoints/best_model.pt` (DT state dict) and `inference_<split>/inference_results.json`.

The YOLO detector that gives the box prompts at test time is cdip-detection's.

## Checkpoints and results

The trained checkpoints and the result files of the article (test results, statistics, figure data) are not
distributed with this repository. **The checkpoints are available on request:** write to the corresponding author,
Nicolas D. Vasconcellos (nicolas.vasconcellos@ulo.pt).

To reproduce the results with your own runs:

1. Prepare the data ([Data](#data)) and train the models with the scripts of `SAM2/Training/`, in the order of
   [SAM2/README.md](SAM2/README.md): SAM 2 on the decoded and on the original images, GDTT, then ProMIC and the
   baseline for each rate and data-loader seed.
2. Fill `SAM2/Utils/results_paths.py` with the paths of your runs. Each entry says what to put in it and which script
   reads it. The trained models that a later stage starts from (the decoded-image SAM 2 for GDTT, the GDTT-trained DT
   for MFT) are entries of the same file, so fill them as you go; the example run scripts
   `SAM2/Training/run_Train_SAM2_Main_Func.sh` and `run_Train_DT_Main_Func.sh` take them as variables at their top.
3. Run the analysis steps of [SAM2/README.md](SAM2/README.md) (seed statistics → BD metrics → p-values → figures).

## Citation

If you use this code, please cite the article ([CITATION.cff](CITATION.cff)):

```bibtex
@article{vasconcellos2026promic,
  author  = {Vasconcellos, Nicolas D. and Tavora, Luis M. N. and Miragaia, Rolando and Grilo, Carlos and Thomaz, Lucas A.},
  title   = {Efficient Medical Image Analysis in the {JPEG-AI} Compressed Domain},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {148358--148380},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3736317}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). The dependencies keep their own licenses: in cdip-sam2,
the SAM 2 code (Meta) is Apache-2.0 (its connected-components kernel BSD-3-Clause) and the YOLO-SAM 2 files keep the
terms of their authors; cdip-yolo (Ultralytics) is AGPL-3.0, which Ultralytics also applies to models derived from its
YOLO models (the YOLO detector that gives the box prompts). Models trained on CVC-ClinicDB are subject to the terms of
use of that dataset (research use only).
