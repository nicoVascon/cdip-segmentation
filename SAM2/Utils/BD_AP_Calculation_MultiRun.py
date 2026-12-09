"""BD metrics of the seed-mean curves of the SAM 2 models (paper Tables 7 and 8, CVC-ClinicDB) against the pixel-domain
reference (SAM 2 on the decoded images).

The comparison curves are the ``Mean_<rate>`` columns of the seed statistics ``VarSeed_<metric>_Opt.csv``
(``get_stddev_seeds.py``); the reference is one run per rate (``results_paths.py``). Both curves use the measured mean
bpp of the JPEG AI test-set ``results_summary.csv`` (linear axis), are interpolated with PCHIP and integrated with
Simpson's rule (``scipy.integrate.simps``, 200 points); the BD value is the average difference (model - reference) over
the common rate range, metrics in [0, 1] (x100 for pp). Two settings of the box prompts (``prompts``):

- ``"gt"``: boxes from the ground-truth masks; reference ``reference_paths_CVC_Seg``, the rows without ``_FullCD``
  (Table 7) -> ``bd_metrics_from_means_bpp<out_suffix>.csv``;
- ``"yolo"``: boxes from the compressed-domain YOLO detector ("FullCD"); reference ``reference_paths_CVC_Seg_FullCD``,
  the ``_FullCD`` rows (Table 8) -> ``bd_metrics_from_means_bpp_FullCD<out_suffix>.csv``.

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_SAM2_py3.8``; ``simps`` was
removed in SciPy 1.14). Outputs in ``${CDIP_RESULTS}/Segmentation/SAM2/results/`` (``out_suffix = ""`` overwrites the
published CSVs).
"""
from cdip_core import paths as cdip_paths
from cdip_segmentation.SAM2.Utils.results_paths import reference_paths_CVC_Seg, reference_paths_CVC_Seg_FullCD
import json
import pandas as pd
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import simps

PROMPTS = {
    # prompts: (reference, keep rows whose name ends with "_FullCD", output name)
    "gt": (reference_paths_CVC_Seg, False, "bd_metrics_from_means_bpp"),
    "yolo": (reference_paths_CVC_Seg_FullCD, True, "bd_metrics_from_means_bpp_FullCD"),
}


def calculate_bd_from_curves(bpp1, metric1, bpp2, metric2):
    """Average difference curve 2 - curve 1 over the common bpp range (PCHIP, Simpson on 200 points)."""
    bpp1, metric1 = zip(*sorted(zip(bpp1, metric1)))
    bpp2, metric2 = zip(*sorted(zip(bpp2, metric2)))
    interp1 = PchipInterpolator(bpp1, metric1)
    interp2 = PchipInterpolator(bpp2, metric2)
    bpp_min = max(min(bpp1), min(bpp2))
    bpp_max = min(max(bpp1), max(bpp2))
    x = np.linspace(bpp_min, bpp_max, 200)
    return (simps(interp2(x), x) - simps(interp1(x), x)) / (bpp_max - bpp_min)


def bpp_mean(csv_data, target_bpp):
    """Measured mean bpp of a target rate in the JPEG AI ``results_summary.csv``."""
    values = csv_data.loc[csv_data["Target Bpp"] == float(target_bpp), "Bpp Mean"].values
    if len(values) == 0:
        raise ValueError(f"No Bpp Mean found for Target Bpp={target_bpp}")
    return values[0]


def load_reference_model_curve(reference_dict, metric):
    """(measured mean bpp, metric) of the reference runs (target rate -> result JSON)."""
    csv_data = pd.read_csv(reference_dict["csv_file"])
    bpp_values, metric_values = [], []
    for target_bpp, json_path in reference_dict.items():
        if target_bpp == "csv_file":
            continue
        bpp_values.append(bpp_mean(csv_data, target_bpp))
        with open(json_path, "r") as f:
            metric_values.append(json.load(f)[metric])
    return np.array(bpp_values), np.array(metric_values)


def load_comparison_curves(metric_csv_path, reference_csv_path, full_cd):
    """{model: (measured mean bpp, seed means)} of the seed-statistics CSV rows (``_FullCD`` rows if ``full_cd``,
    else the others)."""
    metric_df = pd.read_csv(metric_csv_path, sep=";")
    bpp_df = pd.read_csv(reference_csv_path)
    metric_cols = [c for c in metric_df.columns if c.startswith("Mean_")]
    bpp_values = np.array([bpp_mean(bpp_df, c.replace("Mean_", "")) for c in metric_cols])
    return {row["Model"]: (bpp_values, row[metric_cols].values.astype(float))
            for _, row in metric_df.iterrows() if row["Model"].endswith("_FullCD") == full_cd}


def compute_all_bd_metrics(statistic_data, metrics, reference_dict, full_cd, output_csv):
    """BD of each model vs the reference for each metric -> CSV (rows: models in alphabetical order, columns: metrics)."""
    results = {}
    for metric in metrics:
        print(f"Processing BD for {metric} ...")
        bpp_ref, metric_ref = load_reference_model_curve(reference_dict, metric)
        curves = load_comparison_curves(statistic_data[metric], reference_dict["csv_file"], full_cd)
        results[metric] = {model: calculate_bd_from_curves(bpp_ref, metric_ref, bpp_m, metric_m)
                           for model, (bpp_m, metric_m) in curves.items()}
    pd.DataFrame(results).sort_index().to_csv(output_csv, sep=";", decimal=".")  # rows in alphabetical order
    print(f"Saved BD-metrics to: {output_csv}")


if __name__ == "__main__":
    prompts = ["gt", "yolo"]        # "gt" (Table 7) and / or "yolo" (Table 8)
    metrics = ["mIoU", "mDice"]
    out_suffix = "_Check"           # "" overwrites the published CSVs

    results_dir = cdip_paths.RESULTS + "/Segmentation/SAM2/results"
    statistic_data = {metric: f"{results_dir}/VarSeed_{metric}_Opt.csv" for metric in metrics}
    for p in prompts:
        reference, full_cd, name = PROMPTS[p]
        compute_all_bd_metrics(statistic_data, metrics, reference, full_cd, f"{results_dir}/{name}{out_suffix}.csv")
