"""Mean ± std over the data-loader seeds plus a significance test against the baseline, per rate (SAM 2, CVC-ClinicDB).

Two settings of the box prompts (``prompts``), groups taken from ``results_paths.paths_dict_CVC_Seg``:

- ``"gt"``: boxes from the ground-truth masks, groups ``ProMIC (2 Phases)`` and ``CD_Baseline`` (paper Table 13)
  -> ``VarSeed_CVC_ClinicDB_SAM2_<metric>_SigTests<out_suffix>.csv``;
- ``"yolo"``: boxes from YOLO, groups ``ProMIC_2Phases_FullCD`` / ``CD_Baseline_FullCD``, written as ``ProMIC_2Phases``
  / ``CD_Baseline`` -> ``VarSeed_CVC_ClinicDB_SAM2_FullCD_<metric>_SigTests<out_suffix>.csv``.

``aggregate_results``: one CSV per metric with ``Mean_<bpp>``, ``Std_Dev_<bpp>`` (population std) and ``P-value_<bpp>``
(the baseline group gets p = 1). CSVs use ``;`` and decimal ``,`` and are read by ``get_p-value_table.py``.
``test_type``: ``"paired_t"`` (``scipy.stats.ttest_rel``, values paired by seed order; the paper's test), ``"wilcoxon"``
(signed-rank, paired), ``"mann_whitney"`` (independent) or any other value: Welch's t-test (``ttest_ind``,
``equal_var=False``); ``paired_t`` / ``wilcoxon`` fall back to Welch's test when the groups have a different number of
values.

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_SAM2_py3.8``). Outputs in
``${CDIP_RESULTS}/Segmentation/SAM2/results/Significance_Tests/`` (``out_suffix = ""`` overwrites the published CSVs).
"""
from cdip_core import paths as cdip_paths
from cdip_segmentation.SAM2.Utils.results_paths import paths_dict_CVC_Seg
import os
import json
import numpy as np
import pandas as pd
from scipy import stats

PROMPTS = {
    # prompts: ({name in the CSV: group of paths_dict_CVC_Seg}, CSV name)
    "gt": ({"ProMIC (2 Phases)": "ProMIC (2 Phases)", "CD_Baseline": "CD_Baseline"},
           "VarSeed_CVC_ClinicDB_SAM2_{metric}_SigTests"),
    "yolo": ({"ProMIC_2Phases": "ProMIC_2Phases_FullCD", "CD_Baseline": "CD_Baseline_FullCD"},
             "VarSeed_CVC_ClinicDB_SAM2_FullCD_{metric}_SigTests"),
}


def aggregate_results(paths_dict, output_dir, file_name, baseline_group="CD_Baseline", test_type="paired_t"):
    """``paths_dict``: group -> rate -> seed -> result JSON; ``file_name``: CSV name with a ``{metric}`` field."""
    os.makedirs(output_dir, exist_ok=True)

    # Metrics: keys of the first json file
    first_path = next(path for group_data in paths_dict.values()
                      for bpp_data in group_data.values() for path in bpp_data.values())
    with open(first_path, "r") as f:
        metrics_list = list(json.load(f).keys())

    # data_store[metric][group][bpp] = [values over the seeds]
    data_store = {metric: {group: {} for group in paths_dict.keys()} for metric in metrics_list}
    for group, bpp_dict in paths_dict.items():
        for bpp, seed_dict in bpp_dict.items():
            for seed, path in seed_dict.items():
                with open(path, "r") as f:
                    for metric, value in json.load(f).items():
                        data_store[metric][group].setdefault(bpp, []).append(value)

    # One CSV per metric
    for metric in metrics_list:
        rows = []
        for group in paths_dict.keys():
            row = {"Model": group}
            for bpp in sorted(data_store[metric][group].keys()):
                current_values = data_store[metric][group][bpp]
                p_val = 1.0  # baseline group, or no baseline values at this rate
                if group != baseline_group:
                    baseline_values = data_store[metric][baseline_group].get(bpp, [])
                    if len(baseline_values) > 0:
                        can_pair = len(baseline_values) == len(current_values)
                        try:
                            if test_type == "paired_t" and can_pair:
                                _, p_val = stats.ttest_rel(baseline_values, current_values)
                            elif test_type == "wilcoxon" and can_pair:
                                _, p_val = stats.wilcoxon(baseline_values, current_values)
                            elif test_type == "mann_whitney":
                                _, p_val = stats.mannwhitneyu(baseline_values, current_values)
                            else:
                                _, p_val = stats.ttest_ind(baseline_values, current_values, equal_var=False)
                        except Exception as e:
                            print(f"Warning: Could not compute {test_type} for {metric} {bpp}: {e}")
                            p_val = np.nan
                row[f"Mean_{bpp}"] = np.mean(current_values)
                row[f"Std_Dev_{bpp}"] = np.std(current_values)
                row[f"P-value_{bpp}"] = p_val
            rows.append(row)

        filepath = os.path.join(output_dir, file_name.format(metric=metric))
        pd.DataFrame(rows).to_csv(filepath, index=False, sep=';', decimal=',')
        print(f"Saved: {filepath}")


if __name__ == "__main__":
    prompts = ["gt", "yolo"]        # "gt" (Table 13) and / or "yolo"
    baseline_group = "CD_Baseline"
    test_type = "paired_t"          # "paired_t", "wilcoxon", "mann_whitney" or Welch's t-test
    out_suffix = "_Check"           # "" overwrites the published CSVs

    for p in prompts:
        groups, name = PROMPTS[p]
        paths_dict = {csv_name: paths_dict_CVC_Seg[group] for csv_name, group in groups.items()}
        aggregate_results(paths_dict, cdip_paths.RESULTS + "/Segmentation/SAM2/results/Significance_Tests",
                          name + out_suffix + ".csv", baseline_group=baseline_group, test_type=test_type)
