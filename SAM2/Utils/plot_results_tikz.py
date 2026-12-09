"""Rate-metric figures of the SAM 2 segmentation results on CVC-ClinicDB (paper Figures 15 and 16) as hand-written PGFPlots/TikZ.

Each curve is drawn against the measured mean bpp of the dataset's JPEG AI test-set ``results_summary.csv``:

- ``"orig"``: the model on the uncompressed images (one test result), a dashed horizontal line over the x range;
- ``"decoded"``: the pixel-domain model on the decoded images, one run per rate (the preset's ``reference``);
- a row name of the seed-statistics CSV (``get_stddev_seeds.py`` output): seed mean ± std error bars.

Values in [0, 1] are shown in %. ``FIGURES`` holds one preset per paper figure (Figure 15: box prompts from the ground-truth masks, Figure 16: box prompts from YOLO, "FullCD"); the paper's legends were
then edited in the paper sources. Runs: ``results_paths.py``.

Edit the variables under ``if __name__ == "__main__":`` and run the script (e.g. ``venv_SAM2_py3.8``). Output: the preset's ``out`` path
with ``<metric>`` and ``<out_suffix>`` filled in (``out_suffix = ""`` overwrites the existing figure files).
"""
from cdip_core import paths as cdip_paths
from cdip_segmentation.SAM2.Utils.results_paths import (reference_paths_CVC_Seg, reference_paths_CVC_Seg_FullCD,
                                                        orig_images_path_CVC_Seg, orig_images_path_CVC_Seg_FullCD)
import json
import os
import pandas as pd

LABELS = {
    "orig": "Orig. Im.",
    "decoded": "Dec. Im.",
    "CD_Baseline": "Baseline",
    "CD_Baseline_FullCD": "Baseline",
    "CD_Baseline_MultiScale": r"\cite{jpeg_ai_multiscale_face_det}",
    "ProMIC (2 Phases)": "Proposed",
    "ProMIC_2Phases_FullCD": "Proposed",
}
METRIC_LABELS = {"map": r"AP (\%)", "map50": r"AP50 (\%)", "map75": r"AP75 (\%)", "AP": r"AP (\%)", "AP50": r"AP50 (\%)",
                 "AP75": r"AP75 (\%)", "mDice": r"mDice (\%)", "mIoU": r"mIoU (\%)"}
METRIC_SCALE = {"map": 100, "map50": 100, "map75": 100, "mDice": 100, "mIoU": 100}  # [0, 1] metrics -> %
COLORS = ["blue", "EF553B", "00CC96", "19D3F3", "purple", "teal", "brown"]
MARKS = ["mark=none, ", "mark=square*, ", "mark=otimes*, ", "mark=diamond*, ", "mark=star, ", "mark=pentagon*, ",
         "mark=oplus*, "]

_GRAPHS = cdip_paths.RESULTS + "/Segmentation/SAM2/results/graphs/paper/CVC_ClinicDB_Seg"
_STATS = cdip_paths.RESULTS + "/Segmentation/SAM2/results/VarSeed_{metric}_Opt.csv"
FIGURES = {
    "fig15": dict(reference=reference_paths_CVC_Seg, orig=orig_images_path_CVC_Seg, x_range=[-0.1, 0.9],
                  metrics=["mIoU", "mDice"], groups=["orig", "decoded", "CD_Baseline", "ProMIC (2 Phases)"],
                  stats_csv=_STATS, out=_GRAPHS + "/plot_CVC_ClinicDB_Seg_{metric}_stats{suffix}.tex"),
    "fig16": dict(reference=reference_paths_CVC_Seg_FullCD, orig=orig_images_path_CVC_Seg_FullCD, x_range=[-0.1, 0.9],
                  metrics=["mIoU", "mDice"], groups=["orig", "decoded", "CD_Baseline_FullCD", "ProMIC_2Phases_FullCD"],
                  stats_csv=_STATS, out=_GRAPHS + "/plot_CVC_ClinicDB_Seg_{metric}_stats_FullCD{suffix}.tex"),
}


def create_tikz_plot(groups, metric, output_tex, bpp_csv, x_range, stats_csv=None, orig_result=None, runs=None,
                     labels=None, plot_error_bars=True):
    """Write one PGFPlots figure. ``groups``: ``"orig"`` (``orig_result``), a key of ``runs`` (``{target rate: test
    result}``, e.g. ``"decoded"``) or a ``Model`` row of ``stats_csv``; colours and marks follow the order of ``groups``."""
    labels = {**LABELS, **(labels or {})}
    scale = METRIC_SCALE.get(metric, 1)
    bpp_map = pd.read_csv(bpp_csv)
    bpp_of = lambda target: bpp_map.loc[bpp_map["Target Bpp"] == float(target), "Bpp Mean"].values[0]
    stats = pd.read_csv(stats_csv, sep=";") if stats_csv else None

    tikz = [r"\begin{tikzpicture}[font=\scriptsize]",
            r"\tikzstyle{every node} = [font=\scriptsize]",
            r"\definecolor{00CC96}{HTML}{00CC96}",
            r"\definecolor{19D3F3}{HTML}{19D3F3}",
            r"\definecolor{EF553B}{HTML}{EF553B}",
            r"\begin{axis}[",
            r"    width=\linewidth, height=16em,",
            f"    xmin={x_range[0]},",
            f"    xmax={x_range[1]},",
            r"    legend style={",
            r"        at={(0.5,1.04)}, ",
            r"        anchor=south, ",
            f"        legend columns={len(groups)},",
            r"        /tikz/every even column/.append style={column sep=5pt}",
            r"    },",
            r"    xmajorgrids,",
            r"    ymajorgrids,",
            f"    ylabel={METRIC_LABELS.get(metric, metric)},",
            r"    xlabel=bpp,",
            r"    ylabel style={yshift=-0.1cm},",
            r"    xlabel style={yshift=0.2cm}",
            r"]"]

    for i, group in enumerate(groups):
        color, mark = COLORS[i % len(COLORS)], MARKS[i % len(MARKS)]
        if group == "orig":
            with open(orig_result, "r") as f:
                value = json.load(f)[metric] * scale
            tikz += [r"\addplot[" + mark + r"dashed, color=" + color + "] coordinates {",
                     f"({x_range[0]}, {value}) ({x_range[1]}, {value})", r"};"]
        elif runs is not None and group in runs:
            tikz.append(r"\addplot+[" + mark + r"color=" + color + ", thick] coordinates {")
            for target, json_file in runs[group].items():
                with open(json_file, "r") as f:
                    tikz.append(f"({bpp_of(target):.3f}, {json.load(f)[metric] * scale:.3f})")
            tikz.append(r"};")
        else:
            row = stats[stats["Model"] == group].iloc[0]
            mean_cols = [c for c in stats.columns if c.startswith("Mean")]
            std_cols = [c for c in stats.columns if c.startswith("Std")]
            if plot_error_bars:
                tikz.append(r"\addplot+[" + mark + r"color=" + color + r", error bars/.cd, y dir=both, y explicit] coordinates {")
            else:
                tikz.append(r"\addplot+[" + mark + r"color=" + color + ", thick] coordinates {")
            for mc, sc in zip(mean_cols, std_cols):
                x, y, e = bpp_of(mc.replace("Mean_", "")), row[mc] * scale, row[sc] * scale
                tikz.append(f"({x:.3f}, {y:.3f}) +- (0, {e:.3f})" if plot_error_bars else f"({x:.3f}, {y:.3f})")
            tikz.append(r"};")
        tikz.append(r"\addlegendentry{" + labels.get(group, group) + "}")

    tikz += [r"\end{axis}", r"\end{tikzpicture}"]
    with open(output_tex, "w") as f:
        f.write("\n".join(tikz))
    print(f"TikZ figure saved to: {output_tex}")


def make_figure(preset, metric, out_suffix="", **overrides):
    """Write the figure of a ``FIGURES`` preset (``overrides`` replace preset entries) for one metric."""
    fig = {**preset, **overrides}
    output_tex = fig["out"].format(metric=metric, suffix=out_suffix)
    os.makedirs(os.path.dirname(output_tex), exist_ok=True)
    reference = fig["reference"]
    runs = {"decoded": {k: v for k, v in reference.items() if k != "csv_file"}, **fig.get("runs", {})}
    create_tikz_plot(fig["groups"], metric, output_tex, reference["csv_file"], fig["x_range"],
                     stats_csv=fig["stats_csv"].format(metric=metric), orig_result=fig["orig"], runs=runs,
                     labels=fig.get("labels"), plot_error_bars=fig.get("plot_error_bars", True))


if __name__ == "__main__":
    figures = ["fig15", "fig16"]             # keys of FIGURES
    out_suffix = "_Check"           # "" overwrites the existing figure files

    for name in figures:
        for metric in FIGURES[name]["metrics"]:
            make_figure(FIGURES[name], metric, out_suffix)
