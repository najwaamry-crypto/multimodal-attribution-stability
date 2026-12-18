"""Regenerate manuscript Figures 3-5 from archived aggregate plot values."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
PACKAGED_DATA = ROOT / "figure_source_values.csv"

with PACKAGED_DATA.open(
    encoding="utf-8", newline=""
) as file:
    rows = tuple(csv.DictReader(file))

MODELS = ("E01", "E02", "E08", "E09", "T01", "T02")
COLORS = dict(zip(MODELS, ("#315D7C", "#C78948", "#388577", "#76A99B",
                          "#796396", "#AE9AC2")))
INK = "#283437"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 11,
    "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": .75,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
})


def values(figure, panel, metric, models):
    matching = {
        row["model"]: row
        for row in rows
        if (row["figure"], row["panel"], row["metric"]) == (str(figure), panel, metric)
    }
    selected = [matching[model] for model in models]
    means = [float(row["mean"]) for row in selected]
    deviations = [float(row["seed_sd"]) for row in selected if row["seed_sd"]]
    assert not deviations or len(deviations) == len(means)
    return means, deviations or None


def style(ax, title, ylabel, limits):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=9)
    ax.set(ylabel=ylabel, ylim=limits)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E8E8", linewidth=.65)
    ax.tick_params(width=.7, length=3)


def bars(ax, figure, panel, metric, models, label_values=False):
    means, deviations = values(figure, panel, metric, models)
    ax.bar(models, means, width=.67, color=[COLORS[m] for m in models],
           edgecolor=INK, linewidth=.45, yerr=deviations,
           error_kw={"ecolor": INK, "elinewidth": .9, "capsize": 3, "capthick": .9})
    if label_values:
        offset = .03 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        for index, mean in enumerate(means):
            top = mean + (deviations[index] if deviations else 0)
            label = "≈0" if 0 < mean < 1e-6 else f"{mean:.3f}"
            ax.text(index, top+offset, label, ha="center", va="bottom", fontsize=10)


def save(fig, name):
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=600, facecolor="white")
    plt.close(fig)


fig, (locked, validation) = plt.subplots(
    1, 2, figsize=(11.8, 3.9), layout="constrained",
    gridspec_kw={"width_ratios": [4, 6]},
)
for ax, title in [(locked, "(a) Locked test"), (validation, "(b) Exploratory validation")]:
    style(ax, title, "Mean probability total variation" if ax is locked else "", (0, .08))
    ax.set_yticks(np.arange(5) * .02)
bars(locked, 3, "A", "probability_TV", MODELS[:4], label_values=True)
bars(validation, 3, "B", "probability_TV", MODELS, label_values=True)
save(fig, "fig3_modality_order_sensitivity")

fig, (seed, reference) = plt.subplots(1, 2, figsize=(11.8, 4), layout="constrained")
style(seed, "(a) Cross-seed reproducibility", "Mean pairwise IG-profile L1 distance", (0, .7))
bars(seed, 4, "A", "cross_seed_signed_IG_L1", MODELS, label_values=True)
style(reference, "(b) IG reference sensitivity", "Mean permutation-induced IG L1 displacement", (0, .44))
reference_models = ("E01", "E02", "T01")
x = np.arange(len(reference_models))
# Hatching encodes reference choice while preserving each configuration's color.
for shift, metric, hatch, legend in [
    (-.18, "zero_reference_IG_L1", None, "Zero reference"),
    (.18, "four_reference_IG_L1", "///", "Multiple training references"),
]:
    means, deviations = values(4, "B", metric, reference_models)
    reference.bar(x+shift, means, .34, label=legend, hatch=hatch,
                  color=[COLORS[m] for m in reference_models], edgecolor=INK,
                  linewidth=.6, yerr=deviations,
                  error_kw={"ecolor": INK, "elinewidth": .9, "capsize": 3, "capthick": .9})
reference.set_xticks(x, reference_models)
reference.legend(handles=[
    Patch(facecolor="white", edgecolor=INK, label="Zero reference"),
    Patch(facecolor="white", edgecolor=INK, hatch="///", label="Multiple training references"),
], loc="upper right", frameon=False, fontsize=9.5)
save(fig, "fig4_explanation_reproducibility_baselines")

fig, (scatter, ablation, deletion) = plt.subplots(
    1, 3, figsize=(12.4, 4.1), layout="constrained",
    gridspec_kw={"width_ratios": [1.18, 1, 1]},
)
style(scatter, "(a) Stability and agreement", "IG-ablation top-1 agreement", (.70, 1))
scatter.set(xlabel="Permutation-induced IG L1 displacement", xlim=(0, .30))
scatter.grid(axis="x", color="#E2E8E8", linewidth=.65)
xs, _ = values(5, "A", "permutation_IG_L1", MODELS)
ys, _ = values(5, "A", "IG_ablation_top1", MODELS)
for model, x_pos, y_pos, dy in zip(MODELS, xs, ys, (4, 4, -9, 4, 4, 4)):
    scatter.scatter(x_pos, y_pos, color=COLORS[model], edgecolors=INK,
                    linewidths=.45, s=30, zorder=3, clip_on=False)
    scatter.annotate(model, (x_pos, y_pos), xytext=(5, dy),
                     textcoords="offset points", fontsize=9)
style(ablation, "(b) Ablation agreement", "IG-ablation top-1 agreement", (.65, 1))
bars(ablation, 5, "B", "IG_ablation_top1", MODELS)
style(deletion, "(c) Progressive deletion", "Signed normalized midrank", (.30, 1))
bars(deletion, 5, "C", "signed_deletion_midrank", MODELS)
deletion.axhline(.5, color=INK, linewidth=.9, linestyle="--")
save(fig, "fig5_stability_behavioral_agreement")
