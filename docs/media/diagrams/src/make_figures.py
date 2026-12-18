"""Rebuild the pipeline diagram and result charts in docs/media/diagrams.

Classifier values are read from results/; ViT and FID values come from the run
histories and docs/slides.pdf. Needs matplotlib.
Run from the repository root: python docs/media/diagrams/src/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "text.color": INK,
                     "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": INK, "font.size": 12})


def auc(family, run):
    path = ROOT / f"results/{family}/metrics/{run}.json"
    return json.loads(path.read_text())["metrics"]["auc_roc"]


def blur_drop(checkpoint):
    """Mean confidence lost at sigma 8 over the four image sources."""
    with open(ROOT / "results/cnn/xai/frequency.csv") as f:
        values = [-float(r["conf_drop_sigma_8"]) for r in csv.DictReader(f) if r["checkpoint"] == checkpoint]
    return sum(values) / len(values)


def chart(name, rows, top, ticks, fmt, title, subtitle, left=0.27):
    """Horizontal bars; rows are (label, value, color)."""
    fig, ax = plt.subplots(figsize=(9, 1.5 + 0.56 * len(rows)), dpi=150)
    h = fig.get_figheight()
    fig.subplots_adjust(left=left, right=0.94, top=1 - 1.0 / h, bottom=0.38 / h)
    for i, (_, value, color) in enumerate(rows):
        ax.barh(-i, value, 0.5, color=color)
        ax.text(value + 0.012 * top, -i, fmt.format(value), va="center", fontweight="bold")
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.set_xticks(ticks)
    ax.set_ylim(-len(rows) + 0.45, 0.55)
    ax.set_xlim(0, top)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    fig.text(0.03, 1 - 0.32 / h, title, fontsize=16, fontweight="bold", va="center")
    fig.text(0.03, 1 - 0.66 / h, subtitle, fontsize=11.5, color=MUTED, va="center")
    fig.savefig(OUT / name)
    plt.close(fig)
    print(name, [(r[0], round(r[1], 4)) for r in rows])


def pipeline():
    fig, ax = plt.subplots(figsize=(12, 5.4), dpi=150)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.4); ax.axis("off")

    def box(x, y, w, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, 1.15, boxstyle="round,pad=0,rounding_size=0.1",
                                    facecolor=color + "14", edgecolor=color, linewidth=1.4))
        ax.text(x + w / 2, y + 0.82, title, ha="center", va="center", fontweight="bold", fontsize=12.5)
        ax.text(x + w / 2, y + 0.38, body, ha="center", va="center", fontsize=10, color=MUTED, linespacing=1.35)

    def arrow(a, b):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#8a8a8a", linewidth=1.4, shrinkA=3, shrinkB=3))

    ax.text(0.3, 5.05, "Detect: real or fake?", fontsize=14, fontweight="bold", color=BLUE)
    box(0.3, 3.55, 2.5, "DeepFakeFace", "30k real faces\n90k fakes, 3 generators", BLUE)
    box(3.4, 3.55, 2.5, "Classifiers", "MLP, RegNet CNN,\nViT-B/16", BLUE)
    box(6.5, 3.55, 2.5, "Explainability probes", "face overlap, masking,\nblur robustness", BLUE)
    box(9.5, 3.55, 2.2, "Face penalty", "heat outside the face\nadds to the loss", BLUE)
    for a, b in ((2.8, 3.4), (5.9, 6.5), (9.0, 9.5)):
        arrow((a, 4.12), (b, 4.12))
    ax.plot([10.6, 10.6, 4.65], [3.5, 3.15, 3.15], color="#8a8a8a", linewidth=1.4)
    arrow((4.65, 3.1), (4.65, 3.6))
    ax.text(7.6, 3.0, "retrain", ha="center", va="top", fontsize=10.5, color=MUTED)

    ax.text(0.3, 2.2, "Generate: new fake faces", fontsize=14, fontweight="bold", color=ORANGE)
    box(0.3, 0.6, 2.5, "Real faces", "cropped to the face\nwith YuNet", ORANGE)
    box(3.4, 0.6, 2.5, "Generators", "WGAN-GP and\ndiffusion U-Net", ORANGE)
    box(6.5, 0.6, 2.5, "Generated faces", "32, 64 or 128 px", ORANGE)
    box(9.5, 0.6, 2.2, "Evaluation", "FID, SWD,\nprecision, recall", ORANGE)
    for a, b in ((2.8, 3.4), (5.9, 6.5), (9.0, 9.5)):
        arrow((a, 1.17), (b, 1.17))
    fig.savefig(OUT / "pipeline.png")
    plt.close(fig)


if __name__ == "__main__":
    chart("classifier-results.png", [
        ("MLP", max(auc("mlp", f"mlp_metrics_{n}") for n in ("1st", "2nd", "3rd")), BLUE),
        ("ViT-B/16 + face penalty", 0.9741, BLUE),
        ("CNN + face penalty", auc("cnn", "cam_reg_metrics_9th"), BLUE),
        ("CNN (RegNet)", auc("cnn", "cnn_metrics_13th"), BLUE)],
        1.1, [0, 0.25, 0.5, 0.75, 1], "{:.4f}", "The CNN separates real from fake almost perfectly",
        "Test AUC, higher is better; 0.5 is guessing. All three generators seen in training")
    chart("unseen-generators.png", [
        ("None", auc("cnn", "cnn_metrics_13th"), BLUE),
        ("Inpainting", auc("cnn", "cnn_metrics_14th"), BLUE),
        ("Text-to-image", auc("cnn", "cnn_metrics_16th"), BLUE),
        ("InsightFace", auc("cnn", "cnn_metrics_15th"), BLUE),
        ("Inpainting + text-to-image", auc("cnn", "cnn_metrics_20th"), BLUE),
        ("InsightFace + text-to-image", auc("cnn", "cnn_metrics_18th"), BLUE),
        ("Inpainting + InsightFace", auc("cnn", "cnn_metrics_19th"), ORANGE)],
        1.1, [0, 0.25, 0.5, 0.75, 1], "{:.4f}", "Training on text-to-image fakes alone is not enough",
        "CNN test AUC by generators left out of training, higher is better", left=0.29)
    chart("blur-robustness.png", [
        ("CNN, no penalty", blur_drop("best_cnn_13th.pth"), ORANGE),
        ("Penalty 0.5, 128 px", blur_drop("best_cam_reg_1st.pth"), BLUE),
        ("Penalty 0.5, 224 px", blur_drop("best_cam_reg_3rd.pth"), BLUE),
        ("Penalty 2.0, 224 px", blur_drop("best_cam_reg_7th.pth"), BLUE),
        ("Penalty 2.0, blur training", blur_drop("best_cam_reg_9th.pth"), BLUE)],
        0.8, [0, 0.2, 0.4, 0.6, 0.8], "{:.2f}", "The final face-penalty CNN barely reacts to blur",
        "Mean confidence lost under heavy blur (sigma 8), lower is better")
    chart("generator-fid.png", [
        ("GAN, 32 px", 25.9377, BLUE), ("GAN, 64 px", 26.2939, BLUE), ("GAN, 128 px", 30.17, BLUE),
        ("Diffusion v7, 32 px", 42.2079, ORANGE), ("Diffusion v6, 64 px", 45.177, ORANGE)],
        55, [0, 10, 20, 30, 40, 50], "{:.1f}", "The GAN scored better than diffusion",
        "Fréchet Inception Distance (FID), lower is better", left=0.22)
    pipeline()
