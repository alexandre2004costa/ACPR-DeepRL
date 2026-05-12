"""
Summarize all cnn_metrics_*.json files into grouped tables.

Groups runs by held-out configuration so we can compare how the model
behaves when each fake generator is withheld from training.
"""

import json
import re
import glob
import os
from collections import defaultdict

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.dirname(SCRIPTS_DIR)
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
BASELINE_RUN = "13th"


def _parse_notes(notes):
    """Extract dropout and backbone-LR from the run_notes string."""
    dropout = None
    m = re.search(r"drop(\d+\.?\d*)", notes)
    if m:
        dropout = float(m.group(1))

    bb_lr = None
    m = re.search(r"bbLR(\d+\.?\d*)", notes)
    if m:
        bb_lr = float(m.group(1))

    return dropout, bb_lr


def load_all_metrics():
    runs = []
    for path in sorted(glob.glob(os.path.join(METRICS_DIR, "cnn_metrics_*.json"))):
        with open(path) as f:
            d = json.load(f)
        cfg   = d.get("config", {})
        m     = d.get("metrics", {})
        notes = d.get("run_notes", "")

        # ── Normalise held_out ────────────────────────────────────────────────
        held_out = cfg.get("held_out_sources")
        if held_out is None:
            # Very old format: single key stored as a string (or literal "None").
            ho_single = cfg.get("held_out_source")
            if ho_single and ho_single != "None":
                held_out = [ho_single]
            elif "held_out_" in notes:
                tag = notes.split("held_out_")[1].split(",")[0].strip()
                held_out = [s.strip() for s in tag.split("_") if s]
            else:
                held_out = []

        train_sources = cfg.get("train_sources") or []
        augmentation  = cfg.get("augmentations", "?")

        # Prefer config fields; fall back to notes parsing.
        dropout = cfg.get("dropout_head_p")
        bb_lr   = cfg.get("backbone_lr_factor")
        if dropout is None or bb_lr is None:
            nd, nb = _parse_notes(notes)
            if dropout is None:
                dropout = nd
            if bb_lr is None:
                bb_lr = nb

        runs.append({
            "label":         d.get("run_label", "?"),
            "index":         d.get("run_index", 0),
            "notes":         notes,
            "held_out":      tuple(sorted(held_out)),
            "train_sources": train_sources,
            "augmentation":  augmentation,
            "dropout":       dropout,
            "bb_lr":         bb_lr,
            "acc":           m.get("test_accuracy"),
            "auc":           m.get("auc_roc"),
            "macro_f1":      m.get("macro_f1"),
            "real_recall":   m.get("real_recall"),
            "fake_recall":   m.get("fake_recall"),
        })
    return sorted(runs, key=lambda r: r["index"])


def fmt(v):
    if v is None:
        return "   —   "
    return f"{v*100:6.2f}%"


def held_out_label(ho_tuple):
    if not ho_tuple:
        return "none  (all sources trained)"
    return ", ".join(ho_tuple)


def print_table(runs, title):
    cols = [
        ("Run",       8,  lambda r: r["label"]),
        ("Aug",       7,  lambda r: r["augmentation"][:7]),
        ("Drop",      5,  lambda r: f"{r['dropout']:.1f}" if r["dropout"] is not None else " —  "),
        ("bbLR",      5,  lambda r: f"{r['bb_lr']:.1f}"   if r["bb_lr"]   is not None else " —  "),
        ("Accuracy", 10,  lambda r: fmt(r["acc"])),
        ("AUC-ROC",  10,  lambda r: fmt(r["auc"])),
        ("MacroF1",  10,  lambda r: fmt(r["macro_f1"])),
        ("Real-Rec", 10,  lambda r: fmt(r["real_recall"])),
        ("Fake-Rec", 10,  lambda r: fmt(r["fake_recall"])),
    ]
    header = "  ".join(f"{c[0]:<{c[1]}}" for c in cols)
    sep    = "  ".join("-" * c[1] for c in cols)
    print(f"\n{'='*len(sep)}")
    print(f"  {title}")
    print(f"{'='*len(sep)}")
    print(header)
    print(sep)
    for r in runs:
        marker = "  ◄ BASELINE" if r["label"] == BASELINE_RUN else ""
        row = "  ".join(f"{c[2](r):<{c[1]}}" for c in cols)
        print(row + marker)
    print(sep)


def main():
    runs = load_all_metrics()
    groups = defaultdict(list)
    for r in runs:
        groups[r["held_out"]].append(r)

    print(f"\n{'#'*74}")
    print("  CNN METRICS — grouped by held-out source(s)")
    print(f"  Baseline = run {BASELINE_RUN}  (all 3 sources, minimal aug)")
    print(f"{'#'*74}")

    # Print all-sources group first, then each held-out group in sorted order.
    order = [()]
    for key in sorted(groups.keys()):
        if key != ():
            order.append(key)

    for key in order:
        if key not in groups:
            continue
        title = f"Held-out: {held_out_label(key)}"
        print_table(groups[key], title)

    # ── Cross-group summary ───────────────────────────────────────────────────
    print(f"\n\n{'='*74}")
    print("  SUMMARY — best & worst AUC per group")
    print(f"  (lower AUC = model fails to generalise to the held-out source)")
    print(f"{'='*74}")
    hdr = f"  {'Held-out':<30}  {'#':>3}  {'Best AUC':>9}  {'Worst AUC':>10}  {'Drop-off':>9}  Best run"
    print(hdr)
    print(f"  {'-'*30}  {'---':>3}  {'-'*9}  {'-'*10}  {'-'*9}  --------")

    baseline_auc = next((r["auc"] for r in runs if r["label"] == BASELINE_RUN), None)

    for key in order:
        if key not in groups:
            continue
        grp  = groups[key]
        aucs = [r["auc"] for r in grp if r["auc"] is not None]
        if not aucs:
            continue
        best  = max(aucs)
        worst = min(aucs)
        brun  = next(r["label"] for r in grp if r["auc"] == best)
        drop  = (baseline_auc - worst) if baseline_auc else None
        drop_s = f"-{drop*100:.2f}%" if drop is not None else "   —"
        label = held_out_label(key)
        print(f"  {label:<30}  {len(grp):>3}  {best*100:>8.2f}%  {worst*100:>9.2f}%  {drop_s:>9}  {brun}")

    print(f"  {'='*74}\n")
    print("  Interpretation guide:")
    print("  • Drop-off ≈ 0 → holding out that source has no effect (easy / redundant signal)")
    print("  • Large drop-off → model can't generalise to that source (it's the hard one)")
    print("  • Low Fake-Rec with high Real-Rec → model classifies those fakes as real\n")


if __name__ == "__main__":
    main()
