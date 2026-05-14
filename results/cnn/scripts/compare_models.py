"""
Unified model-comparison table.

Combines:
  • Config & standard metrics from *_metrics_*.json files in this folder
  • XAI scores from CSVs produced by the three probes in classifier/xai/:
       - localization_score.py   (Grad-CAM ∩ face)        → loc_score
       - face_mask_test.py       (face vs background)      → face_rel
       - frequency_test.py       (Gaussian blur robustness)→ blur_drop

So you can see, in one place, how each config (held-out source, augmentation,
λ_max, dropout, etc.) affects both the headline accuracy AND whether the model
is actually looking at faces / using semantic features.

Usage:
  python compare_models.py                              # all runs, no XAI
  python compare_models.py --xai-dir .                  # join XAI CSVs from cwd
  python compare_models.py --sort auc desc              # sort by AUC descending
  python compare_models.py --filter held_out=insight    # filter rows
  python compare_models.py --csv comparison.csv         # save CSV
  python compare_models.py --markdown comparison.md     # save Markdown
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
THIS_DIR    = os.path.dirname(SCRIPTS_DIR)        # results/cnn/
METRICS_DIR = os.path.join(THIS_DIR, "metrics")
MODELS_DIR  = os.path.join(THIS_DIR, "models")


# ── Manual name overrides ────────────────────────────────────────────────────
# Keyed by `run` (the short id, e.g. "cam_reg_9th", "cnn_22nd"). Entries here
# take priority over the auto-generated name from make_name(); every other run
# still gets the descriptive auto-name. Useful when a metrics JSON has stale or
# wrong labels and you don't want to touch the file.
MANUAL_NAMES: dict[str, str] = {
     "cam_reg_9th": "reg_all_aug2_224_lam2",   # 9th run mislabeled as 6th inside JSON
}

# Runs to skip entirely from the table (same `run` id as above).
EXCLUDE_RUNS: set[str] = {
    # "cnn_7th",
}


# ── 1. Load metrics JSONs ─────────────────────────────────────────────────────
def _parse_notes(notes: str) -> dict:
    """Pull dropout / bbLR / lambda info out of the run_notes string when
    those fields aren't stored in `config` (older runs)."""
    out = {}
    m = re.search(r"drop(\d+\.?\d*)", notes)
    if m: out["dropout"] = float(m.group(1))
    m = re.search(r"bbLR(\d+\.?\d*)", notes)
    if m: out["bb_lr"] = float(m.group(1))
    m = re.search(r"lam(\d+\.?\d*)", notes)
    if m: out["lambda_max"] = float(m.group(1))
    return out


def _normalise_held_out(cfg: dict, notes: str) -> list[str]:
    """Return a sorted list of held-out source names."""
    ho = cfg.get("held_out_sources")
    if ho is None:
        single = cfg.get("held_out_source")
        if single and single != "None":
            ho = [single]
        elif "held_out_" in notes:
            tag = notes.split("held_out_")[1].split(",")[0].strip()
            ho = [s for s in tag.split("_") if s]
        else:
            ho = []
    return sorted(ho)


def make_name(row: dict) -> str:
    """Generate a descriptive name encoding the meaningful config dimensions.

    Examples
    --------
        cnn_all_min_128                          plain CNN, no held-out, minimal aug
        cnn_ho-insight_min_128_drop0.3           CNN, insight held out, dropout 0.3
        reg_all_aug_224_lam2.0                   cam_reg, strong aug, 224, λ=2.0
        reg_all_aug_224_lam0.5_drop0.3_bbLR0.9   all the bells and whistles
    """
    parts = ["reg" if row["type"] == "cam_reg" else "cnn"]

    ho = row.get("held_out") or "—"
    if ho in ("", "—"):
        parts.append("all")
    else:
        parts.append("ho-" + "+".join(ho.split(",")))

    aug = (row.get("aug") or "?").lower()
    if aug.startswith("str"):
        parts.append("aug")
    elif aug.startswith("min"):
        parts.append("min")
    else:
        parts.append(aug[:5])

    img = row.get("img_size")
    if img and img != "?":
        parts.append(str(img))

    lam = row.get("lambda_max")
    if lam is not None:
        parts.append(f"lam{float(lam):g}")

    drop = row.get("dropout")
    if drop and float(drop) > 0:
        parts.append(f"drop{float(drop):g}")

    bb_lr = row.get("bb_lr")
    if bb_lr is not None and float(bb_lr) < 1.0:
        parts.append(f"bbLR{float(bb_lr):g}")

    return "_".join(parts)


def load_runs() -> list[dict]:
    """Parse every metrics JSON in THIS_DIR into a unified row dict."""
    rows = []
    for path in sorted(glob.glob(os.path.join(METRICS_DIR, "*_metrics_*.json"))):
        with open(path) as f:
            d = json.load(f)
        cfg   = d.get("config", {})
        m     = d.get("metrics", {})
        notes = d.get("run_notes", "")
        notes_parsed = _parse_notes(notes)

        is_cam_reg = "cam_reg" in os.path.basename(path)
        model_file = d.get("artifacts", {}).get("model", "")

        row = {
            "run":           ("cam_reg_" if is_cam_reg else "cnn_") + d.get("run_label", "?"),
            "model_file":    model_file,
            "type":          "cam_reg" if is_cam_reg else "cnn",
            "held_out":      ",".join(_normalise_held_out(cfg, notes)) or "—",
            "img_size":      cfg.get("img_size", "?"),
            # strong_augmentation: True → strong, False → minimal, missing → fall back
            # to the older `augmentations` string (e.g. "minimal", "RandomJPEG…")
            "aug":           (
                "strong"  if cfg.get("strong_augmentation") is True
                else "minimal" if cfg.get("strong_augmentation") is False
                else cfg.get("augmentations", "?")
            )[:7],
            "dropout":       cfg.get("dropout_head", cfg.get("dropout_head_p",
                             notes_parsed.get("dropout"))),
            "bb_lr":         cfg.get("backbone_lr_factor", notes_parsed.get("bb_lr")),
            "lambda_max":    cfg.get("lambda_max", notes_parsed.get("lambda_max")),
            "acc":           m.get("test_accuracy"),
            "auc":           m.get("auc_roc"),
            "f1":            m.get("macro_f1"),
            "real_rec":      m.get("real_recall"),
            "fake_rec":      m.get("fake_recall"),
            "metrics_path":  path,
        }
        if row["run"] in EXCLUDE_RUNS:
            continue
        row["name"] = MANUAL_NAMES.get(row["run"], make_name(row))
        rows.append(row)
    return rows


# ── 2. Optionally merge XAI CSVs ─────────────────────────────────────────────
def _load_csv(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _mean(values):
    nums = [float(v) for v in values if v not in (None, "", "nan")]
    return sum(nums) / len(nums) if nums else None


def merge_xai_scores(rows: list[dict], xai_dir: str) -> None:
    """Mutate `rows` in place, adding columns for any XAI CSV found in xai_dir.

    Looked-up files (by filename):
      localization*.csv   → column key in CSV: 'mean' or 'mean_score'
      face_mask*.csv      → 'face_reliance_ratio'
      frequency*.csv      → 'conf_drop_sigma_<X>'  (last one alphabetically)
    """
    candidates = {
        "loc_score": ("localization", ["mean", "mean_score", "loc_score"]),
        "face_rel":  ("face_mask",     ["face_reliance_ratio"]),
        "blur_drop": ("frequency",     None),   # special: find last conf_drop_sigma_*
    }

    by_ckpt = {r["model_file"]: r for r in rows if r["model_file"]}

    for col, (prefix, keys) in candidates.items():
        # Find a CSV matching the prefix
        matches = sorted(glob.glob(os.path.join(xai_dir, f"{prefix}*.csv")))
        if not matches:
            continue
        csv_rows = _load_csv(matches[0])
        if not csv_rows:
            continue

        # Figure out which column inside the CSV to read
        if keys is None:
            # blur_drop: pick the highest-σ drop column
            sigma_cols = [k for k in csv_rows[0]
                          if k.startswith("conf_drop_sigma_")]
            if not sigma_cols:
                continue
            value_key = sorted(sigma_cols,
                               key=lambda c: float(c.split("_")[-1]))[-1]
        else:
            value_key = next((k for k in keys if k in csv_rows[0]), None)
            if value_key is None:
                continue

        # Aggregate per checkpoint (mean across sources)
        bucket = defaultdict(list)
        for cr in csv_rows:
            bucket[cr["checkpoint"]].append(cr.get(value_key))

        for ckpt, vals in bucket.items():
            if ckpt in by_ckpt:
                by_ckpt[ckpt][col] = _mean(vals)

        print(f"  ✔ Joined {col} from {os.path.basename(matches[0])}  "
              f"(matched {sum(1 for r in rows if r.get(col) is not None)}/{len(rows)} rows)")


# ── 3. Render ────────────────────────────────────────────────────────────────
COLUMNS = [
    ("name",       38, "s",     None),   # descriptive auto-generated name
    ("run",         12, "s",     None),
    ("acc",         6, ".3f",   None),
    ("auc",         6, ".3f",   None),
    ("f1",          6, ".3f",   None),
    ("realR",       6, ".3f",   "real_rec"),
    ("fakeR",       6, ".3f",   "fake_rec"),
    ("loc",         5, ".2f",   "loc_score"),
    ("face_rel",    8, ".2f",   "face_rel"),
    ("blurΔ",       6, "+.2f",  "blur_drop"),
]


def _fmt(value, fmt: str, width: int) -> str:
    if value is None or value == "" or value == "—":
        if fmt == "s":
            return f"{'—':<{width}}"
        return f"{'—':>{width}}"
    try:
        if fmt == "s":
            return f"{str(value):<{width}}"
        if fmt == "d":
            return f"{int(value):>{width}d}"
        # Numeric float — Python's spec wants [align][sign][width][.prec][type].
        # If our fmt starts with '+', inject it between align and width.
        if fmt.startswith("+"):
            return f"{float(value):>+{width}{fmt[1:]}}"
        return f"{float(value):>{width}{fmt}}"
    except (ValueError, TypeError):
        return f"{'—':>{width}}"


def render(rows: list[dict]) -> str:
    headers = "  ".join(
        f"{label:<{w}}" if fmt == "s" else f"{label:>{w}}"
        for label, w, fmt, _ in COLUMNS
    )
    sep = "  ".join("-" * w for _, w, _, _ in COLUMNS)

    lines = [headers, sep]
    for r in rows:
        cells = []
        for label, w, fmt, key in COLUMNS:
            cells.append(_fmt(r.get(key or label), fmt, w))
        lines.append("  ".join(cells))
    return "\n".join(lines)


def render_markdown(rows: list[dict]) -> str:
    headers = [label for label, *_ in COLUMNS]
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        cells = []
        for label, w, fmt, key in COLUMNS:
            v = r.get(key or label)
            if v is None or v == "":
                cells.append("—")
            elif fmt == "s" or fmt == "d":
                cells.append(str(v))
            else:
                try:
                    cells.append(f"{float(v):{fmt}}")
                except (ValueError, TypeError):
                    cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ── 4. Filter / sort ─────────────────────────────────────────────────────────
def apply_filter(rows: list[dict], expr: str) -> list[dict]:
    """Filter rows by simple `key=value` (or `key>=value` for numeric)."""
    if not expr:
        return rows
    m = re.match(r"(\w+)\s*(==|=|!=|>=|<=|>|<)\s*(.+)", expr)
    if not m:
        return rows
    key, op, value = m.group(1), m.group(2), m.group(3).strip()

    def matches(r):
        v = r.get(key)
        if v is None:
            return False
        if op in ("=", "=="):
            return str(v).lower() == value.lower()
        if op == "!=":
            return str(v).lower() != value.lower()
        try:
            return eval(f"{float(v)} {op} {float(value)}")
        except (ValueError, TypeError):
            return False

    return [r for r in rows if matches(r)]


def apply_sort(rows: list[dict], key: str, direction: str) -> list[dict]:
    if not key:
        return rows
    reverse = direction.lower().startswith("d")

    # Resolve column label (e.g. "blurΔ", "realR") to the underlying row key
    # (e.g. "blur_drop", "real_rec"). COLUMNS holds (label, width, fmt, key).
    label_to_key = {label: (rkey or label) for label, _, _, rkey in COLUMNS}
    resolved = label_to_key.get(key, key)

    def sort_value(r):
        v = r.get(resolved)
        if v is None or v == "":
            return float("-inf") if reverse else float("inf")
        try:
            return float(v)
        except (ValueError, TypeError):
            return str(v)

    return sorted(rows, key=sort_value, reverse=reverse)


# ── 5. CLI ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--xai-dir", default=None,
                    help="Directory containing localization*.csv / face_mask*.csv / "
                         "frequency*.csv. Files joined on checkpoint name.")
    ap.add_argument("--sort", nargs=2, metavar=("KEY", "DIR"), default=None,
                    help='Sort rows: e.g.  --sort auc desc')
    ap.add_argument("--filter", default=None,
                    help='Filter: e.g.  --filter held_out=insight   or  --filter auc>=0.99')
    ap.add_argument("--csv", default=None,
                    help="Save a flat CSV here.")
    ap.add_argument("--markdown", default=None,
                    help="Save a Markdown table here.")
    args = ap.parse_args()

    print(f"\nLoading metrics JSONs from {METRICS_DIR}")
    rows = load_runs()
    print(f"  Loaded {len(rows)} runs.")

    if args.xai_dir:
        print(f"\nJoining XAI CSVs from {args.xai_dir}")
        merge_xai_scores(rows, args.xai_dir)

    if args.filter:
        rows = apply_filter(rows, args.filter)
        print(f"\n  After filter '{args.filter}': {len(rows)} rows")

    if args.sort:
        rows = apply_sort(rows, args.sort[0], args.sort[1])

    print()
    print(render(rows))
    print()
    print(f"  {'—':<3}  no value available for this column")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[c[3] or c[0] for c in COLUMNS])
            w.writeheader()
            for r in rows:
                w.writerow({c[3] or c[0]: r.get(c[3] or c[0]) for c in COLUMNS})
        print(f"\nSaved CSV → {args.csv}")

    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(render_markdown(rows) + "\n")
        print(f"Saved Markdown → {args.markdown}")


if __name__ == "__main__":
    main()
