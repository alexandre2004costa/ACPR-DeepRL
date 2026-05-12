"""
Find runs that share the same descriptive name (same meaningful config) and
identify which to keep (highest AUC) and which to delete.

Default mode: DRY-RUN — only prints the plan. Nothing is deleted unless
you pass --execute, and even then it lists every file before unlinking it.

Usage:
  python cleanup_duplicates.py                       # dry-run, show all dups
  python cleanup_duplicates.py --sort-by f1          # rank by F1 instead of AUC
  python cleanup_duplicates.py --exclude cam_reg_6th # never delete this run
  python cleanup_duplicates.py --execute             # actually delete the losers
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
THIS_DIR    = os.path.dirname(SCRIPTS_DIR)        # results/cnn/
MODELS_DIR  = os.path.join(THIS_DIR, "models")
PLOTS_DIR   = os.path.join(THIS_DIR, "plots")
sys.path.insert(0, SCRIPTS_DIR)

from compare_models import load_runs        # reuses the same name logic


# ── file discovery for one run ───────────────────────────────────────────────
def files_for_run(row: dict) -> list[str]:
    """Return existing files belonging to a single run."""
    label = row["run"].split("_")[-1]                    # e.g., '13th', '4th'
    prefix = "cam_reg" if row["type"] == "cam_reg" else "cnn"
    candidates = [
        row.get("metrics_path", ""),
        os.path.join(MODELS_DIR, row.get("model_file", "") or ""),
        os.path.join(PLOTS_DIR, f"{prefix}_training_curves_{label}.png"),
        os.path.join(PLOTS_DIR, f"{prefix}_confusion_matrix_{label}.png"),
        os.path.join(PLOTS_DIR, f"{prefix}_explanations_{label}.png"),
    ]
    return [p for p in candidates if p and os.path.exists(p)]


# ── duplicate detection ──────────────────────────────────────────────────────
def find_duplicate_groups(rows: list[dict], sort_by: str) -> list[dict]:
    """Group rows by descriptive name; return groups with >1 member.

    Within each group, sort runs by `sort_by` descending and mark the first
    as 'keep' and the rest as 'delete' candidates.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["name"]].append(r)

    duplicates = []
    for name, members in groups.items():
        if len(members) < 2:
            continue
        ranked = sorted(
            members,
            key=lambda r: (r.get(sort_by) or 0.0),
            reverse=True,
        )
        duplicates.append({
            "name":   name,
            "keep":   ranked[0],
            "delete": ranked[1:],
        })

    # Sort groups by name for stable output.
    return sorted(duplicates, key=lambda g: g["name"])


# ── pretty-printing ──────────────────────────────────────────────────────────
def fmt_row(r: dict, sort_by: str) -> str:
    metric = r.get(sort_by)
    metric_s = f"{float(metric):.4f}" if metric is not None else "—"
    return (f"  {r['run']:<14}  {sort_by}={metric_s}  "
            f"acc={r.get('acc') or 0:.3f}  "
            f"realR={(r.get('real_rec') or 0):.3f}  "
            f"fakeR={(r.get('fake_rec') or 0):.3f}")


def show_plan(duplicate_groups: list[dict], sort_by: str,
              exclude: set[str]) -> tuple[list[str], int, int]:
    """Print the cleanup plan and return (files_to_delete, n_keep, n_delete)."""
    if not duplicate_groups:
        print("\n  No duplicate-config groups found. Nothing to do.")
        return [], 0, 0

    files_to_delete: list[str] = []
    n_keep = n_delete = 0

    for g in duplicate_groups:
        print(f"\n┌─ {g['name']}")
        print(f"│  KEEP:")
        print(f"│{fmt_row(g['keep'], sort_by)}")
        n_keep += 1

        if g["delete"]:
            print(f"│  DELETE:")
        for r in g["delete"]:
            tag = ""
            if r["run"] in exclude:
                tag = "   [excluded — kept]"
            print(f"│{fmt_row(r, sort_by)}{tag}")
            if r["run"] in exclude:
                continue
            n_delete += 1
            for fp in files_for_run(r):
                rel = os.path.relpath(fp, THIS_DIR)
                print(f"│      ↳ {rel}")
                files_to_delete.append(fp)
        print(f"└─")

    return files_to_delete, n_keep, n_delete


# ── CLI ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--sort-by", default="auc",
                    choices=["auc", "acc", "f1", "real_rec", "fake_rec"],
                    help='Metric used to rank duplicates (highest wins). Default: auc.')
    ap.add_argument("--exclude", nargs="*", default=[],
                    help='Run labels to NEVER delete '
                         '(e.g., --exclude cam_reg_6th cnn_22nd)')
    ap.add_argument("--execute", action="store_true",
                    help='Actually delete the files. Without this flag, only print '
                         'the plan (dry-run).')
    args = ap.parse_args()

    exclude = set(args.exclude)
    rows    = load_runs()
    print(f"Loaded {len(rows)} runs from {THIS_DIR}")

    dup_groups = find_duplicate_groups(rows, args.sort_by)
    print(f"Found {len(dup_groups)} duplicate-config group(s)  (ranked by {args.sort_by})")

    files, n_keep, n_delete = show_plan(dup_groups, args.sort_by, exclude)

    print(f"\nSummary:")
    print(f"  Groups with duplicates : {len(dup_groups)}")
    print(f"  Runs that would survive: {n_keep}")
    print(f"  Runs that would be removed: {n_delete}")
    print(f"  Files that would be removed: {len(files)}")

    if not args.execute:
        print("\n  (dry-run; re-run with --execute to actually delete these files)")
        return

    print("\n  EXECUTING…")
    removed = 0
    for fp in files:
        try:
            os.remove(fp)
            removed += 1
        except OSError as exc:
            print(f"    ✗ {os.path.relpath(fp, THIS_DIR)}: {exc}")
    print(f"\n  Deleted {removed}/{len(files)} files.")


if __name__ == "__main__":
    main()
