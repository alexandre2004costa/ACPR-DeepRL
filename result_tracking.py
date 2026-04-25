from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def ordinal_label(value: int) -> str:
    if 10 <= value % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
    return f"{value}{suffix}"


def prepare_results_run(results_dir: str | Path, prefix: str, notes: str = "") -> dict:
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    run_index = len(list(results_path.glob(f"{prefix}_training_curves_*.png"))) + 1
    run_label = ordinal_label(run_index)

    return {
        "results_dir": results_path,
        "prefix": prefix,
        "run_index": run_index,
        "run_label": run_label,
        "run_notes": notes.strip(),
        "model_path": results_path / f"best_{prefix}_{run_label}.pth",
        "curves_path": results_path / f"{prefix}_training_curves_{run_label}.png",
        "cm_path": results_path / f"{prefix}_confusion_matrix_{run_label}.png",
        "explanations_path": results_path / f"{prefix}_explanations_{run_label}.png",
        "metrics_path": results_path / f"{prefix}_metrics_{run_label}.json",
        "history_path": results_path / f"{prefix}_results_history.md",
    }


def save_run_summary(
    run_info: dict,
    config: dict,
    metrics: dict,
    extra_artifacts: dict | None = None,
) -> dict:
    summary = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_index": run_info["run_index"],
        "run_label": run_info["run_label"],
        "run_notes": run_info["run_notes"],
        "artifacts": {
            "model": Path(run_info["model_path"]).name,
            "training_curves": Path(run_info["curves_path"]).name,
            "confusion_matrix": Path(run_info["cm_path"]).name,
            "metrics": Path(run_info["metrics_path"]).name,
        },
        "config": config,
        "metrics": metrics,
    }
    if extra_artifacts:
        summary["artifacts"].update(extra_artifacts)

    metrics_path = Path(run_info["metrics_path"])
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    history_path = Path(run_info["history_path"])
    if not history_path.exists():
        title = run_info["prefix"].upper()
        history_path.write_text(
            f"# {title}\n\nRun-by-run artifact history for {title} experiments.\n\n",
            encoding="utf-8",
        )

    entry_lines = [
        f"## Run {summary['run_index']} ({summary['run_label']})\n\n",
    ]
    if summary["run_notes"]:
        entry_lines.append(f"{summary['run_notes']}\n\n")

    entry_lines.extend(
        [
            f"- Recorded at: {summary['recorded_at_utc']}\n",
            f"- Samples per class: {summary['config'].get('samples_per_class')}\n",
            f"- Image size: {summary['config'].get('img_size')}\n",
            f"- Batch size: {summary['config'].get('batch_size')}\n",
            f"- Epochs: {summary['config'].get('epochs')}\n",
            f"- Learning rate: {summary['config'].get('learning_rate')}\n",
            f"- Test accuracy: {summary['metrics'].get('test_accuracy'):.4f}\n",
            f"- AUC-ROC: {summary['metrics'].get('auc_roc'):.4f}\n",
            f"- Macro F1: {summary['metrics'].get('macro_f1'):.4f}\n",
            f"- Weighted F1: {summary['metrics'].get('weighted_f1'):.4f}\n",
            f"- Metrics file: [{summary['artifacts']['metrics']}]({summary['artifacts']['metrics']})\n\n",
            f"![Training curves]({summary['artifacts']['training_curves']})\n\n",
            f"![Confusion matrix]({summary['artifacts']['confusion_matrix']})\n\n",
        ]
    )

    for artifact_name, artifact_file in summary["artifacts"].items():
        if artifact_name in {"model", "training_curves", "confusion_matrix", "metrics"}:
            continue
        entry_lines.append(f"- {artifact_name.replace('_', ' ').title()}: [{artifact_file}]({artifact_file})\n")
        lower_name = artifact_file.lower()
        if lower_name.endswith((".png", ".jpg", ".jpeg", ".webp")):
            entry_lines.append(f"\n![{artifact_name.replace('_', ' ')}]({artifact_file})\n\n")

    if extra_artifacts:
        entry_lines.append("\n")

    with history_path.open("a", encoding="utf-8") as handle:
        handle.write("".join(entry_lines))

    return summary
