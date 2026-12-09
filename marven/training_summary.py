"""Export an epoch, checkpoint, runtime and score summary from completed runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def publish(runs, out):
    selection = json.loads((runs / "selection.json").read_text())
    block = selection["block"]
    rows = []
    for model, label in (("churro", f"CHURRO block {block}"), ("resnet18", "ResNet18"),
                         ("resnet50", "ResNet50"), ("swin_tiny", "Swin-Tiny")):
        fit = runs / (f"seed-42/churro/blk{block}_metrics.json" if model == "churro"
                      else f"seed-42/{model}/metrics.json")
        metrics = json.loads(fit.read_text())
        history = metrics["history"]
        epochs = len(history["train_loss"]) if isinstance(history, dict) else len(history)
        best = metrics["best_epoch"]
        val = history["val_macro_f1"][best - 1] if isinstance(history, dict) else history[best - 1]["val_macro_f1"]
        elapsed = (selection["elapsed_seconds"] if model == "churro" else
                   json.loads((runs / f"timing/{model}.json").read_text())["elapsed_seconds"])
        rows.append(dict(model=label, seed=42, epoch_limit=200, epochs_run=epochs, best_epoch=best,
                         early_stopping_patience=10, best_validation_macro_f1=val,
                         test_macro_f1=metrics["test"]["macro_f1"], elapsed_seconds=elapsed))
    out.mkdir(parents=True, exist_ok=True)
    extraction = json.loads((runs / "timing/extract.json").read_text())["elapsed_seconds"]
    sweep = json.loads((runs / "timing/probe.json").read_text())["elapsed_seconds"]
    (out / "training-summary.json").write_text(json.dumps({
        "runs": rows, "churro_feature_extraction_seconds": extraction,
        "churro_32_heads_sweep_seconds": sweep,
    }, indent=2) + "\n", encoding="utf-8")
    with (out / "training-summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    display = []
    for row in rows:
        seconds = round(row["elapsed_seconds"])
        runtime = f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s (head)"
        display.append([row["model"], row["epoch_limit"], row["epochs_run"], row["best_epoch"],
                        runtime, f"{row['best_validation_macro_f1']:.2%}", f"{row['test_macro_f1']:.2%}"])
    labels = ["Model", "Epoch limit", "Epochs run", "Best epoch", "Run time", "Val macro-F1", "Test macro-F1"]
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.axis("off")
    table = ax.table(cellText=display, colLabels=labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    table.auto_set_column_width(range(len(labels)))
    fig.suptitle("MarVen · Original whole lines · Seed 42", weight="bold", fontsize=15)
    fig.text(.04, .08, f"CHURRO shared feature extraction {extraction:.1f} s. All 32 heads {sweep:.1f} s. "
             "Run times include evaluation and saving.", fontsize=10)
    fig.savefig(out / "training-summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    text = [
        "# MarVen training summary", "",
        "All runs used seed 42, original whole lines and a 200-epoch ceiling. "
        "Training stopped after ten epochs without an improvement of more than 0.0001 "
        "in validation macro-F1. The checkpoint with the best qualifying validation score was evaluated.", "",
        "| " + " | ".join(labels) + " |", "| " + " | ".join(["---"] * len(labels)) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in display), "",
        f"CHURRO feature extraction took {extraction:.3f} seconds. "
        f"Training and evaluating all 32 heads took {sweep:.3f} seconds. "
        "The CHURRO table entry is the selected head's runtime.", "",
        "Swin-Tiny achieved the highest test macro-F1 on the shared 561-line held-out-page test. "
        "These results describe one seed and this fixed split.", "",
        "[Summary PNG](training-summary.png) · [Exact values](training-summary.json) · "
        "[CSV](training-summary.csv) · [Detailed methods](../METHODS.md)", "",
    ]
    (out / "training-summary.md").write_text("\n".join(text), encoding="utf-8")
    root = out.parent.parent
    root_text = "\n".join(text)
    root_text = root_text.replace("(training-summary", "(marven/report/training-summary")
    root_text = root_text.replace("(../METHODS.md)", "(marven/METHODS.md)")
    (root / "MARVEN_TRAINING_SUMMARY.md").write_text(root_text, encoding="utf-8")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    publish(args.run_dir, args.out)
