"""Publish MarVen paper figures from the shared line cache and saved predictions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from shutil import copy2
from string import ascii_uppercase

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
COMPARISON = ROOT / "nuremberg-9/experiments/05_model_comparison"
sys.path[:0] = [str(COMPARISON), str(ROOT)]
from compare import METRICS, align_predictions, differences, scores  # noqa: E402
from data import load_rows  # noqa: E402
from four_model_errors import draw, exact_counts  # noqa: E402
from line_diagnostics import confidence_and_pages  # noqa: E402
from report_figures import score_table  # noqa: E402
from select_lines import FIELDS as SELECTION_FIELDS, select_lines  # noqa: E402
from src.common.report_plots import per_class_metrics, table_png  # noqa: E402

MODELS = {
    "churro": "CHURRO-3B",
    "resnet18": "ResNet18",
    "resnet50": "ResNet50",
    "swin_tiny": "Swin-Tiny",
}
COLORS = ("#405a9b", "#087c70", "#78919d", "#aa7655")
SPLITS = ("train", "val", "test")
SCRIBES = (1, 2)
WRITERS = ("Writer A", "Writer B")
METRIC_TITLES = ("Macro-F1", "Balanced accuracy", "Accuracy")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, fields, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def write_readme(path: Path, title: str, paragraphs, links) -> None:
    text = [f"# {title}", *paragraphs, "\n".join(f"- [{name}]({file})" for name, file in links)]
    path.write_text("\n\n".join(text).rstrip() + "\n", encoding="utf-8")


def save(fig, path: Path) -> None:
    fig.savefig(path, facecolor="white", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_partitions(cache: Path) -> dict:
    metadata = read_json(cache / "metadata.json")
    if metadata["scribes"] != list(SCRIBES) or metadata["writer_names"] != list(WRITERS):
        raise ValueError("MarVen requires the Writer A, Writer B class order")
    partitions = {split: load_rows(cache, split) for split in SPLITS}
    seen_pages = set()
    for split, rows in partitions.items():
        ids = {(row.page_id, row.line_id) for row in rows}
        pages = {row.page_id for row in rows}
        if not rows or len(ids) != len(rows) or {row.label for row in rows} != {0, 1}:
            raise ValueError(f"{split} must have unique line IDs and examples of both writers")
        if seen_pages & pages:
            raise ValueError(f"{split} shares pages with an earlier split")
        seen_pages.update(pages)
        if metadata["line_counts"][split] != len(rows):
            raise ValueError(f"{split} line count differs from cache metadata")
    return partitions


def depth_selection(run: Path) -> dict:
    selection = read_json(run / "selection.json")
    blocks = sorted(selection["blocks"], key=lambda row: row["block"])
    if [row["block"] for row in blocks] != list(range(1, 33)):
        raise ValueError("The block selection must contain all 32 CHURRO blocks")
    if not all(
        0 <= row[key] <= 1
        for row in blocks for key in ("validation_macro_f1", "test_macro_f1")
    ):
        raise ValueError("Every block must have finite validation and test Macro-F1 between 0 and 1")
    winner = max(blocks, key=lambda row: (row["validation_macro_f1"], -row["block"]))
    if selection["block"] != winner["block"] or not np.isclose(
        selection["validation_macro_f1"], winner["validation_macro_f1"], rtol=0, atol=1e-8
    ):
        raise ValueError("Selected block disagrees with the validation Macro-F1 ranking")
    for row in blocks:
        fit = read_json(run / "probe" / f"blk{row['block']}_metrics.json")
        for split, field in (("val", "validation_macro_f1"), ("test", "test_macro_f1")):
            if not np.isclose(row[field], fit[split]["macro_f1"], rtol=0, atol=1e-8):
                raise ValueError(f"Block {row['block']} {split} score differs from its fitted checkpoint")
    return {**selection, "blocks": blocks}


def fit_paths(run: Path, name: str, block: int) -> tuple[Path, Path, Path]:
    if name == "churro":
        folder = run / "probe"
        return tuple(folder / f"blk{block}_{suffix}" for suffix in (
            "metrics.json", "predictions.npz", "head.npz"
        ))
    folder = run / "seed-42" / name
    return folder / "metrics.json", folder / "predictions.npz", folder / "best.pt"


def data_report(partitions: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = np.array([
        [sum(row.label == label for row in partitions[split]) for split in SPLITS] for label in range(2)
    ])
    pages = np.array([
        [len({row.page_id for row in partitions[split] if row.label == label}) for split in SPLITS]
        for label in range(2)
    ])
    split_names = ("Train", "Validation", "Test")
    names = ("Train lines", "Val lines", "Test lines", "Train pages", "Val pages", "Test pages")
    rows = [(writer, *counts, *page_counts) for writer, counts, page_counts in zip(WRITERS, lines, pages, strict=True)]
    write_csv(out / "split-table.csv", ("Writer", *names), rows)
    table_png(("Writer", *names), rows, out / "split-table.png", "MarVen page-disjoint split")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.65), layout="constrained")
    x = np.arange(len(WRITERS))
    for ax, counts, title in zip(axes, (lines, pages), ("Lines", "Pages"), strict=True):
        for index, name in enumerate(split_names):
            bar = ax.bar(x + (index - 1) * .24, counts[:, index], .23, color=COLORS[index], label=name)
            ax.bar_label(bar, padding=3)
        ax.set(title=f"{title} per writer and split", xticks=x, xticklabels=WRITERS)
        if title == "Lines":
            ax.set(yscale="log", ylim=(max(1, lines.min() / 2), lines.max() * 2.5))
        else:
            ax.set_ylim(0, pages.max() * 1.24)
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, out / "lines_per_scribe_split.png")

    counts = lines[:, 0]
    draw_share = np.sqrt(counts) / np.sqrt(counts).sum()
    expected = counts.sum() * draw_share
    weights = (1 - 0.999) / (1 - 0.999 ** np.maximum(expected, 1))
    weights *= expected.sum() / (weights @ expected)
    write_csv(out / "counts_draws_weights.csv", ("writer", "train_count", "expected_draws", "loss_weight"),
              zip(WRITERS, counts, expected, weights, strict=True))
    fig, axes = plt.subplots(1, 3, figsize=(9.1, 3.1), layout="constrained")
    for ax, values, title, fmt in zip(
        axes, (counts, expected, weights), ("Original training lines", "Expected draws / epoch", "Loss weight"),
        ("{:,.0f}", "{:,.1f}", "{:.3f}"), strict=True,
    ):
        bars = ax.bar(WRITERS, values, color=COLORS[:2])
        ax.set(title=title, ylim=(0, max(values) * 1.16))
        ax.bar_label(bars, labels=[fmt.format(value) for value in values], padding=3)
    save(fig, out / "counts_draws_weights.png")

    majority = int(counts.argmax())
    shortcut = {}
    for split in ("val", "test"):
        y = np.array([row.label for row in partitions[split]])
        probability = np.broadcast_to(np.eye(len(SCRIBES))[majority], (len(y), len(SCRIBES)))
        shortcut[split] = scores(y, probability, list(SCRIBES))
    write_json(out / "shortcut_baseline.json", {"writer": WRITERS[majority], **shortcut})
    table_png(("Split", *METRIC_TITLES),
              [(split, *(f"{value[metric]:.2%}" for metric in METRICS)) for split, value in shortcut.items()],
              out / "shortcut_baseline.png", f"Single-manuscript shortcut · always {WRITERS[majority]}")
    n_pages = len({row.page_id for rows in partitions.values() for row in rows})
    write_readme(out / "README.md", "MarVen data and splits",
                 [f"The comparison uses {int(lines.sum()):,} lines from {n_pages} unique pages. "
                  "The page counts by writer can both include the same mixed-writer page. "
                  "Every test page is absent from training and validation."],
                 [("Lines and pages by writer", "lines_per_scribe_split.png"),
                  ("Exact split counts", "split-table.png"),
                  ("Training counts, expected draws and loss weights", "counts_draws_weights.png"),
                  ("Single-manuscript shortcut baseline", "shortcut_baseline.png")])


def depth_report(selection: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    blocks = selection["blocks"]
    values = np.array([[row["validation_macro_f1"], row["test_macro_f1"]] for row in blocks])
    winner = selection["block"]
    fig, ax = plt.subplots(figsize=(12, 4.1), layout="constrained")
    x = np.arange(1, 33)
    for index, name in enumerate(("Validation", "Test")):
        ax.plot(x, values[:, index], marker="o", markersize=4, color=COLORS[index], label=name)
    ax.axvline(winner, color="#8897a5", linestyle=":", lw=1.1)
    ax.scatter(winner, values[winner - 1, 0], color=COLORS[0], edgecolor="#172635", s=72, zorder=5)
    ax.set(title=f"MarVen · Frozen CHURRO-3B block comparison · Selected block {winner}",
           xlabel="Vision block", ylabel="Macro-F1", xticks=x)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    save(fig, out / "block-comparison.png")
    write_csv(out / "block-scores.csv", ("block", "validation_macro_f1", "test_macro_f1", "elapsed_seconds", "selected"),
              [(row["block"], row["validation_macro_f1"], row["test_macro_f1"],
                row.get("elapsed_seconds"), row["block"] == winner) for row in blocks])
    write_json(out / "selection.json", selection)
    write_readme(out / "README.md", "CHURRO block selection",
                 [f"Block {winner} had the highest validation Macro-F1 ({selection['validation_macro_f1']:.2%}). "
                  "Each block was compared on the same page split. The lowest block number resolves ties."],
                 [("Validation and test Macro-F1 by block", "block-comparison.png"),
                  ("Exact scores and per-block run times", "block-scores.csv")])


def confusion_axes(ax, matrix, title: str):
    percentages = matrix / matrix.sum(axis=1, keepdims=True)
    heatmap = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    for (row, column), value in np.ndenumerate(percentages):
        ax.text(column, row, f"{matrix[row, column]:,}\n{value:.1%}", ha="center", va="center",
                color="white" if value >= .60 else "#172635")
    ticks = range(len(WRITERS))
    ax.set(title=title, xticks=ticks, yticks=ticks, xticklabels=WRITERS, yticklabels=WRITERS)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    return heatmap


def model_report(name, color, fit, result, y, probability, pages, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    title = MODELS[name]
    history = fit["history"]
    if isinstance(history, dict):
        history = [dict(epoch=index, train_loss=loss, val_macro_f1=score, lr=lr)
                   for index, (loss, score, lr) in enumerate(zip(
                       history["train_loss"], history["val_macro_f1"], history["lr"], strict=True
                   ), 1)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    fig.suptitle(f"{title} · MarVen whole-line training", weight="bold")
    for ax, key, label in zip(axes, ("train_loss", "val_macro_f1", "lr"),
                              ("Training loss", "Validation Macro-F1", "Learning rate"), strict=True):
        ax.plot([row["epoch"] for row in history], [row[key] for row in history], color=color)
        ax.axvline(fit["best_epoch"], color="#647989", linestyle=":")
        ax.set(title=label, xlabel=f"Epoch · selected {fit['best_epoch']}")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, out / "training-curves.png")

    matrix = np.asarray(result["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.0, 4.25), layout="constrained")
    heat = confusion_axes(ax, matrix, f"{title} · Test confusion")
    ax.set(xlabel="Predicted writer", ylabel="True writer")
    fig.colorbar(heat, ax=ax, format=PercentFormatter(1), shrink=.77, label="Share of true writer's lines")
    save(fig, out / "test-confusion-matrix.png")

    by_writer = per_class_metrics(matrix)
    write_csv(out / "line-scores-by-writer.csv", ("writer", "lines", "precision", "recall", "f1"),
              [(writer, item["support"], item["precision"], item["recall"], item["f1"])
               for writer, item in zip(WRITERS, by_writer, strict=True)])
    ticks = [f"{writer}\n(n={item['support']:,})" for writer, item in zip(WRITERS, by_writer, strict=True)]
    fig, ax = plt.subplots(figsize=(5.7, 3.3), layout="constrained")
    bars = ax.bar(ticks, [item["recall"] for item in by_writer], color=color)
    ax.bar_label(bars, labels=[f"{item['recall']:.1%}" for item in by_writer], padding=4)
    ax.set(title=f"{title} · Test recall by writer", ylim=(0, 1.12))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, out / "test-recall.png")

    fig, ax = plt.subplots(figsize=(6, 3.35), layout="constrained")
    x = np.arange(len(WRITERS))
    for offset, key, color in zip((-.23, 0, .23), ("precision", "recall", "f1"), COLORS[:3], strict=True):
        ax.bar(x + offset, [item[key] for item in by_writer], .22, label=key.capitalize(), color=color)
    ax.set(title=f"{title} · Precision, recall and F1", xticks=x, xticklabels=ticks, ylim=(0, 1.08))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center", ncol=3, frameon=False)
    save(fig, out / "line-scores-by-writer.png")

    fig, ax = plt.subplots(figsize=(6, 2.65), layout="constrained")
    confusions = matrix[0, 1], matrix[1, 0]
    bars = ax.barh([f"{WRITERS[0]} → {WRITERS[1]}", f"{WRITERS[1]} → {WRITERS[0]}"], confusions, color="#567486")
    ax.bar_label(bars, padding=4)
    ax.set(title=f"{title} · Writer confusions", xlabel="Incorrect test lines", xlim=(0, max(1, max(confusions) * 1.2)))
    save(fig, out / "common-line-errors.png")
    high_wrong = confidence_and_pages(out, title, probability, y, pages)
    write_readme(
        out / "README.md", title,
        [f"Epoch {fit['best_epoch']} was selected by validation Macro-F1. "
         f"On {len(y):,} test lines, {high_wrong} predictions were wrong with at least 95% model confidence."],
        [("Training curves", "training-curves.png"), ("Confusion matrix", "test-confusion-matrix.png"),
         ("Recall", "test-recall.png"), ("Per-writer scores", "line-scores-by-writer.png"),
         ("Error directions", "common-line-errors.png"), ("Confidence and pages", "line-confidence-and-pages.png"),
         ("Grad-CAM and attention", f"../../05-explanations/{name}/line_explanations.png")],
    )
    return by_writer


def comparison_report(out: Path, y, rows, probabilities, models, writers) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "scores.csv", ("model", "test_lines", *METRICS),
              [(name, len(y), *(result[metric] for metric in METRICS)) for name, result in models.items()])
    scope = {"test_subset": "unseen_pages", "n_test_lines": len(y), "writer_names": WRITERS,
             "models": models, "differences_from_churro_pp": differences(models)}
    write_json(out / "scores.json", scope)
    score_table(scope, f"MarVen · Unseen test pages · {len(y):,} lines", out / "test_scores.png")

    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    name_values = [MODELS[name] for name in models]
    bars = ax.barh(name_values, [model["macro_f1"] for model in models.values()], color=COLORS)
    ax.bar_label(bars, labels=[f"{item['macro_f1']:.2%}" for item in models.values()], padding=4)
    ax.invert_yaxis()
    ax.set(title="MarVen · Whole-line test Macro-F1", xlim=(0, 1.11), xlabel="Macro-F1")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, out / "final-result.png")

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.2), layout="constrained", sharex=True, sharey=True)
    for ax, (name, result) in zip(axes.flat, models.items(), strict=True):
        heat = confusion_axes(ax, np.asarray(result["confusion_matrix"]), MODELS[name])
    fig.supxlabel("Predicted writer")
    fig.supylabel("True writer")
    fig.colorbar(heat, ax=axes, format=PercentFormatter(1), shrink=.78, label="Share of true writer's lines")
    save(fig, out / "confusion-matrices.png")

    fig, ax = plt.subplots(figsize=(6.3, 3.3), layout="constrained")
    f1 = np.array([[item["f1"] for item in by_writer] for by_writer in writers.values()])
    heat = ax.imshow(f1, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(f1):
        ax.text(j, i, f"{value:.2%}", ha="center", va="center", color="white" if value >= .60 else "#172635")
    ax.set(title="MarVen · Test F1 by writer", xticks=range(2), xticklabels=WRITERS,
           yticks=range(len(MODELS)), yticklabels=name_values)
    fig.colorbar(heat, ax=ax, format=PercentFormatter(1), label="F1")
    save(fig, out / "line-models-by-writer.png")

    fig, ax = plt.subplots(figsize=(7.3, 3.45), layout="constrained")
    x = np.arange(len(WRITERS))
    for index, (name, by_writer) in enumerate(writers.items()):
        ax.bar(x + (index - 1.5) * .19, [item["recall"] for item in by_writer], .18,
               label=MODELS[name], color=COLORS[index])
    ax.set(title="MarVen · Test recall by writer", xticks=x, xticklabels=WRITERS, ylim=(0, 1.08))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center", ncol=4, frameon=False)
    save(fig, out / "recall-per-writer.png")

    counts = exact_counts(y, list(probabilities.values()))
    save(draw(counts, name_values), out / "line-model-error-overlap.png")
    wrong_names = [" + ".join(label for i, label in enumerate(name_values) if bits & 1 << i)
                   for bits in range(16)]
    fig, axes = plt.subplots(3, 1, figsize=(7.85, 7.8), layout="constrained",
                             gridspec_kw={"height_ratios": [6, 4, 1.65]})
    for ax, size in zip(axes, (2, 3, 4), strict=True):
        groups = sorted((bits for bits in range(16) if bits.bit_count() == size), key=lambda bits: counts[bits])
        values = counts[groups]
        bars = ax.barh([wrong_names[bits] for bits in groups], values, color="#367a82")
        ax.bar_label(bars, padding=4)
        ax.set(title=f"Exactly {size} models wrong", xlim=(0, max(1, max(values) * 1.22)))
        ax.tick_params(axis="y", labelsize=8, length=0)
    fig.suptitle("MarVen · Shared test errors")
    save(fig, out / "shared-error-intersections.png")
    write_csv(out / "line-model-error-overlap.csv", ("wrong_models", "models_wrong", "lines"),
              [(wrong_names[bits], bits.bit_count(), count) for bits, count in enumerate(counts)])
    predicted = np.column_stack([prob.argmax(axis=1) for prob in probabilities.values()])
    write_csv(out / "line-error-cases.csv", ("page_id", "line_id", "true_writer", *models, "wrong_models"),
              ((page, line, WRITERS[target], *(WRITERS[index] for index in prediction),
                " + ".join(name for name, value in zip(name_values, prediction, strict=True) if value != target))
               for (page, line), target, prediction in zip(rows, y, predicted, strict=True)
               if np.any(prediction != target)))
    write_readme(
        out / "README.md", "Four-model comparison",
        [f"All four classifiers predicted the same {len(y):,} whole lines from unseen pages. "
         f"All four classified {int(counts[0]):,} lines correctly and all four missed {int(counts[15]):,} lines."],
        [("Test score table", "test_scores.png"), ("Macro-F1 comparison", "final-result.png"),
         ("Confusion matrices", "confusion-matrices.png"), ("F1 by writer", "line-models-by-writer.png"),
         ("Recall by writer", "recall-per-writer.png"), ("Error overlap", "line-model-error-overlap.png"),
         ("Error intersections", "shared-error-intersections.png"), ("Misclassified lines", "line-error-cases.csv"),
         ("Shared Grad-CAM and attention panel", "../05-explanations/line_explanations.png")],
    )


def pair_report(y, baseline_probabilities, models, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    names = ("resnet18", "churro")

    fig, ax = plt.subplots(figsize=(6.35, 3.5), layout="constrained")
    x = np.arange(2)
    for index, (name, color) in enumerate(zip(names, (COLORS[1], COLORS[0]), strict=True)):
        by_writer = per_class_metrics(models[name]["confusion_matrix"])
        bars = ax.bar(x + (index - .5) * .31, [item["f1"] for item in by_writer], .30,
                      color=color, label=MODELS[name])
        ax.bar_label(bars, labels=[f"{item['f1']:.1%}" for item in by_writer], padding=3)
    ax.set(title="MarVen · F1 by writer on unseen pages · Seed 42", xticks=x, xticklabels=WRITERS, ylim=(0, 1.10))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, loc="lower center", ncol=2)
    save(fig, out / "unseen-page-writer-f1.png")

    resnet_right = baseline_probabilities["resnet18"].argmax(axis=1) == y
    churro_right = baseline_probabilities["churro"].argmax(axis=1) == y
    agreement = {
        "Both correct": int((resnet_right & churro_right).sum()),
        "Only ResNet18 correct": int((resnet_right & ~churro_right).sum()),
        "Only CHURRO correct": int((~resnet_right & churro_right).sum()),
        "Both incorrect": int((~resnet_right & ~churro_right).sum()),
    }
    write_json(out / "agreement-seed-42.json", agreement)
    fig, ax = plt.subplots(figsize=(7.1, 3.1), layout="constrained")
    bars = ax.barh(list(agreement), list(agreement.values()), color=COLORS)
    ax.bar_label(bars, padding=4)
    ax.invert_yaxis()
    ax.set(title="MarVen · ResNet18 and CHURRO-3B agreement · Seed 42",
           xlabel="Test lines", xlim=(0, max(agreement.values()) * 1.18))
    save(fig, out / "which-model-was-correct.png")
    write_readme(out / "README.md", "ResNet18 versus CHURRO-3B",
                 ["ResNet18 and CHURRO-3B predictions come from the same seed-42 comparison."],
                 [("F1 by writer", "unseen-page-writer-f1.png"),
                  ("Prediction agreement", "which-model-was-correct.png")])


def publication_selection(cache: Path, predictions: Path) -> list:
    return select_lines(predictions, cache / "split.json", per_scribe=3, seed=42)


def sample_report(partitions, selection, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "selected-lines.csv", SELECTION_FIELDS,
              [[item[field] for field in SELECTION_FIELDS] for item in selection])
    images = {(row.page_id, row.line_id): row.image_path for row in partitions["test"]}
    trace = []
    for label, writer in enumerate(WRITERS):
        example = next(item for item in selection if item["label"] == label)
        key = example["page_id"], example["line_id"]
        filename = f"writer-{ascii_uppercase[label].lower()}-line.png"
        copy2(images[key], out / filename)
        trace.append((writer, filename, *key))
    write_csv(out / "source-lines.csv", ("writer", "image", "page_id", "line_id"), trace)
    write_readme(out / "README.md", "Sample writer lines",
                 ["One original test crop per writer from the shared seed-42 explanation selection."],
                 [(writer, filename) for writer, filename, *_ in trace])


def final_report(cache: Path, run: Path, out: Path, partitions: dict, block: int) -> None:
    y = np.array([row.label for row in partitions["test"]])
    rows = {(row.page_id, row.line_id): i for i, row in enumerate(partitions["test"])}
    pages = np.array([page for page, _ in rows])
    fits = {name: fit_paths(run, name, block) for name in MODELS}
    probabilities = {name: align_predictions(paths[1], rows, y, len(SCRIBES)) for name, paths in fits.items()}
    models = {name: scores(y, prob, list(SCRIBES)) for name, prob in probabilities.items()}
    fit_metrics = {name: read_json(paths[0]) for name, paths in fits.items()}
    for name in MODELS:
        for metric in METRICS:
            if not np.isclose(models[name][metric], fit_metrics[name]["test"][metric], rtol=0, atol=1e-8):
                raise ValueError(f"{MODELS[name]} saved test metric {metric} differs from its aligned predictions")
    model_out = out / "01-models"
    writers = {
        name: model_report(name, color, fit_metrics[name], models[name], y, probabilities[name], pages, model_out / name)
        for name, color in zip(MODELS, COLORS, strict=True)
    }
    write_readme(model_out / "README.md", "Individual models", [],
                 [(label, f"{name}/README.md") for name, label in MODELS.items()])
    selection = publication_selection(cache, fits["churro"][1])
    comparison_report(out / "02-model-comparison", y, rows, probabilities, models, writers)
    pair_report(y, probabilities, models, out / "03-resnet18-vs-churro")
    sample_report(partitions, selection, out / "04-writer-lines")
    links = [("Dataset and splits", "00-data/README.md"), ("32 CHURRO blocks", "00-blocks/README.md"),
             ("Individual models", "01-models/README.md"), ("Four-model comparison", "02-model-comparison/README.md"),
             ("ResNet18 and CHURRO prediction agreement", "03-resnet18-vs-churro/README.md"),
             ("Sample writer lines", "04-writer-lines/README.md"),
             ("Grad-CAM and attention gallery", "05-explanations/README.md")]
    links.append(("Training run durations", "training-time.png"))
    from training_summary import publish
    publish(run, out)
    links.append(("Epochs, best checkpoints and exact training times", "training-summary.md"))
    links.append(("Methods and hyperparameters", "../METHODS.md"))
    from supplementary import complete
    complete(cache, run, out)
    links.extend([
        ("Experiment coverage checklist", "coverage.json"),
    ])
    write_readme(out / "README.md", "Specchieri MarVen writer identification",
                 [f"Writer A and Writer B are compared on the same {len(y):,} held-out lines. "
                  f"The shared comparison uses frozen CHURRO-3B block {block}."], links)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "depth", "final"))
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        partitions = load_partitions(args.cache_dir)
        if args.stage in ("data", "final"):
            data_report(partitions, args.out / "00-data")
        if args.stage in ("depth", "final"):
            selection = depth_selection(args.run_dir)
            depth_report(selection, args.out / "00-blocks")
        if args.stage == "final":
            final_report(args.cache_dir, args.run_dir, args.out, partitions, selection["block"])
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(f"Published {args.stage} figures in {args.out}")


if __name__ == "__main__":
    main()
