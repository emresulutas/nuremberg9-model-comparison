"""Plot the measured seed-42 MarVen wall times from successful runner stages."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def seconds(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid elapsed time: {value}")
    return value


def stage_time(run: Path, name: str) -> float:
    record = json.loads((run / "timing" / f"{name}.json").read_text(encoding="utf-8"))
    if record["stage"] != name or record["status"] != "completed" or record["seed"] != 42:
        raise ValueError(f"Missing completed seed-42 timing for {name}")
    return seconds(record["elapsed_seconds"])


def duration(value: float) -> str:
    hours, leftover = divmod(round(value), 3600)
    minutes, secs = divmod(leftover, 60)
    if hours:
        return f"{hours} h {minutes:02} min"
    if minutes:
        return f"{minutes} min {secs:02} s"
    return f"{secs} s"


def plot(run: Path, target: Path) -> None:
    choice = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    if choice["seed"] != 42:
        raise ValueError("Expected a seed-42 selection")
    block = choice["block"]
    feature_time = stage_time(run, "extract")
    head_time = seconds(choice["elapsed_seconds"])
    sweep_time = stage_time(run, "probe")
    keys = ("resnet18", "resnet50", "swin_tiny", "churro")
    labels = ("ResNet18", "ResNet50", "Swin-Tiny", f"CHURRO · block {block}")
    primary = [stage_time(run, name) for name in keys[:-1]] + [feature_time + head_time]
    fig, ax = plt.subplots(figsize=(10, 4.65))
    fig.subplots_adjust(left=.25, right=.95, bottom=.32, top=.76)
    fig.text(.035, .91, "MarVen original-line training durations", fontsize=20, weight="bold", color="#163447")
    bars = ax.barh(range(4), [value / 60 for value in primary], height=.46,
                   color=["#376485", "#376485", "#376485", "#17847c"])
    ax.bar_label(bars, labels=[duration(value) for value in primary], padding=3, fontsize=10)
    ax.set_xlim(0, max(primary) / 60 * 1.4)
    ax.set_ylim(3.55, -.55)
    ax.set_yticks(range(4), labels=labels, fontsize=10)
    ax.set_xlabel("Elapsed wall-clock minutes")
    ax.grid(axis="x", color="#dae2e4", linewidth=.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.035, .17, f"CHURRO whole lines include {duration(feature_time)} for shared feature extraction and "
             f"{duration(head_time)} for the selected CPU head.", fontsize=9.5)
    fig.text(.035, .111, f"Fitting and evaluating all 32 heads took {duration(sweep_time)} in total, "
             "including the selected head.", fontsize=9.5)
    fig.text(.035, .052, "Seed 42. Times include evaluation and saving results.", fontsize=9.5)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    try:
        fig.savefig(temporary, format="png", dpi=300, facecolor="white")
        temporary.replace(target)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.run_dir, args.out)
