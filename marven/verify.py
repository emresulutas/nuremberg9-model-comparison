"""Verify completed MarVen artifacts against the shared manifests."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from report import METRICS, align_predictions, scores


def verify(cache, runs, report):
    partitions = {}
    pages = set()
    for split in ("train", "val", "test"):
        with (cache / f"{split}.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        partitions[split] = {(r["page_id"], r["line_id"]): int(r["label"]) for r in rows}
        assert len(partitions[split]) == len(rows)
        current = {r["page_id"] for r in rows}
        assert not pages & current
        pages |= current
    selection = json.loads((runs / "selection.json").read_text())
    assert selection["seed"] == 42
    assert len(selection["blocks"]) == 32
    assert selection["block"] == max(selection["blocks"], key=lambda r: r["validation_macro_f1"])["block"]
    block = selection["block"]
    paths = [runs / f"seed-42/churro/blk{block}_predictions.npz"]
    paths += [runs / "seed-42" / model / "predictions.npz" for model in ("resnet18", "resnet50", "swin_tiny")]
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            for split in ("val", "test"):
                actual = dict(zip(zip(data[f"{split}_page_id"], data[f"{split}_line_id"]), data[f"{split}_y"], strict=True))
                assert actual == partitions[split], str(path)
                prob = data[f"{split}_prob"]
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1), 1, atol=1e-5)
        metrics_path = path.with_name(path.name.replace("predictions.npz", "metrics.json"))
        stored = json.loads(metrics_path.read_text())
        for split in ("val", "test"):
            index = {key: i for i, key in enumerate(partitions[split])}
            truth = np.asarray(list(partitions[split].values()))
            aligned = align_predictions(path, index, truth, 2) if split == "test" else None
            if aligned is not None:
                computed = scores(truth, aligned, [1, 2])
                for metric in METRICS:
                    assert np.isclose(computed[metric], stored[split][metric], atol=1e-8), str(path)
    required = [
        report / "README.md", report / "00-data/split-table.png",
        report / "00-blocks/block-comparison.png",
        report / "02-model-comparison/final-result.png",
        report / "02-model-comparison/scores.json",
        report / "05-explanations/catalog.json",
        report / "05-explanations/line_explanations.png",
        report / "training-time.png",
        report / "training-summary.md",
        report / "training-summary.json",
        report / "training-summary.csv",
        report / "training-summary.png",
        report.parent.parent / "MARVEN_TRAINING_SUMMARY.md",
    ]
    for model in ("resnet18", "resnet50", "swin_tiny"):
        fit = runs / "seed-42" / model
        required.extend(fit / filename for filename in ("metrics.json", "best.pt", "predictions.npz"))
        configuration = json.loads((fit / "metrics.json").read_text())["run"]["config"]
        assert configuration["seed"] == 42 and configuration["input_view"] == "whole_line"
        required.extend(
            report / "01-models" / model / filename
            for filename in ("training-curves.png", "test-confusion-matrix.png")
        )
    for path in required:
        assert path.is_file() and path.stat().st_size > 0, f"Required deliverable missing: {path}"
    coverage = json.loads((report / "coverage.json").read_text())
    assert coverage["seed"] == 42
    assert all(row["present"] and (report / row["artifact"]).is_file() for row in coverage["requirements"])
    images = list(report.rglob("*.png"))
    assert images
    for path in images:
        with Image.open(path) as image:
            image.verify()
    result = {"status": "verified", "seed": 42, "block": block, "png_count": len(images),
              "split_lines": {k: len(v) for k, v in partitions.items()}}
    (runs / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.cache_dir, args.run_dir, args.out)
