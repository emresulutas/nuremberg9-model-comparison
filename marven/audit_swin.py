"""Re-evaluate the saved Swin checkpoint and audit split identities and pixels."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "nuremberg-9/experiments/05_model_comparison"), str(ROOT)]
import train_baseline as trainer
from data import load_rows


def audit(cache, runs, out):
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"1", "2", "3"}:
        raise ValueError("Select exactly one authorized GPU")
    trainer.SCRIBES = (1, 2)
    rows = {split: load_rows(cache, split) for split in ("train", "val", "test")}
    pixels, pages, keys = {}, {}, {}
    hashes = {}
    for split, samples in rows.items():
        pages[split] = {row.page_id for row in samples}
        keys[split] = {(row.page_id, row.line_id) for row in samples}
        pixels[split] = set()
        hashes[split] = []
        for row in samples:
            with Image.open(row.image_path) as image:
                gray = image.convert("L")
                digest = hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
                small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
                difference = small[:, 1:] > small[:, :-1]
                code = int.from_bytes(np.packbits(difference).tobytes(), "big")
            pixels[split].add(digest)
            hashes[split].append(code)
    split_checks = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        split_checks[f"{left}_{right}"] = {
            "shared_pages": len(pages[left] & pages[right]),
            "shared_ids": len(keys[left] & keys[right]),
            "identical_pixels": len(pixels[left] & pixels[right]),
        }
    if any(value for check in split_checks.values() for value in check.values()):
        raise ValueError(f"Split overlap detected: {split_checks}")
    candidates = []
    for index, code in enumerate(hashes["test"]):
        distance, nearest = min(((code ^ other).bit_count(), i) for i, other in enumerate(hashes["train"]))
        if distance <= 3:
            test, train = rows["test"][index], rows["train"][nearest]
            candidates.append({"distance": distance, "test": [test.page_id, test.line_id],
                               "train": [train.page_id, train.line_id]})
    checkpoint = torch.load(runs / "seed-42/swin_tiny/best.pt", map_location="cpu", weights_only=True)
    if checkpoint["scribes"] != [1, 2] or checkpoint["input_view"] != "whole_line":
        raise ValueError("Unexpected checkpoint class mapping or input")
    model = trainer.build_model("swin_tiny", pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to("cuda").eval()
    result = {"split_overlap_checks": split_checks, "perceptual_candidates": candidates,
              "checkpoint_epoch": checkpoint["best_epoch"], "replayed": {}}
    fit = json.loads((runs / "seed-42/swin_tiny/metrics.json").read_text())
    with np.load(runs / "seed-42/swin_tiny/predictions.npz", allow_pickle=False) as stored:
        for split in ("train", "val", "test"):
            loader = DataLoader(
                trainer.CropDataset(rows[split], trainer.build_transform()),
                batch_size=32, num_workers=2, collate_fn=trainer.group_by_shape,
            )
            probability = trainer.predict_lines(model, loader, torch.device("cuda"), 1_003_520)
            truth = np.asarray([row.label for row in rows[split]])
            summary = trainer.scores(truth, probability, [1, 2])
            summary["page_count"] = len(pages[split])
            summary["line_count"] = len(truth)
            if split != "train":
                saved = stored[f"{split}_prob"]
                if not np.array_equal(truth, stored[f"{split}_y"]):
                    raise ValueError("Saved labels differ from the manifest")
                summary["prediction_disagreements_with_saved"] = int(
                    (probability.argmax(1) != saved.argmax(1)).sum())
                summary["max_probability_difference"] = float(np.max(np.abs(probability - saved)))
                if summary["prediction_disagreements_with_saved"]:
                    raise ValueError(f"{split} checkpoint predictions differ")
            result["replayed"][split] = summary
            print(f"Replayed {split}: {summary['macro_f1']:.6f} macro-F1", flush=True)
    result["training_history"] = fit["history"]
    result["saved_validation_metrics"] = fit["val"]
    result["saved_test_metrics"] = fit["test"]
    result["epoch_limit"] = 200
    result["seed"] = 42
    out.mkdir(parents=True, exist_ok=True)
    (out / "swin-audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Swin audit complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.cache_dir, args.run_dir, args.out)
