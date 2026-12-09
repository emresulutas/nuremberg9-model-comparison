"""Extract every frozen CHURRO block and compare the Nuremberg-9 linear probes."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.churro_encoder import BLOCKS, MODEL_ID, ChurroEncoder  # noqa: E402

SPLITS = ("train", "val", "test")
LAYERS = tuple(f"blk{number}" for number in range(1, 33))
REFERENCE = ROOT / "nuremberg-9/experiments/01_balanced_probe/train_probe.py"


def build_encoder(device: str, dtype: torch.dtype) -> ChurroEncoder:
    encoder = ChurroEncoder(device=device, dtype=dtype)
    if len(encoder.visual.blocks) != len(LAYERS):
        raise ValueError(f"{MODEL_ID} does not have {len(LAYERS)} visual blocks")
    for index, name in enumerate(LAYERS):
        if name not in BLOCKS:
            encoder.visual.blocks[index].register_forward_hook(encoder._hook(name))
    return encoder


@torch.inference_mode()
def pool_blocks(encoder: ChurroEncoder, image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        encoder._forward(image)
    return torch.stack([encoder._pooled[name] for name in LAYERS]).cpu().numpy()


def extract(args: argparse.Namespace) -> None:
    if args.device == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") not in {"1", "2", "3"}:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one of 1, 2 or 3 for extraction")
    if args.out.exists():
        raise FileExistsError(args.out)
    encoder = build_encoder(args.device, torch.float16 if args.device == "cuda" else torch.float32)
    pending = []
    features, manifests = {}, {}
    for split in SPLITS:
        with (args.cache_dir / f"{split}.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if args.limit:
            rows = rows[: args.limit]
        if not rows:
            raise ValueError(f"No lines in {split}")
        manifests[split] = rows
        width = encoder.visual.config.hidden_size
        features[split] = {
            name: np.empty((len(rows), width), dtype=np.float16) for name in LAYERS
        }
        started = time.monotonic()
        for index, row in enumerate(rows):
            image_path = args.cache_dir / row["image"]
            values = pool_blocks(encoder, image_path)
            with np.errstate(over="ignore", invalid="ignore"):
                rounded = values.astype(np.float16)
            if np.isfinite(rounded).all():
                for name, vector in zip(LAYERS, rounded, strict=True):
                    features[split][name][index] = vector
            else:
                pending.append((split, index, image_path))
            done = index + 1
            if done % 100 == 0 or done == len(rows):
                rate = done / max(time.monotonic() - started, 1e-6)
                print(f"{split}: {done}/{len(rows)} lines · {rate:.1f} lines/s", flush=True)

    if pending:
        print(f"Re-extracting {len(pending)} lines in FP32", flush=True)
        del encoder
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        encoder = build_encoder(args.device, torch.float32)
        for split, index, image_path in pending:
            vectors = pool_blocks(encoder, image_path)
            if not np.isfinite(vectors).all():
                raise ValueError(f"FP32 features are nonfinite for {image_path}")
            for name, vector in zip(LAYERS, vectors, strict=True):
                matrix = features[split][name]
                if matrix.dtype == np.float16 and np.max(np.abs(vector)) > np.finfo(np.float16).max:
                    matrix = matrix.astype(np.float32)
                    features[split][name] = matrix
                matrix[index] = vector

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".marven-features-", dir=args.out.parent) as tmp:
        staging = Path(tmp) / "features"
        staging.mkdir()
        for split, rows in manifests.items():
            labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
            np.savez(
                staging / f"{split}.npz", **features[split], label=labels, writer=labels + 1,
                page_id=np.asarray([row["page_id"] for row in rows]),
                line_id=np.asarray([row["line_id"] for row in rows]),
            )
        info = {
            "model": MODEL_ID, "layers": list(LAYERS),
            "pooling": "FP32 token mean of each visual block, stored in FP16 when representable",
            "fp32_repairs": len(pending), "device": args.device, "torch": torch.__version__,
            "manifest_sha256": {
                split: hashlib.sha256((args.cache_dir / f"{split}.csv").read_bytes()).hexdigest()
                for split in SPLITS
            },
            "rows": {split: len(rows) for split, rows in manifests.items()},
        }
        (staging / "extract_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.out)


def fit(args: argparse.Namespace) -> None:
    spec = importlib.util.spec_from_file_location("nuremberg_balanced_probe", REFERENCE)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.probe7.LAYERS = LAYERS
    options = argparse.Namespace(
        seed=42, device="cpu", oversample="sqrt", weights="effective", beta=0.999,
        epochs=200, batch=512, lr=1e-3, weight_decay=1e-4, lr_patience=3, stop_patience=10,
    )
    data = {}
    for split in SPLITS:
        data[split], dropped = probe.probe7.load_split(args.features, split)
        if dropped or set(data[split]["label"].tolist()) != {0, 1}:
            raise ValueError(f"{split}: expected both MarVen classes and no dropped features")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    output = args.run_dir / "probe"
    output.mkdir(exist_ok=True)
    blocks = []
    for number, name in enumerate(LAYERS, start=1):
        started = time.perf_counter()
        with TemporaryDirectory(prefix=f".{name}-", dir=output) as tmp:
            staging = Path(tmp)
            result = probe.run_layer(name, data, [1, 2], options, staging)
            elapsed = time.perf_counter() - started
            for item in staging.iterdir():
                item.replace(output / item.name)
        info = {
            "block": number, "validation_macro_f1": result["val"]["macro_f1"],
            "test_macro_f1": result["test"]["macro_f1"], "elapsed_seconds": elapsed,
            "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
        }
        blocks.append(info)
        print(f"{name}: validation macro-F1 {info['validation_macro_f1']:.6f}", flush=True)

    # Iteration is in order, so max preserves the lower block index on an exact tie.
    best = max(blocks, key=lambda row: row["validation_macro_f1"])
    chosen = args.run_dir / "seed-42/churro"
    chosen.mkdir(parents=True, exist_ok=True)
    for file in output.glob(f"blk{best['block']}_*"):
        shutil.copy2(file, chosen / file.name)
    selection = {
        **best, "seed": 42, "metric": "val.macro_f1", "tie_break": "lowest block number",
        "blocks": blocks, "config": vars(options),
        "reference_sha256": hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
    }
    temp = args.run_dir / ".selection.tmp"
    temp.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.run_dir / "selection.json")
    print(f"Selected block {best['block']} on validation macro-F1", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extractor = commands.add_parser("extract")
    extractor.add_argument("--cache-dir", type=Path, required=True)
    extractor.add_argument("--out", type=Path, required=True)
    extractor.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    extractor.add_argument("--limit", type=int, default=0, help="Positive bound for a smoke cache")
    extractor.set_defaults(run=extract)
    fitter = commands.add_parser("fit")
    fitter.add_argument("--features", type=Path, required=True)
    fitter.add_argument("--run-dir", type=Path, required=True)
    fitter.set_defaults(run=fit)
    arguments = parser.parse_args()
    arguments.run(arguments)
