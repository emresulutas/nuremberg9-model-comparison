"""Step 1 of the CHURRO probe: run every line crop once through the frozen encoder, save features.

    CUDA_VISIBLE_DEVICES=1 python nuremberg-7/experiments/01_churro_probe/extract_features.py \
        --root datasets/nuremberg --split-json nuremberg-7/docs/split_v1.json --out features/churro_v1

Writes <out>/<split>.npz (or <split>_shardK.npz with --shard K N): one row per line with the
features of every depth (blk8 blk16 blk24 blk32 out), label, writer, page id and line id.
Smoke test first:  add  --limit 20  (only the first 20 lines of each split).
Several GPUs: start one process per GPU with --shard 0 4, --shard 1 4, ... (shards split by page).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common.runinfo import provenance                      # noqa: E402
from src.data.nuremberg_lines import build_samples, iter_crops  # noqa: E402
from src.models.churro_encoder import FEATURES, ChurroEncoder   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets/nuremberg")
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    ap.add_argument("--out", default="features/churro_v1")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-pixels", type=int, default=50176)
    ap.add_argument("--max-pixels", type=int, default=1_003_520)
    ap.add_argument("--gray", action=argparse.BooleanOptionalAction, default=True,
                    help="grayscale input (3 channels), as in the MarVen runs: removes the colour shortcut")
    ap.add_argument("--only-scribes", type=int, nargs="+", default=None,
                    help="keep only the lines of these scribes (e.g. 11 12: add the new scribes to an existing cache)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N lines per split (smoke test)")
    ap.add_argument("--shard", type=int, nargs=2, metavar=("K", "N"), default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = ChurroEncoder(device=args.device, min_pixels=args.min_pixels, max_pixels=args.max_pixels)

    for split in args.splits:
        samples = build_samples(args.root, args.split_json, split)
        if args.only_scribes:
            samples = [s for s in samples if s.writer in set(args.only_scribes)]
        if args.shard:                                  # split by page so each page is opened once
            k, n = args.shard
            pages = sorted({s.image_path for s in samples})[k::n]
            keep = set(pages)
            samples = [s for s in samples if s.image_path in keep]
        if args.limit:
            samples = samples[: args.limit]
        feats = {name: [] for name in FEATURES}
        meta = {"label": [], "writer": [], "page_id": [], "line_id": []}
        t0 = time.time()
        for i, (s, crop) in enumerate(iter_crops(samples), 1):      # yields page by page
            if args.gray:
                crop = crop.convert("L").convert("RGB")
            vec = enc.encode(crop)
            for name in FEATURES:
                feats[name].append(vec[name])
            meta["label"].append(s.label)
            meta["writer"].append(s.writer)
            meta["page_id"].append(s.page_id)
            meta["line_id"].append(s.line_id)
            if i % 500 == 0 or i == len(samples):
                rate = i / (time.time() - t0)
                print(f"{split}: {i}/{len(samples)} lines, {rate:.1f} lines/s, "
                      f"eta {(len(samples) - i) / rate / 60:.1f} min", flush=True)
        arrays = {name: np.stack(v) for name, v in feats.items()}
        bad = {name: int((~np.isfinite(a.astype(np.float32))).sum()) for name, a in arrays.items()}
        if any(bad.values()):
            print(f"WARNING non-finite values in {split}: {bad}", flush=True)
        suffix = f"_shard{args.shard[0]}" if args.shard else ""
        np.savez(out / f"{split}{suffix}.npz", **arrays,
                 label=np.array(meta["label"]), writer=np.array(meta["writer"]),
                 page_id=np.array(meta["page_id"]), line_id=np.array(meta["line_id"]))
        print(f"saved {out / f'{split}{suffix}.npz'}", flush=True)

    with open(out / "extract_info.json", "w", encoding="utf-8") as fh:
        json.dump(provenance(vars(args)), fh, indent=1)


if __name__ == "__main__":
    main()
