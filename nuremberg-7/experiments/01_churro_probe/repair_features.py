"""Repair lines whose fp16 features overflowed (NaN or inf): recompute only those lines in fp32, in place.

    CUDA_VISIBLE_DEVICES=2 python nuremberg-7/experiments/01_churro_probe/repair_features.py \
        --features features/churro_v1 --split-json nuremberg-7/docs/split_v1.json

extract_features.py warns "non-finite values in <split>" when this is needed. Does nothing (and loads no
model) if every feature is finite. A line that is still not finite in fp32 is left as it is and reported;
train_probe.py then drops it and says so.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.nuremberg_lines import build_samples, crop_line   # noqa: E402
from src.models.churro_encoder import FEATURES, ChurroEncoder     # noqa: E402


def bad_rows(d: dict) -> np.ndarray:
    bad = np.zeros(len(d["label"]), bool)
    for name in FEATURES:
        bad |= ~np.isfinite(d[name].astype(np.float32)).all(axis=1)
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="features/churro_v1")
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    ap.add_argument("--root", default="datasets/nuremberg")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gray", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    enc = None
    for split in ("train", "val", "test"):
        for fname in sorted(glob.glob(str(Path(args.features) / f"{split}*.npz"))):
            d = {k: v for k, v in np.load(fname).items()}
            bad = bad_rows(d)
            if not bad.any():
                print(f"{fname}: all finite")
                continue
            if enc is None:
                enc = ChurroEncoder(device=args.device, dtype=torch.float32)
            by_key = {(s.page_id, s.line_id): s for s in build_samples(args.root, args.split_json, split)}
            for i in np.where(bad)[0]:
                s = by_key[(str(d["page_id"][i]), str(d["line_id"][i]))]
                with Image.open(s.image_path) as page:
                    crop = crop_line(page.convert("RGB"), s.polygon)
                if args.gray:
                    crop = crop.convert("L").convert("RGB")
                vec = enc.encode(crop)
                ok = all(np.isfinite(vec[k].astype(np.float32)).all() for k in FEATURES)   # after the fp16 cast
                print(f"{fname}: row {i} ({s.page_id} line {s.line_id}, {crop.size[0]}x{crop.size[1]} px, "
                      f"scribe {s.writer}): {'repaired in fp32' if ok else 'STILL NOT FINITE'}")
                if ok:
                    for k in FEATURES:
                        d[k][i] = vec[k]
            np.savez(fname, **d)


if __name__ == "__main__":
    main()
