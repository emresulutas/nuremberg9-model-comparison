"""Redraw the blk16 figures and ink-overlap numbers from the saved maps (no GPU, no model needed).

    python nuremberg-7/experiments/01_churro_probe/redraw_blk16.py            # then: python nuremberg-7/scripts/build_report.py ...

Reads <results>/<run>/explain/blk16/maps.npz written by explain_blk16.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common.explain_plots import load_maps, render   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="nuremberg-7/experiments/01_churro_probe/results")
    ap.add_argument("--runs", nargs="+", default=["plain", "weighted"])
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    args = ap.parse_args()
    scribes = sorted(json.load(open(args.split_json, encoding="utf-8"))["scribes"])
    for run in args.runs:
        out = Path(args.results) / run / "explain" / "blk16"
        old = json.loads((out / "check.json").read_text(encoding="utf-8")) if (out / "check.json").exists() else {}
        render(out, run, load_maps(out), scribes, old)
        print("redrawn", out)


if __name__ == "__main__":
    main()
