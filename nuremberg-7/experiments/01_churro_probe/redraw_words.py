"""Redraw the word-level figures and tables from the saved maps (CPU only, no GPU, seconds).

    python nuremberg-7/experiments/01_churro_probe/redraw_words.py

Reads <results>/<run>/explain/words/{maps.npz, maps_meta.json, items_meta.json} and rewrites word_<word>.png,
word_accuracy.png, word_confusion.png, word_per_scribe.png and maps_<word>.png next to them
(needs the 'probs' field of items_meta.json, written by explain_words.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common.explain_plots import load_maps                                        # noqa: E402
from src.common.explain_word_plots import (draw_accuracy, draw_confusion, draw_gallery, draw_maps, draw_per_scribe,
                                           draw_who, slug)              # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="nuremberg-7/experiments/01_churro_probe/results")
    ap.add_argument("--runs", nargs="+", default=["plain", "weighted"])
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    ap.add_argument("--words-json", default="nuremberg-7/docs/words_v1.json")
    args = ap.parse_args()
    scribes = sorted(json.load(open(args.split_json, encoding="utf-8"))["scribes"])
    words = json.load(open(args.words_json, encoding="utf-8"))["words"]
    for run in args.runs:
        out = Path(args.results) / run / "explain" / "words"
        items = load_maps(out)
        meta = json.loads((out / "items_meta.json").read_text(encoding="utf-8"))
        for it, m in zip(items, meta):
            it["word"], it["pred"], it["probs"] = m["word"], scribes.index(m["pred"]), np.array(m["probs"])
        for w in words:
            sub = [it for it in items if it["word"] == w]
            draw_who(sub, w, scribes, run, out / f"word_{slug(w)}.png")
            draw_maps(sub, w, scribes, run, out / f"maps_{slug(w)}.png")
        draw_accuracy(items, words, scribes, run, out / "word_accuracy.png")
        draw_confusion(items, scribes, run, out / "word_confusion.png")
        draw_per_scribe(items, scribes, run, out / "word_per_scribe.png")
        draw_gallery(items, words, scribes, run, out / "word_gallery.png")
        print(run, "redrawn:", len(items), "crops ->", out)


if __name__ == "__main__":
    main()
