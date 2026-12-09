"""Step 1b: does the blk16 probe recognise the scribe from ONE word? Evidence, Grad-CAM, attention per word.

    CUDA_VISIBLE_DEVICES=2 python nuremberg-7/experiments/01_churro_probe/explain_words.py

Needs words_find.py to have run (nuremberg-7/docs/words_v1.json, results/words/word_index.csv). For the five chosen words
and every scribe it takes up to --n test crops of that word (boxes from word_index.csv, kept by the rule in
nuremberg-7/docs/words_v1.json), gives each crop to the frozen CHURRO encoder exactly like a line (same processor, grey),
and with the blk16 head of each run (plain, weighted) it
  - predicts the scribe (the heads were trained on whole lines, never on single words: this is a hard test),
  - draws evidence, Grad-CAM (block 8 -> blk16 head) and attention received (block 16), as explain_blk16.py,
  - measures how much of the top 20 % patches lies on ink.
Results: <results>/<run>/explain/words/
  word_gallery.png           7 scribes x 5 words, one crop per cell with the guess
  word_<word>.png            WHO: per scribe 3 crops, each with the probability of all 7 scribes as bars
  maps_<word>.png            WHERE: per scribe one crop with evidence, Grad-CAM, attention
  word_accuracy.png / .json  heatmap scribe x word; word_confusion.png; word_per_scribe.png
  ink_by_word.json           share of top patches on ink per word and method
  items_meta.json, maps.npz  every crop with word, true/predicted scribe and the raw maps (redraw without GPU)
  README.md
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
from explain_blk16 import attention_received, load_head, maps_for_head, to_grid, trace   # noqa: E402
from src.common.explain_plots import save_maps                                          # noqa: E402
from src.common.explain_word_plots import (accuracy_table, draw_accuracy, draw_confusion, draw_gallery, draw_maps,   # noqa: E402
                                           draw_gallery, draw_per_scribe, draw_who, overlap_by_word, slug)

PAD = 3      # columns of paper kept left and right of a word box (as in words_find.py)


def select(rows: list[dict], cfg: dict, words: list[str], scribes: list[int], n: int, seed: int) -> list[dict]:
    """Up to n boxes per (word, scribe) that pass the rule of nuremberg-7/docs/words_v1.json."""
    rule = cfg["example_rule"]
    lo, hi = rule["width_vs_median"]
    by: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        if r["word"] in words and int(r["scribe"]) in scribes:
            by[(r["word"], int(r["scribe"]))].append(r)
    picks = []
    rng = random.Random(seed)
    for (word, scribe), lst in sorted(by.items()):
        med = statistics.median(int(r["x1"]) - int(r["x0"]) for r in lst)
        ok = [r for r in lst if float(r["quality"]) <= rule["max_quality"] and lo * med <= int(r["x1"]) - int(r["x0"]) <= hi * med]
        rng.shuffle(ok)
        picks += ok[:n]
    return picks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="nuremberg-7/experiments/01_churro_probe/results")
    ap.add_argument("--runs", nargs="+", default=["plain", "weighted"])
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    ap.add_argument("--words-json", default="nuremberg-7/docs/words_v1.json")
    ap.add_argument("--word-index", default="nuremberg-7/experiments/01_churro_probe/results/words/word_index.csv")
    ap.add_argument("--root", default="datasets/nuremberg")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=30, help="crops per (word, scribe)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from PIL import Image                                              # noqa: F401
    from src.data.nuremberg_lines import build_samples, iter_crops
    from src.models.churro_encoder import ChurroEncoder

    cfg = json.load(open(args.words_json, encoding="utf-8"))
    words, scribes = cfg["words"], sorted(json.load(open(args.split_json, encoding="utf-8"))["scribes"])
    rows = list(csv.DictReader(open(args.word_index, encoding="utf-8")))
    picks = select(rows, cfg, words, scribes, args.n, args.seed)
    print(f"{len(picks)} word crops for {len(words)} words x {len(scribes)} scribes")
    by_line: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in picks:
        by_line[(p["page_id"], p["line_id"])].append(p)
    samples = [s for s in build_samples(args.root, args.split_json, "test") if (s.page_id, s.line_id) in by_line]

    heads = {run: load_head(Path(args.results) / run / "blk16_head.npz", args.device) for run in args.runs}
    enc = ChurroEncoder(device=args.device, dtype=torch.float32)
    for prm in enc.visual.parameters():
        prm.requires_grad_(False)
    items: dict[str, list] = {run: [] for run in args.runs}
    meta: dict[str, list] = {run: [] for run in args.runs}
    checks = {run: {"max_sum_error": 0.0, "max_grad_error": 0.0} for run in args.runs}

    for s, line in iter_crops(samples):
        gray_line = line.convert("L")
        for p in by_line[(s.page_id, s.line_id)]:
            x0, x1 = max(int(p["x0"]) - PAD, 0), int(p["x1"]) + PAD
            crop = gray_line.crop((x0, 0, x1, gray_line.height)).convert("RGB")
            batch = enc.processor(images=[crop], size=enc.size, return_tensors="pt")
            pixels = batch["pixel_values"].to(args.device, torch.float32)
            grid = batch["image_grid_thw"].to(args.device)
            st = trace(enc.visual, pixels, grid)
            h, w = st["h"], st["w"]
            att = attention_received(st["qk"])
            att_map = to_grid(att, st["window_index"], h, w) if att is not None else np.zeros((h, w), np.float32)
            shown = crop.resize((w * 14, h * 14))
            true = scribes.index(s.writer)
            for run in args.runs:
                m = maps_for_head(st, heads[run], None, true)
                ev, cam = (to_grid(m[k], st["window_index"], h, w) for k in ("evidence", "cam"))
                checks[run]["max_sum_error"] = max(checks[run]["max_sum_error"], m["sum_error"])
                checks[run]["max_grad_error"] = max(checks[run]["max_grad_error"], m["grad_error"])
                pred = int(torch.argmax(m["logits"]))
                prob = float(torch.softmax(m["logits"], 0)[pred])
                items[run].append({"crop": np.asarray(shown), "evidence": ev.astype(np.float32), "cam": cam.astype(np.float32),
                                   "attention": att_map.astype(np.float32), "scribe": true, "pred": pred, "word": p["word"],
                                   "probs": torch.softmax(m["logits"], 0).cpu().numpy(),
                                   "kind": "correct" if pred == true else "mistake",
                                   "title": f"{p['word']} S{s.writer}"})
                meta[run].append({"word": p["word"], "true": s.writer, "pred": scribes[pred], "prob": round(prob, 4),
                                  "probs": [round(float(x), 4) for x in torch.softmax(m["logits"], 0)],
                                  "page_id": s.page_id, "line_id": s.line_id, "token": int(p["token"])})
            del st
    for run in args.runs:
        out = Path(args.results) / run / "explain" / "words"
        out.mkdir(parents=True, exist_ok=True)
        its = items[run]
        save_maps(out, its)
        (out / "items_meta.json").write_text(json.dumps(meta[run], ensure_ascii=False, indent=1), encoding="utf-8")
        for word in words:
            sub = [it for it in its if it["word"] == word]
            draw_who(sub, word, scribes, run, out / f"word_{slug(word)}.png")
            draw_maps(sub, word, scribes, run, out / f"maps_{slug(word)}.png")
        acc, cnt = accuracy_table(its, words, len(scribes))
        draw_accuracy(its, words, scribes, run, out / "word_accuracy.png")
        draw_confusion(its, scribes, run, out / "word_confusion.png")
        draw_per_scribe(its, scribes, run, out / "word_per_scribe.png")
        draw_gallery(its, words, scribes, run, out / "word_gallery.png")
        per_scribe = {f"S{scribes[c]}": float(np.mean([it["pred"] == c for it in its if it["scribe"] == c]))
                      if any(it["scribe"] == c for it in its) else None for c in range(len(scribes))}
        summary = {"crops": len(its), "overall_accuracy": float(np.mean([it["pred"] == it["scribe"] for it in its])),
                   "balanced_accuracy": float(np.nanmean([v for v in per_scribe.values() if v is not None])),
                   "per_scribe": per_scribe,
                   "per_word_scribe": {w: {f"S{scribes[c]}": {"n": int(cnt[c, i]), "acc": None if np.isnan(acc[c, i]) else float(acc[c, i])}
                                           for c in range(len(scribes))} for i, w in enumerate(words)},
                   "checks": checks[run]}
        (out / "word_accuracy.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "ink_by_word.json").write_text(json.dumps(overlap_by_word(its, words), ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "README.md").write_text(README, encoding="utf-8")
        print(run, {k: v for k, v in summary.items() if k != "per_word_scribe"})


README = """# Word-level blk16 maps

Made by `nuremberg-7/experiments/01_churro_probe/explain_words.py`. Single-word crops (boxes from `words_find.py`, rule in
`nuremberg-7/docs/words_v1.json`) go through the frozen CHURRO encoder like a line; the blk16 head (trained on whole lines)
predicts the scribe. `word_<word>.png`: per scribe 3 crops, each with bars = probability of every scribe.
`maps_<word>.png`: per scribe one crop with evidence, Grad-CAM, attention (yellow = top 15 % patches).
`word_accuracy.png/json`, `word_confusion.png`, `word_per_scribe.png`: share of crops assigned to the right scribe. `ink_by_word.json`: share of the top 20 %
patches lying on ink. `items_meta.json`, `maps.npz`: every crop and its maps.
The boxes are estimated, not labelled: a wrong box (neighbour word, cut word) counts as a wrong example.
"""

if __name__ == "__main__":
    main()
