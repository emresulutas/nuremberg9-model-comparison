"""Step 1a of the word-level explainability: find words that every scribe writes, and cut them out.

    python nuremberg-7/experiments/01_churro_probe/words_find.py            # CPU only, a few minutes

For the lines of the chosen split(s) (default: test, pages the model never saw) it
  1. reads the transcription of every single-scribe line and cuts the line into word boxes
     (src/data/nuremberg_words.py: valleys in the ink columns + letter counts of the transcript; every cut
     gets a quality, lines with quality <= --max-quality are accepted);
  2. counts every word per scribe over the accepted lines;
  3. lists the words that occur at least --min-count times for EVERY scribe (candidates for the five words);
  4. draws one picture per top candidate (rows = scribes, columns = word crops) and a check picture of
     random lines with their boxes, so the segmentation can be judged by eye.

Output folder (default nuremberg-7/experiments/01_churro_probe/results/words/):
  candidates.csv        word, total, count per scribe, minimum over scribes (all words with min >= 1)
  word_index.csv        every accepted word: word, scribe, page_id, line_id, token index, x0, x1 (columns in the
                        line crop made by crop_line), quality - the input of the next step (word-level maps)
  segmentation.json     lines seen / accepted per scribe, quality quantiles, acceptance at several thresholds
  sheet_<word>.png      crops of one candidate word, one row per scribe
  check_lines.png       lines from best to worst quality (all lines, accepted or not) with boxes and matched words
  README.md
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.nuremberg_lines import build_samples, iter_crops   # noqa: E402
from src.data.nuremberg_words import split_words, tokens         # noqa: E402

PER_ROW = 6          # crops per scribe in a sheet
MIN_LEN = 3          # shorter words are too small to judge by eye


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets/nuremberg")
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--min-count", type=int, default=6, help="a candidate occurs at least this often for every scribe")
    ap.add_argument("--max-quality", type=float, default=0.30, help="accept lines whose cut valleys are at most this busy")
    ap.add_argument("--top", type=int, default=8, help="how many candidates get a sheet")
    ap.add_argument("--out", default="nuremberg-7/experiments/01_churro_probe/results/words")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scribes = sorted(json.load(open(args.split_json, encoding="utf-8"))["scribes"])
    samples = [s for sp in args.splits for s in build_samples(args.root, args.split_json, sp)]
    print(f"{len(samples)} lines in {args.splits}; with a transcription: {sum(bool(s.text.strip()) for s in samples)}")

    seen, accepted = Counter(), Counter()
    qualities: list[float] = []
    count: dict[str, Counter] = defaultdict(Counter)       # word -> scribe -> n
    index: list[dict] = []
    boxes_of: dict[tuple[str, str], tuple[list[str], list[tuple[int, int]]]] = {}
    qc_pool: list[tuple] = []
    qc_rng = random.Random(args.seed)
    for s, crop in iter_crops(samples):
        words = tokens(s.text)
        if not words:
            continue
        seen[s.writer] += 1
        gray = np.asarray(crop.convert("L"))
        got = split_words(gray, words)
        if got is None:
            continue
        boxes, quality = got
        qualities.append(quality)
        if len(qc_pool) < 400:                          # reservoir sample of 400 lines (all qualities) for the check picture
            qc_pool.append((gray, words, boxes, s.writer, quality))
        elif (j := qc_rng.randrange(len(qualities))) < 400:
            qc_pool[j] = (gray, words, boxes, s.writer, quality)
        if quality > args.max_quality:
            continue
        accepted[s.writer] += 1
        boxes_of[(s.page_id, s.line_id)] = (words, boxes)
        for k, (w, (x0, x1)) in enumerate(zip(words, boxes)):
            count[w][s.writer] += 1
            index.append({"word": w, "scribe": s.writer, "page_id": s.page_id, "line_id": s.line_id,
                          "token": k, "x0": x0, "x1": x1, "quality": round(quality, 3)})

    stats = {str(c): {"lines": seen[c], "accepted": accepted[c],
                      "share": round(accepted[c] / seen[c], 3) if seen[c] else None} for c in scribes}
    q = np.array(qualities) if qualities else np.zeros(1)
    stats["quality_quantiles"] = {str(p): round(float(np.percentile(q, p)), 3) for p in (5, 10, 25, 50, 75, 90)}
    stats["accepted_share_at"] = {str(t): round(float((q <= t).mean()), 3) for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7)}
    stats["max_quality_used"] = args.max_quality
    (out / "segmentation.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print("quality quantiles:", stats["quality_quantiles"], "| share accepted at thresholds:", stats["accepted_share_at"])
    print("segmentation (lines with text -> accepted):", {k: f"{v['accepted']}/{v['lines']}" for k, v in stats.items() if k.isdigit()})

    rows = []
    for w, per in count.items():
        mins = min(per.get(c, 0) for c in scribes)
        if mins >= 1:
            rows.append((w, sum(per.values()), [per.get(c, 0) for c in scribes], mins))
    rows.sort(key=lambda r: (-r[3], -r[1]))
    with open(out / "candidates.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["word", "total", *[f"S{c}" for c in scribes], "min"])
        for w, tot, per, mins in rows:
            wr.writerow([w, tot, *per, mins])
    with open(out / "word_index.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["word", "scribe", "page_id", "line_id", "token", "x0", "x1", "quality"])
        wr.writeheader()
        wr.writerows(index)
    cands = [r for r in rows if len(r[0]) >= MIN_LEN and r[3] >= args.min_count][: args.top]
    print(f"\nwords seen for all {len(scribes)} scribes: {len(rows)}; with >= {args.min_count} per scribe and >= {MIN_LEN} letters: "
          f"{len([r for r in rows if len(r[0]) >= MIN_LEN and r[3] >= args.min_count])}")
    print("top candidates (word, total, per scribe " + str([f"S{c}" for c in scribes]) + ", min):")
    for w, tot, per, mins in cands:
        print(f"  {w:12s} {tot:5d} {per} min {mins}")

    check_lines(qc_pool, scribes, out / "check_lines.png", args.seed)
    wanted = {w for w, *_ in cands}
    rng = random.Random(args.seed)
    chosen: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in index:
        if r["word"] in wanted:
            chosen[(r["word"], r["scribe"])].append(r)
    pick = {}
    for key, lst in chosen.items():
        rng.shuffle(lst)
        for r in lst[:PER_ROW]:
            pick[(r["page_id"], r["line_id"], r["token"])] = key
    sub = [s for s in samples if any((s.page_id, s.line_id, k) in pick for k in range(60))]
    crops: dict[tuple[str, int], list] = defaultdict(list)
    for s, crop in iter_crops(sub):
        gray = np.asarray(crop.convert("L"))
        words, boxes = boxes_of[(s.page_id, s.line_id)]
        for k, (x0, x1) in enumerate(boxes):
            key = pick.get((s.page_id, s.line_id, k))
            if key is not None:
                crops[key].append(gray[:, max(x0 - 3, 0): x1 + 3])
    for w, tot, per, mins in cands:
        sheet(w, per, scribes, crops, out / f"sheet_{w}.png")
    (out / "README.md").write_text(README.format(splits=", ".join(args.splits), min_count=args.min_count), encoding="utf-8")
    print(f"\nwritten to {out}")


def check_lines(pool: list[tuple], scribes: list[int], path: Path, seed: int, n: int = 14) -> None:
    """Lines spread over the quality range (best first): word boxes (red) and the matched word under each box."""
    if not pool:
        return
    ordered = sorted(pool, key=lambda t: t[4])
    pick = [ordered[int(i * (len(ordered) - 1) / (n - 1))] for i in range(n)] if len(ordered) >= n else ordered
    fig, axes = plt.subplots(len(pick), 1, figsize=(13, 1.35 * len(pick)), squeeze=False)
    for ax, (gray, words, boxes, scribe, quality) in zip(axes[:, 0], pick):
        ax.imshow(gray, cmap="gray", aspect="auto")
        for w, (x0, x1) in zip(words, boxes):
            ax.axvspan(x0, x1, color="red", alpha=0.12)
            ax.text((x0 + x1) / 2, gray.shape[0] - 1, w, color="blue", fontsize=7, ha="center", va="bottom")
        ax.set_title(f"scribe S{scribe}, quality {quality:.2f} (low = clean gaps)", fontsize=7, loc="left", pad=1)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def sheet(word: str, per: list[int], scribes: list[int], crops: dict, path: Path) -> None:
    fig, axes = plt.subplots(len(scribes), PER_ROW, figsize=(PER_ROW * 1.9, len(scribes) * 0.95), squeeze=False)
    for r, c in enumerate(scribes):
        for j in range(PER_ROW):
            ax = axes[r, j]
            ax.axis("off")
            if j < len(crops.get((word, c), [])):
                ax.imshow(crops[(word, c)][j], cmap="gray", aspect="equal")
        axes[r, 0].text(-0.08, 0.5, f"S{c} (n={per[r]})", transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle(f'word "{word}": random test examples per scribe', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


README = """# Word candidates (step 1a)

Made by `nuremberg-7/experiments/01_churro_probe/words_find.py` from the transcriptions of the {splits} split(s).
The XML has no word boxes: a line with n words is cut at n-1 valleys of its ink columns, guided by the letter
counts of the transcription; every line gets a quality (low = clean valleys) and only lines up to a threshold
are used (`segmentation.json` shows how many lines pass at each threshold).

- `candidates.csv`: every word that occurs for every scribe, with its count per scribe (sorted by the minimum).
- `sheet_<word>.png`: random crops of one candidate word, one row per scribe: look at them to judge whether
  the boxes really contain the word.
- `check_lines.png`: lines from best to worst quality with boxes (red) and matched words (blue).
- `word_index.csv`: all accepted words with their column range in the line crop (input of the next step).
Candidates need at least {min_count} occurrences for every scribe.
"""

if __name__ == "__main__":
    main()
