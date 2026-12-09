"""Step 3 of the CHURRO probe: where does the encoder look? (evidence maps)

    CUDA_VISIBLE_DEVICES=2 python nuremberg-7/experiments/01_churro_probe/explain.py \
        --results nuremberg-7/experiments/01_churro_probe/results/plain --split-json nuremberg-7/docs/split_v1.json

The head works on the mean of the encoder's merged tokens ("out", 2048-d). Because a mean and a linear
layer are both linear, the score of a class splits EXACTLY into one contribution per token:

    logit_c = b_c + sum_i  (W_c / std) . t_i / n  -  (W_c / std) . mean
    token evidence of class p against class q:  s_i = ((W_p - W_q) / std) . t_i / n

A map of s_i over the line shows which parts of the line push the decision towards p and away from q
(red = towards p, blue = towards q). The script checks that the token scores add up to the real logit
difference and prints the largest error. This is not Grad-CAM (nothing is back-propagated) but it is
exact for this head. It explains the `out` head only.

Per scribe it shows the most confident correct test lines and the most confident mistakes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
from PIL import Image             # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.nuremberg_lines import build_samples, crop_line   # noqa: E402
from src.models.churro_encoder import ChurroEncoder              # noqa: E402


def pick(prob, y, per_scribe: int, wrong: int):
    """Indices: per scribe the most confident correct lines, then the most confident mistakes."""
    pred = prob.argmax(1)
    chosen = []
    for c in range(prob.shape[1]):
        ok = np.where((y == c) & (pred == c))[0]
        ok = ok[np.argsort(-prob[ok, c])][:per_scribe]
        bad = np.where((y == c) & (pred != c))[0]
        bad = bad[np.argsort(-prob[bad, pred[bad]])][:wrong]
        chosen += [(int(i), "correct") for i in ok] + [(int(i), "mistake") for i in bad]
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="nuremberg-7/experiments/01_churro_probe/results/plain")
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    ap.add_argument("--root", default="datasets/nuremberg")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--per-scribe", type=int, default=3, help="confident correct lines per scribe")
    ap.add_argument("--wrong", type=int, default=2, help="confident mistakes per scribe")
    ap.add_argument("--gray", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    res = Path(args.results)
    out = res / "explain"
    out.mkdir(parents=True, exist_ok=True)
    scribes = sorted(json.load(open(args.split_json, encoding="utf-8"))["scribes"])
    head = np.load(res / "out_head.npz")
    W, b, mean, std = head["W"], head["b"], head["mean"], head["std"]
    p = np.load(res / "out_predictions.npz")
    prob, y = p["test_prob"], p["test_y"]
    page_ids, line_ids = p["test_page_id"], p["test_line_id"]
    by_key = {(s.page_id, s.line_id): s for s in build_samples(args.root, args.split_json, "test")}

    enc = ChurroEncoder(device=args.device)
    rows_by_scribe: dict[int, list] = {c: [] for c in range(len(scribes))}
    worst_error = 0.0
    for i, kind in pick(prob, y, args.per_scribe, args.wrong):
        s = by_key[(str(page_ids[i]), str(line_ids[i]))]
        with Image.open(s.image_path) as page:
            crop = crop_line(page.convert("RGB"), s.polygon)
        if args.gray:
            crop = crop.convert("L").convert("RGB")
        tokens, (gh, gw), (width, height) = enc.encode_tokens(crop)
        n = len(tokens)
        pred = int(prob[i].argmax())
        # compare the predicted class with the true class (mistake) or with the runner-up (correct)
        other = int(y[i]) if kind == "mistake" else int(np.argsort(-prob[i])[1])
        diff = (W[pred] - W[other]) / std
        score = tokens @ diff / n                                    # one number per token
        z = (tokens.mean(0) - mean) / std
        logit = W @ z + b
        worst_error = max(worst_error, abs(float(score.sum() - (W[pred] - W[other]) @ (mean / std)
                                                + (b[pred] - b[other]) - (logit[pred] - logit[other]))))
        rows_by_scribe[int(y[i])].append({"crop": crop.resize((width, height)), "map": score.reshape(gh, gw),
                                          "title": f"true S{scribes[y[i]]} -> predicted S{scribes[pred]} "
                                                   f"(p={prob[i, pred]:.2f}), red = towards S{scribes[pred]}, "
                                                   f"blue = towards S{scribes[other]}  [{kind}] {s.page_id} line {s.line_id}"})

    for c, items in rows_by_scribe.items():
        if not items:
            continue
        fig, axes = plt.subplots(len(items), 1, figsize=(13, 1.9 * len(items)), squeeze=False)
        for ax, it in zip(axes[:, 0], items):
            m = it["map"]
            lim = max(abs(m).max(), 1e-9)
            heat = np.array(Image.fromarray(m.astype(np.float32)).resize(it["crop"].size, Image.BILINEAR))
            ax.imshow(it["crop"], cmap="gray")
            ax.imshow(heat, cmap="coolwarm", vmin=-lim, vmax=lim, alpha=0.45)
            ax.set_title(it["title"], fontsize=7)
            ax.axis("off")
        fig.suptitle(f"Evidence maps, scribe S{scribes[c]}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"evidence_S{scribes[c]}.png", dpi=130)
        plt.close(fig)
    (out / "check.json").write_text(json.dumps({"max_abs_error_token_sum_vs_logit_diff": worst_error}), encoding="utf-8")
    print(f"saved evidence maps to {out}; largest sum-vs-logit error {worst_error:.2e} (should be ~0)")


if __name__ == "__main__":
    main()
