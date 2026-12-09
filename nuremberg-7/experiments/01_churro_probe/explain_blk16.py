"""Step 3b of the CHURRO probe: where does the winning depth (blk16) look? Evidence, Grad-CAM, attention.

    CUDA_VISIBLE_DEVICES=2 python nuremberg-7/experiments/01_churro_probe/explain_blk16.py

For the same test lines (picked from the plain run) and for both heads (plain and weighted) it draws three
maps of the blk16 head on the line image:

  evidence   exact split of the logit difference (predicted vs runner-up / true scribe) into one
             contribution per patch token: s_i = ((W_p - W_q) / std) . t_i / n. red = towards the predicted
             scribe, blue = towards the other one.
  Grad-CAM   channel weights = mean gradient of the same logit difference with respect to the output of
             block 8; map = ReLU(sum_c weight_c * activation_c). The gradient runs through blocks 9-16 and the
             head. Only the positive part is shown (regions that raise the predicted-vs-other score).
  attention  how much attention each patch token receives in block 16 (a full-attention block),
             averaged over all query tokens and all heads. This is a property of the encoder, not of the
             head, so it is the same for plain and weighted.

Grad-CAM taken at block 16 itself would be the ReLU of the evidence map (mean pooling + linear head make
the gradient identical for every token); that is verified numerically (check.json, "grad_vs_closed_form").
The encoder runs in fp32 here (backward pass), the features of the probe were extracted in fp16.
Results: <results>/<run>/explain/blk16/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np                # noqa: E402
import torch                      # noqa: E402
from PIL import Image             # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common.explain_plots import render, save_maps   # noqa: E402
from src.models.churro_explain import (  # noqa: E402
    CAM_BLOCK as CAM_BLOCK,
    FEAT_BLOCK as FEAT_BLOCK,
    attention_received,
    get_window_index as get_window_index,
    load_head,
    to_grid,
    trace,
)


def maps_for_head(st: dict, head: dict, pred: int | None, true: int | None):
    """Evidence, Grad-CAM (both token-level) and the bookkeeping for one head and one line.

    other = true scribe when the head is wrong, else the runner-up."""
    T, A = st["T"], st["A"]
    W, b, mean, std = head["W"], head["b"], head["mean"], head["std"]
    n = T.shape[0]
    z = (T.mean(0) - mean) / std
    logits = W @ z + b
    order = torch.argsort(logits, descending=True)
    p = int(order[0]) if pred is None else pred
    other = int(true) if (true is not None and p != true) else int(order[1] if int(order[0]) == p else order[0])
    wdiff = W[p] - W[other]
    score = wdiff @ z + (b[p] - b[other])
    gT, gA = torch.autograd.grad(score, [T, A], retain_graph=True)
    diff = wdiff / std
    evidence = (T * diff).sum(1).detach() / n
    sum_error = float((evidence.sum() - wdiff @ (mean / std) + (b[p] - b[other]) - score.detach()).abs())
    grad_error = float((gT - diff / n).abs().max() / (diff / n).abs().max().clamp_min(1e-12))
    alpha = gA.mean(0)
    cam = torch.relu((A.detach() * alpha).sum(1))
    return {"pred": p, "other": other, "logits": logits.detach(), "evidence": evidence, "cam": cam.detach(),
            "sum_error": sum_error, "grad_error": grad_error}


def ink_correlation(maps: dict[str, np.ndarray], crop_gray: np.ndarray) -> dict[str, float]:
    """Pearson correlation of each map with ink darkness on the patch grid (1 = sits on the strokes)."""
    h, w = next(iter(maps.values())).shape
    dark = 255.0 - np.asarray(Image.fromarray(crop_gray).resize((w, h), Image.BOX), dtype=np.float64)
    out = {}
    for name, m in maps.items():
        a = np.abs(m) if name == "evidence" else m
        out[name] = float(np.corrcoef(a.ravel(), dark.ravel())[0, 1]) if a.std() > 0 and dark.std() > 0 else float("nan")
    return out


def pick(prob, y, per_scribe: int, wrong: int):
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
    ap.add_argument("--results", default="nuremberg-7/experiments/01_churro_probe/results")
    ap.add_argument("--runs", nargs="+", default=["plain", "weighted"])
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    ap.add_argument("--root", default="datasets/nuremberg")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--per-scribe", type=int, default=3)
    ap.add_argument("--wrong", type=int, default=2)
    ap.add_argument("--gray", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    from src.data.nuremberg_lines import build_samples, crop_line
    from src.models.churro_encoder import ChurroEncoder

    res = Path(args.results)
    scribes = sorted(json.load(open(args.split_json, encoding="utf-8"))["scribes"])
    p = np.load(res / args.runs[0] / "blk16_predictions.npz")
    prob, y, page_ids, line_ids = p["test_prob"], p["test_y"], p["test_page_id"], p["test_line_id"]
    by_key = {(s.page_id, s.line_id): s for s in build_samples(args.root, args.split_json, "test")}
    heads = {run: load_head(res / run / "blk16_head.npz", args.device) for run in args.runs}

    enc = ChurroEncoder(device=args.device, dtype=torch.float32)
    for prm in enc.visual.parameters():
        prm.requires_grad_(False)
    items: dict[str, list] = {run: [] for run in args.runs}
    checks = {run: {"max_sum_error": 0.0, "max_grad_error": 0.0, "pred_differs_from_stored": 0, "lines": 0} for run in args.runs}
    ink: dict[str, dict[str, list]] = {run: {"evidence": [], "cam": [], "attention": []} for run in args.runs}
    attention_ok = True

    for i, kind in pick(prob, y, args.per_scribe, args.wrong):
        s = by_key[(str(page_ids[i]), str(line_ids[i]))]
        with Image.open(s.image_path) as page:
            crop = crop_line(page.convert("RGB"), s.polygon)
        if args.gray:
            crop = crop.convert("L").convert("RGB")
        batch = enc.processor(images=[crop.convert("RGB")], size=enc.size, return_tensors="pt")
        pixels = batch["pixel_values"].to(args.device, torch.float32)
        grid = batch["image_grid_thw"].to(args.device)
        st = trace(enc.visual, pixels, grid)
        h, w = st["h"], st["w"]
        att = attention_received(st["qk"])
        attention_ok &= att is not None
        att_map = to_grid(att, st["window_index"], h, w) if att is not None else np.zeros((h, w), np.float32)
        shown = crop.resize((w * 14, h * 14))
        gray = np.asarray(shown.convert("L"))
        for run in args.runs:
            m = maps_for_head(st, heads[run], None, int(y[i]))
            ev, cam = (to_grid(m[k], st["window_index"], h, w) for k in ("evidence", "cam"))
            ch = checks[run]
            ch["max_sum_error"] = max(ch["max_sum_error"], m["sum_error"])
            ch["max_grad_error"] = max(ch["max_grad_error"], m["grad_error"])
            ch["pred_differs_from_stored"] += int(m["pred"] != int(prob[i].argmax())) if run == args.runs[0] else 0
            ch["lines"] += 1
            for name, v in ink_correlation({"evidence": ev, "cam": cam, "attention": att_map}, gray).items():
                ink[run][name].append(v)
            pr = torch.softmax(m["logits"], 0)
            title = (f"true S{scribes[y[i]]} -> predicted S{scribes[m['pred']]} (p={float(pr[m['pred']]):.2f}) "
                     f"vs S{scribes[m['other']]}  [{kind} in plain] {s.page_id} line {s.line_id}")
            items[run].append({"crop": np.asarray(shown), "evidence": ev.astype(np.float32), "cam": cam.astype(np.float32),
                               "attention": att_map.astype(np.float32), "title": title, "scribe": int(y[i]), "kind": kind})
        del st

    for run in args.runs:
        out = res / run / "explain" / "blk16"
        out.mkdir(parents=True, exist_ok=True)
        summary = {**checks[run], "attention_captured": attention_ok,
                   "ink_correlation": {k: float(np.nanmean(v)) if v else None for k, v in ink[run].items()},
                   "grad_vs_closed_form": "max relative error of autograd gradient vs diff/std/n at block 16"}
        save_maps(out, items[run])
        render(out, run, items[run], scribes, summary)
        print(run, summary)
    if not attention_ok:
        print("WARNING: attention could not be captured (rotary hook not called); attention rows are empty")


if __name__ == "__main__":
    main()
