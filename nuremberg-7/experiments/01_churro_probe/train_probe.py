"""Step 2 of the CHURRO probe: train a small classifier on the frozen features.

    python nuremberg-7/experiments/01_churro_probe/train_probe.py --features features/churro_v1 \
        --split-json nuremberg-7/docs/split_v1.json --out nuremberg-7/experiments/01_churro_probe/results/plain

Plain setup on purpose (first experiment): one linear layer, plain cross-entropy (class weights only
with --class-weights), no augmentation, ReduceLROnPlateau and early stopping on validation macro-F1,
best epoch kept. Also saves per-line predictions and the head (for explain.py). One run per depth
(blk8, blk16, blk24, blk32, out), so the results show which depth separates scribes best.
Reports macro-F1 and balanced accuracy (not plain accuracy), recall per scribe, and the
"band shortcut" baseline of the split file for comparison.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import torch                             # noqa: E402
import torch.nn.functional as F          # noqa: E402
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common.runinfo import provenance          # noqa: E402

LAYERS = ("blk8", "blk16", "blk24", "blk32", "out")


def load_split(folder: Path, split: str) -> tuple[dict[str, np.ndarray], int]:
    """All rows of a split. Rows with a non-finite feature (fp16 overflow, see repair_features.py) are
    dropped with a loud warning; the number dropped is returned and stored in summary.json."""
    files = sorted(glob.glob(str(folder / f"{split}*.npz")))
    if not files:
        raise FileNotFoundError(f"no {split}*.npz in {folder}")
    parts = [dict(np.load(f)) for f in files]
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    finite = np.ones(len(data["label"]), bool)
    for k in LAYERS:
        finite &= np.isfinite(data[k].astype(np.float32)).all(axis=1)
    dropped = int((~finite).sum())
    if dropped:
        print(f"WARNING: dropping {dropped} non-finite line(s) from {split}: "
              f"{[(str(p), str(l)) for p, l in zip(data['page_id'][~finite], data['line_id'][~finite])]}", flush=True)
        data = {k: v[finite] for k, v in data.items()}
    return data, dropped


def metrics(y_true, y_pred, n_classes: int) -> dict:
    labels = list(range(n_classes))
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "recall_per_scribe": [float(r) for r in recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def run_layer(layer: str, data: dict, n_classes: int, args, out_dir: Path) -> dict:
    dev = args.device
    xs = {sp: torch.tensor(data[sp][layer].astype(np.float32)) for sp in ("train", "val", "test")}
    ys = {sp: torch.tensor(data[sp]["label"]).long() for sp in ("train", "val", "test")}
    mean, std = xs["train"].mean(0), xs["train"].std(0).clamp_min(1e-6)     # statistics from train only
    xs = {sp: ((x - mean) / std).to(dev) for sp, x in xs.items()}
    ys = {sp: y.to(dev) for sp, y in ys.items()}

    torch.manual_seed(args.seed)
    model = torch.nn.Linear(xs["train"].shape[1], n_classes).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # the plateau scheduler and early stopping watch validation macro-F1 (as in the MarVen runs):
    # the loss is dominated by the big scribes, F1 also sees the rare ones
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=args.lr_patience)
    weight = None
    if args.class_weights:                     # optional ablation: inverse-frequency weights
        counts = torch.bincount(ys["train"], minlength=n_classes).float()
        weight = (counts.sum() / (n_classes * counts.clamp_min(1))).to(dev)

    history = {"train_loss": [], "val_loss": [], "val_balanced_acc": [], "val_macro_f1": [], "lr": []}
    best = {"val_f1": -1.0, "val_loss": float("inf"), "epoch": 0, "state": None}
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(ys["train"]), device=dev)
        total = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            loss = F.cross_entropy(model(xs["train"][idx]), ys["train"][idx], weight=weight)   # plain CE unless --class-weights
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_logits = model(xs["val"])
            val_loss = F.cross_entropy(val_logits, ys["val"]).item()
        val_pred = val_logits.argmax(1).cpu().numpy()
        val_true = ys["val"].cpu().numpy()
        history["train_loss"].append(total / len(perm))
        history["val_loss"].append(val_loss)
        history["val_balanced_acc"].append(float(balanced_accuracy_score(val_true, val_pred)))
        history["val_macro_f1"].append(float(f1_score(val_true, val_pred, average="macro", zero_division=0)))
        history["lr"].append(opt.param_groups[0]["lr"])
        val_f1 = history["val_macro_f1"][-1]
        sched.step(val_f1)
        if val_f1 > best["val_f1"] + 1e-4:
            best = {"val_f1": val_f1, "val_loss": val_loss, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= args.stop_patience:
            break                                                                  # early stopping

    model.load_state_dict(best["state"])
    model.eval()
    result = {"layer": layer, "best_epoch": best["epoch"], "epochs_run": epoch, "history": history}
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for sp in ("val", "test"):
        with torch.no_grad():
            prob = F.softmax(model(xs[sp]), dim=1).cpu().numpy()
        pred = prob.argmax(1)
        result[sp] = metrics(ys[sp].cpu().numpy(), pred, n_classes)
        saved.update({f"{sp}_prob": prob.astype(np.float32), f"{sp}_y": ys[sp].cpu().numpy(),
                      f"{sp}_page_id": data[sp]["page_id"], f"{sp}_line_id": data[sp]["line_id"]})
    np.savez_compressed(out_dir / f"{layer}_predictions.npz", **saved)      # per-line outputs for the report
    np.savez(out_dir / f"{layer}_head.npz", W=model.weight.detach().cpu().numpy(),     # for explain.py
             b=model.bias.detach().cpu().numpy(), mean=mean.numpy(), std=std.numpy())

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].axvline(best["epoch"] - 1, color="grey", ls=":")
    ax[0].set(title=f"{layer}: loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(history["val_balanced_acc"], label="val balanced acc")
    ax[1].plot(history["val_macro_f1"], label="val macro-F1")
    ax[1].set(title=f"{layer}: validation", xlabel="epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{layer}_curves.png", dpi=120)
    plt.close(fig)
    with open(out_dir / f"{layer}_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="features/churro_v1")
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    ap.add_argument("--out", default="nuremberg-7/experiments/01_churro_probe/results/plain")
    ap.add_argument("--layers", nargs="+", default=list(LAYERS))
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr-patience", type=int, default=3)
    ap.add_argument("--stop-patience", type=int, default=10)
    ap.add_argument("--class-weights", action="store_true", help="ablation: inverse-frequency class weights")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    split_info = json.load(open(args.split_json, encoding="utf-8"))
    scribes = sorted(split_info["scribes"])
    n_classes = len(scribes)
    folder = Path(args.features)
    loaded = {sp: load_split(folder, sp) for sp in ("train", "val", "test")}
    data = {sp: loaded[sp][0] for sp in loaded}
    dropped = {sp: loaded[sp][1] for sp in loaded}
    out_dir = Path(args.out)

    summary = {}
    for layer in args.layers:
        res = run_layer(layer, data, n_classes, args, out_dir)
        summary[layer] = {"best_epoch": res["best_epoch"],
                          **{f"{sp}_{m}": res[sp][m] for sp in ("val", "test") for m in ("balanced_accuracy", "macro_f1")}}
    base = split_info.get("band_shortcut_baseline", {})

    print(f"\nscribes (class order): {scribes}")
    print(f"{'layer':>6} {'epoch':>5} {'val bAcc':>9} {'val F1':>7} {'test bAcc':>10} {'test F1':>8}")
    for layer, s in summary.items():
        print(f"{layer:>6} {s['best_epoch']:>5} {s['val_balanced_accuracy']:>9.3f} {s['val_macro_f1']:>7.3f} "
              f"{s['test_balanced_accuracy']:>10.3f} {s['test_macro_f1']:>8.3f}")
    if base:
        print(f"band shortcut baseline: val bAcc {base['val']['balanced_accuracy']:.3f}  "
              f"test bAcc {base['test']['balanced_accuracy']:.3f}")
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"scribes": scribes, "summary": summary, "band_shortcut_baseline": base,
                   "dropped_nonfinite_lines": dropped,
                   "run": provenance(vars(args))}, fh, indent=1)
    print(f"\nwrote results to {out_dir}")


if __name__ == "__main__":
    main()
