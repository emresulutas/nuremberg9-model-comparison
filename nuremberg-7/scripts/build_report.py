"""Assemble the review folder nuremberg-7/report/nuremberg_scribes/ from docs/ and experiment results.

    python nuremberg-7/scripts/build_report.py                                   # default run
    python nuremberg-7/scripts/build_report.py --run plain=nuremberg-7/experiments/01_churro_probe/results/plain \
                                   --run weighted=nuremberg-7/experiments/01_churro_probe/results/weighted

Re-run any time results change (the folder is rebuilt from scratch). Layout, like report/marven_binary:

    nuremberg-7/report/nuremberg_scribes/
      README.md                 headline tables, how to read, caveats
      0_data/                   scribe pies/bars, scribe x book heatmap, split table (from docs/*.json)
      1_methods/                what each experiment does and why, and why each metric
      2_results_per_model/<run>/<depth>/   curves, confusion matrices, per-scribe tables, pies, ROC/PR curves,
                                           accuracy per book / per page / on multi-scribe pages
      3_comparison/             all runs and depths side by side (table, bars, recall per scribe)
      4_explainability/<run>/   where the encoder looks (copied from <results>/explain, made by explain.py)
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common import report_plots as rp  # noqa: E402

DEPTH_ORDER = ["blk8", "blk16", "blk24", "blk32", "out"]


def write_csv(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def fmt(c) -> str:
    return "-" if isinstance(c, float) and np.isnan(c) else f"{c:.3f}" if isinstance(c, float) else str(c)


def md_table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def build_data(out: Path, split: dict, stats: dict) -> None:
    scribes = sorted(split["scribes"])
    d = out / "0_data"
    rp.pies_lines_per_scribe(split["summary"], scribes, d / "lines_per_scribe_pies.png")
    rp.bars_lines_pages(split["summary"], scribes, d / "lines_pages_per_split.png")
    rp.band_heatmap(stats, scribes, d / "scribe_vs_book_heatmap.png")
    header = ["scribe", "train lines", "train pages", "val lines", "val pages", "test lines", "test pages"]
    rows = [[f"S{s}"] + [split["summary"][sp][str(s)][k] for sp in rp.SPLITS for k in ("lines", "pages")] for s in scribes]
    rp.table_png(header, rows, d / "split_table.png", title=f"Split {split['seed']} (page-disjoint), scribes {scribes}")
    write_csv(d / "split_table.csv", header, rows)


def build_run(out: Path, run: str, res_dir: Path, names: list[str]) -> dict:
    """Per-depth figures and numbers of one run. Returns {depth: info}."""
    files = sorted(res_dir.glob("*_metrics.json"),
                   key=lambda f: DEPTH_ORDER.index(f.name.split("_")[0]) if f.name.split("_")[0] in DEPTH_ORDER else 99)
    info = {}
    for mfile in files:
        layer = mfile.name.replace("_metrics.json", "")
        res = json.loads(mfile.read_text(encoding="utf-8"))
        dst = out / "2_results_per_model" / run / layer
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mfile, dst / "metrics.json")
        if (res_dir / f"{layer}_curves.png").exists():
            shutil.copy2(res_dir / f"{layer}_curves.png", dst / "training_curves.png")
        for sp in ("val", "test"):
            cm = res[sp]["confusion_matrix"]
            rp.confusion(cm, names, dst / f"confusion_{sp}.png", title=f"{layer} {sp}")
            header = ["scribe", "precision", "recall", "F1", "support"]
            rows = [[names[i], m["precision"], m["recall"], m["f1"], m["support"]]
                    for i, m in enumerate(rp.per_class_metrics(cm))]
            rp.table_png(header, rows, dst / f"per_scribe_{sp}.png", title=f"{run} {layer} {sp}: per scribe",
                         best_cols=(1, 2, 3))
            write_csv(dst / f"per_scribe_{sp}.csv", header, rows)
        rp.outcome_pies(res["test"]["confusion_matrix"], names, dst / "outcome_pies_test.png")
        entry = {"res": res, "auc": None, "multi": None}
        pfile = res_dir / f"{layer}_predictions.npz"
        if pfile.exists():
            p = np.load(pfile)
            y, prob, pages = p["test_y"], p["test_prob"], p["test_page_id"]
            pred = prob.argmax(1)
            bands = rp.band_accuracy(y, pred, pages, dst / "accuracy_per_book_test.png",
                                     title=f"{run} {layer}: test accuracy per book")
            rp.page_accuracy_hist(y, pred, pages, dst / "accuracy_per_page_test.png")
            rp.roc_pr_curves(y, prob, names, dst / "roc_pr_test.png", title=f"{layer} test")
            entry["auc"] = rp.ovr_scores(y, prob)
            entry["multi"] = rp.multi_scribe_pages(y, pred, pages)
            (dst / "extra_metrics_test.json").write_text(json.dumps(
                {"accuracy_per_book": bands, "ovr_scores": entry["auc"], "multi_scribe_pages": entry["multi"]},
                indent=1), encoding="utf-8")
        info[layer] = entry
    ex = res_dir / "explain"
    if ex.exists():
        shutil.copytree(ex, out / "4_explainability" / run, dirs_exist_ok=True)
    return info


def row_of(run: str, layer: str, e: dict) -> list:
    r = e["res"]
    nan = float("nan")
    return [run, layer, str(r["best_epoch"]), r["val"]["balanced_accuracy"], r["val"]["macro_f1"],
            r["test"]["balanced_accuracy"], r["test"]["macro_f1"], r["test"]["accuracy"],
            e["auc"]["roc_auc_macro"] if e["auc"] else nan,
            e["auc"]["average_precision_macro"] if e["auc"] else nan,
            e["multi"]["balanced_accuracy"] if e["multi"] else nan]


HEADER = ["run", "depth", "best epoch", "val bAcc", "val F1", "test bAcc", "test F1", "test acc",
          "test AUC", "test mAP", "bAcc same-page"]


def build_comparison(out: Path, runs: dict, names, baseline) -> list:
    comp = out / "3_comparison"
    rows = [row_of(run, layer, e) for run, info in runs.items() for layer, e in info.items()]
    if baseline:
        nan = float("nan")
        rows.append(["band shortcut", "-", "-", baseline["val"]["balanced_accuracy"], nan,
                     baseline["test"]["balanced_accuracy"], nan, baseline["test"]["line_accuracy"], nan, nan, nan])
    shown = [[fmt(c) if isinstance(c, float) and np.isnan(c) else c for c in r] for r in rows]
    rp.table_png(HEADER, shown, comp / "comparison_table.png", title="Frozen CHURRO encoder + linear head",
                 best_cols=(3, 4, 5, 6, 7, 8, 9, 10))
    write_csv(comp / "comparison.csv", HEADER, shown)
    for run, info in runs.items():
        num = {l: {"val_balanced_accuracy": e["res"]["val"]["balanced_accuracy"], "val_macro_f1": e["res"]["val"]["macro_f1"],
                   "test_balanced_accuracy": e["res"]["test"]["balanced_accuracy"], "test_macro_f1": e["res"]["test"]["macro_f1"]}
               for l, e in info.items()}
        rp.layer_bars(num, baseline, comp / f"depth_bars_{run}.png")
        rp.recall_bars({l: e["res"]["test"]["recall_per_scribe"] for l, e in info.items()}, names,
                       comp / f"recall_per_scribe_{run}.png", title=f"Recall per scribe by depth (test), {run}")
    return shown


def outcome_section(runs: dict, baseline) -> str:
    """Which depth won, per run; appended to the methods file so it never goes stale."""
    L = ["", "## Outcome: which depth won", "",
         "_Generated by `nuremberg-7/scripts/build_report.py` from the results. The depth is chosen on validation "
         "macro-F1; the test columns are only reported._", ""]
    for run, info in runs.items():
        best = max(info, key=lambda l: info[l]["res"]["val"]["macro_f1"])
        best_test = max(info, key=lambda l: info[l]["res"]["test"]["balanced_accuracy"])
        rows = []
        for l, e in info.items():
            r = e["res"]
            rows.append([f"**{l}**" if l == best else l, str(r["best_epoch"]), r["val"]["macro_f1"],
                         r["val"]["balanced_accuracy"], r["test"]["macro_f1"], r["test"]["balanced_accuracy"],
                         e["multi"]["balanced_accuracy"] if e["multi"] else float("nan")])
        t = info[best]["res"]["test"]
        L += [f"### Run `{run}`", "",
              md_table(["depth", "best epoch", "val F1", "val bAcc", "test F1", "test bAcc", "same-page bAcc"], rows), "",
              f"**Winner (chosen on validation F1): `{best}`**: test balanced accuracy {t['balanced_accuracy']:.3f}, "
              f"test macro-F1 {t['macro_f1']:.3f}."]
        if baseline:
            L.append(f"The band shortcut baseline reaches {baseline['test']['balanced_accuracy']:.3f} balanced accuracy on test.")
        if best_test != best:
            L.append(f"On test balanced accuracy alone `{best_test}` would be slightly ahead, but the choice is made on validation.")
        L.append("")
    return "\n".join(L)


def build_readme(out: Path, split: dict, runs: dict, names, table_rows, has_explain: bool) -> None:
    L = ["# Scribe identification on the Nuremberg Letterbooks: results for review", ""]
    L.append(f"Scribes {split['scribes']} (7 best represented), page-disjoint split `nuremberg-7/docs/split_v1.json` "
             f"(seed {split['seed']}). Task: which scribe wrote a text line? Frozen CHURRO vision encoder, "
             "one linear layer on top, grayscale input. Run `plain` = no augmentation, plain cross-entropy "
             "(first experiment, as advised); run `weighted` (if present) = same with class weights.")
    L.append("")
    if runs:
        L.append("## All results (bAcc = balanced accuracy, mAP = mean average precision, same-page = balanced accuracy "
                 "on test pages with at least two scribes)")
        L.append("")
        L.append(md_table(HEADER, table_rows))
        for run, info in runs.items():
            best = max(info, key=lambda l: info[l]["res"]["val"]["macro_f1"])
            res = info[best]["res"]
            L += ["", f"### Run `{run}`: best depth by validation macro-F1 is **{best}**",
                  "(chosen on validation only; the test set decides nothing)", ""]
            sup = [m["support"] for m in rp.per_class_metrics(res["test"]["confusion_matrix"])]
            auc = info[best]["auc"]
            rows = [[n, str(s), float(r)] + ([auc["roc_auc"][i], auc["average_precision"][i]] if auc else [])
                    for i, (n, s, r) in enumerate(zip(names, sup, res["test"]["recall_per_scribe"]))]
            L.append(md_table(["scribe", "test lines", "recall"] + (["ROC-AUC", "AP"] if auc else []), rows))
            multi = info[best]["multi"]
            if multi:
                L += ["", f"Same-page test ({multi['pages']} pages, {multi['lines']} lines, scribes "
                          f"{[names[i] for i in multi['scribes']]}): accuracy {multi['accuracy']:.3f}, balanced accuracy "
                          f"{multi['balanced_accuracy']:.3f}."]
            cm = np.array(res["test"]["confusion_matrix"])
            off = [(cm[i, j], names[i], names[j]) for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j]]
            if off:
                L += ["", "Most frequent confusions (test): " +
                      ", ".join(f"{a} predicted as {b}: {int(n)}" for n, a, b in sorted(off, reverse=True)[:5])]
    else:
        L.append("_No model results yet: only the data section (0_data) is filled._")
    L += ["", "## How this folder is organised",
          "- **0_data/**: lines and pages per scribe and split (pies, bars, table), and scribe-vs-book heatmap.",
          "- **1_methods/**: what was done and why, including why each metric.",
          "- **2_results_per_model/<run>/<depth>/**: training curves, confusion matrices (counts and recall), "
          "per-scribe precision/recall/F1, correct-vs-wrong pies, ROC and precision-recall curves, accuracy per "
          "book, per page and on same-page test lines.",
          "- **3_comparison/**: all runs and depths side by side (table, CSV, bars, recall per scribe).",
          "- **4_explainability/**: " + ("evidence maps of the encoder (where each token pushes the decision)."
                                        if has_explain else "not run yet (explain.py)."),
          "", "## Read this first",
          "- Scribes are strongly tied to books (`0_data/scribe_vs_book_heatmap.png`). A model can score well by "
          "recognising the book (paper, scan) instead of the hand. The **band shortcut baseline** shows what that "
          "cheat achieves; a real result must be clearly above it. Two checks go further: accuracy per book, and "
          "the **same-page test**, where the paper is identical for every scribe.",
          "- Rare scribes (e.g. S10) have few lines and few pages, so their recall is noisy. Judge macro-F1 and "
          "balanced accuracy, not plain accuracy.",
          "- Depth is chosen on validation only; the test set is reported once per depth."]
    (out / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=None, metavar="NAME=PATH",
                    help="results folder of one run (repeatable); default plain=nuremberg-7/experiments/01_churro_probe/results/plain")
    ap.add_argument("--split-json", default="nuremberg-7/docs/split_v1.json")
    ap.add_argument("--stats", default="docs/stats_basic.json")
    ap.add_argument("--out", default="nuremberg-7/report/nuremberg_scribes")
    ap.add_argument("--methods", default="nuremberg-7/experiments/01_churro_probe/methods.md")
    args = ap.parse_args()

    out = ROOT / args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    split = json.loads((ROOT / args.split_json).read_text(encoding="utf-8"))
    stats = json.loads((ROOT / args.stats).read_text(encoding="utf-8"))
    scribes = sorted(split["scribes"])
    names = [f"S{s}" for s in scribes]
    build_data(out, split, stats)

    methods = ROOT / args.methods
    if methods.exists():
        (out / "1_methods").mkdir()
        shutil.copy2(methods, out / "1_methods" / "churro_probe_methods.md")
    (out / "4_explainability").mkdir()

    specs = args.run or ["plain=nuremberg-7/experiments/01_churro_probe/results/plain"]
    runs = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        res_dir = ROOT / path
        if res_dir.exists() and list(res_dir.glob("*_metrics.json")):
            runs[name] = build_run(out, name, res_dir, names)
    table_rows = build_comparison(out, runs, names, split.get("band_shortcut_baseline")) if runs else []
    mfile = out / "1_methods" / "churro_probe_methods.md"
    if runs and mfile.exists():
        with open(mfile, "a", encoding="utf-8") as fh:
            fh.write(outcome_section(runs, split.get("band_shortcut_baseline")))
    has_explain = any(out.joinpath("4_explainability").iterdir())
    if not has_explain:
        (out / "4_explainability" / "README.md").write_text("Filled by explain.py (not run yet).\n", encoding="utf-8")
    build_readme(out, split, runs, names, table_rows, has_explain)
    print(f"report -> {out}  (runs: {list(runs)})")


if __name__ == "__main__":
    main()
