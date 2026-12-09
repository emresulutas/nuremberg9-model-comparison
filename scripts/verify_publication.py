"""Validate saved publication evidence without models, raw data or a GPU."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def metrics(y, probability):
    assert set(np.unique(y)) == {0, 1}
    prediction = probability.argmax(axis=1)
    f1, recall = [], []
    for label in (0, 1):
        tp = int(((y == label) & (prediction == label)).sum())
        fp = int(((y != label) & (prediction == label)).sum())
        fn = int(((y == label) & (prediction != label)).sum())
        f1.append(2 * tp / (2 * tp + fp + fn))
        recall.append(tp / (tp + fn))
    return dict(macro_f1=float(np.mean(f1)), balanced_accuracy=float(np.mean(recall)),
                accuracy=float(np.mean(prediction == y)))

def predictions(path, stored, split_pages, reference):
    calculated = {}
    with np.load(path, allow_pickle=False) as data:
        for split, expected in (("val", 536), ("test", 561)):
            y, probability = data[f"{split}_y"], data[f"{split}_prob"]
            pages, lines = data[f"{split}_page_id"], data[f"{split}_line_id"]
            assert len(y) == expected and probability.shape == (expected, 2), str(path)
            assert np.isfinite(probability).all() and (probability >= 0).all()
            assert (probability <= 1).all() and np.allclose(probability.sum(1), 1, atol=1e-5)
            identifiers = list(zip(map(str, pages), map(str, lines)))
            assert len(set(identifiers)) == expected, str(path)
            assert set(map(str, pages)) == split_pages[split], str(path)
            rows = dict(zip(identifiers, map(int, y)))
            if split in reference:
                assert rows == reference[split], str(path)
            else:
                reference[split] = rows
            calculated[split] = metrics(y, probability)
            for key, value in calculated[split].items():
                assert np.isclose(value, stored[split][key], atol=1e-8), (str(path), split, key)
    return calculated

def verify(output=None):
    results = ROOT / "marven/results"
    split = read_json(results / "split/split.json")
    pages = {k: set(v) for k, v in split["splits"].items()}
    assert split["seed"] == 42
    assert {k: len(v) for k, v in pages.items()} == {"train": 55, "val": 12, "test": 13}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not pages[a] & pages[b]
    metadata = read_json(results / "split/metadata.json")
    assert metadata["split_sha256"] == hashlib.sha256((results / "split/split.json").read_bytes()).hexdigest()
    selection = read_json(results / "selection.json")
    assert selection["seed"] == 42 and len(selection["blocks"]) == 32
    assert sorted(row["block"] for row in selection["blocks"]) == list(range(1, 33))
    best = min(selection["blocks"], key=lambda x: (-x["validation_macro_f1"], x["block"]))
    assert best["block"] == selection["block"] == 24
    reference, computed = {}, {}
    for model in ("churro", "resnet18", "resnet50", "swin_tiny"):
        stem = "blk24_" if model == "churro" else ""
        folder = results / "seed-42" / model
        stored = read_json(folder / (stem + "metrics.json"))
        computed[model] = predictions(folder / (stem + "predictions.npz"), stored, pages, reference)
    for row in selection["blocks"]:
        stem = f"blk{row['block']}_"
        folder = results / "probe"
        stored = read_json(folder / (stem + "metrics.json"))
        score = predictions(folder / (stem + "predictions.npz"), stored, pages, reference)
        assert np.isclose(score["val"]["macro_f1"], row["validation_macro_f1"], atol=1e-8)
    environment = read_json(results / "environment.json")
    for name, expected in environment["reference_files_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    image_count = 0
    for image_path in ROOT.rglob("*.png"):
        with Image.open(image_path) as im:
            im.verify()
        image_count += 1
    links = 0
    for page in ROOT.rglob("*.md"):
        text = re.sub(chr(96)*3 + r".*?" + chr(96)*3, "", page.read_text(encoding="utf-8"), flags=re.S)
        targets = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text)
        targets += re.findall(r"<img[^>]+src=[\"\x27]([^\"\x27]+)", text)
        for target in targets:
            target = target.strip().split(' "')[0].strip("<>")
            if re.match(r"^[a-zA-Z]+:", target) or target.startswith("#"):
                continue
            target = unquote(target.split("#")[0])
            if not target:
                continue
            destination = (page.parent / target).resolve()
            assert destination.exists() or destination == output, (str(page.relative_to(ROOT)), target)
            links += 1
    syntax_count = 0
    for path in ROOT.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        syntax_count += 1
    report = dict(status="verified", seed=42, selected_block=24, checked_heads=32,
                  split_pages={k: len(v) for k, v in pages.items()},
                  checked_png_files=image_count, checked_relative_links=links,
                  checked_python_files=syntax_count, reference_hashes=len(environment["reference_files_sha256"]),
                  scores=computed,
                  limitations=["Saved probabilities checked; no fresh model inference.",
                               "Raw images, heavyweight checkpoints and feature caches are external.",
                               "Historical extra Nuremberg condition grid remains incomplete."])
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optionally save the verification report.")
    args = parser.parse_args()
    verify(args.output.resolve() if args.output else None)
