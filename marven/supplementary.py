"""Check the required original-line report artifacts."""
import json


def complete(cache, runs, out):
    families = [
        "00-data/split-table.png",
        "00-data/counts_draws_weights.png",
        "00-blocks/block-comparison.png",
        "02-model-comparison/final-result.png",
        "02-model-comparison/line-model-error-overlap.png",
        "03-resnet18-vs-churro/which-model-was-correct.png",
    ]
    for model in ("resnet18", "resnet50", "swin_tiny", "churro"):
        families.extend(
            f"01-models/{model}/{name}.png"
            for name in ("training-curves", "test-confusion-matrix", "test-recall",
                         "line-scores-by-writer", "common-line-errors", "line-confidence-and-pages")
        )
    checklist = [{"artifact": path, "present": (out / path).is_file()} for path in families]
    (out / "coverage.json").write_text(json.dumps({
        "seed": 42, "input_view": "original_whole_line", "requirements": checklist,
        "protocol_notes": ["All MarVen test pages are unseen.",
                           "CHURRO compares all 32 frozen blocks using separate classifiers."],
    }, indent=2) + "\n", encoding="utf-8")
    missing = [row["artifact"] for row in checklist if not row["present"]]
    if missing:
        raise ValueError(f"Missing original-line report outputs: {missing}")
