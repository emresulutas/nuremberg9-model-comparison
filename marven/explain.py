"""Replay MarVen fits and render Grad-CAM and attention on shared test lines."""

from __future__ import annotations

import argparse
import hashlib
import os
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from report import (
    MODELS, SCRIBES, WRITERS, depth_selection, fit_paths, load_partitions,
    plt, publication_selection, read_json, save, write_json, write_readme,
)
from compare import load_predictions  # noqa: E402

DISPLAY = {"gradcam": ("Grad-CAM", "inferno"), "attention": ("Self-attention", "viridis")}
PANEL = "line_explanations.png"


def project_map(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a finite two-dimensional explanation map")
    if values.shape == size[::-1]:
        return values.astype(np.float32, copy=False)
    return np.asarray(Image.fromarray(values.astype(np.float32)).resize(size, Image.Resampling.BILINEAR))


def input_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def received_attention(qk, boundaries):
    """Aggregate received attention within the segments used by the actual block."""
    import torch

    from src.models.churro_explain import attention_received

    if len(qk) != 2:
        raise ValueError("Expected rotary-embedded query and key tensors")
    query, key = [tensor.squeeze(0) if tensor.ndim == 4 else tensor for tensor in qk]
    segments = list(dict.fromkeys(boundaries))
    count = len(query)
    if count != len(key) or not segments or segments[0] != 0 or segments[-1] != count:
        raise ValueError("Attention segments do not match the token sequence")
    if any(start >= stop for start, stop in zip(segments, segments[1:])):
        raise ValueError("Attention segments must be ordered")
    return torch.cat([
        attention_received([query[start:stop], key[start:stop]]) * ((stop - start) / count)
        for start, stop in zip(segments, segments[1:])
    ])


class ChurroExplainer:
    def __init__(self, checkpoint: Path, predictions: Path, block: int, device: str):
        import torch

        from src.models.churro_encoder import ChurroEncoder
        from src.models.churro_explain import load_head

        self.encoder = ChurroEncoder(device=device, dtype=torch.float32)
        self.encoder.visual.requires_grad_(False)
        self.block = block
        self.head = load_head(checkpoint, device)
        self.rows, self.labels, self.probabilities = load_predictions(predictions, len(SCRIBES))

    def explain(self, image: Image.Image, row):
        import torch

        from src.models import churro_explain

        key = row.page_id, row.line_id
        index = self.rows[key]
        if self.labels[index] != row.label:
            raise ValueError(f"{key}: incorrect CHURRO test label")
        probability = self.probabilities[index]
        target = int(probability.argmax())
        encoder = self.encoder
        args = encoder.processor(images=[image.convert("RGB")], size=encoder.size, return_tensors="pt")
        pixels = args["pixel_values"].to(encoder.device, encoder.dtype)
        grid = args["image_grid_thw"].to(encoder.device)

        block = encoder.visual.blocks[self.block - 1]
        boundaries = []

        def capture_segments(_module, _args, kwargs):
            boundaries.extend(kwargs["cu_seqlens"].tolist())

        cam_index, feature_index = churro_explain.CAM_BLOCK, churro_explain.FEAT_BLOCK
        try:
            churro_explain.CAM_BLOCK = min(7, self.block - 1)
            churro_explain.FEAT_BLOCK = self.block - 1
            with block.register_forward_pre_hook(capture_segments, with_kwargs=True), torch.enable_grad():
                state = churro_explain.trace(encoder.visual, pixels, grid)
                features = (state["T"].mean(0) - self.head["mean"]) / self.head["std"]
                logits = self.head["W"] @ features + self.head["b"]
                activation = state["A"]
                gradient, = torch.autograd.grad(logits[target], activation)
                cam = torch.relu((activation.detach() * gradient.mean(0)).sum(1))
        finally:
            churro_explain.CAM_BLOCK, churro_explain.FEAT_BLOCK = cam_index, feature_index

        rerun = int(logits.detach().argmax())
        if rerun != target:
            warnings.warn(f"CHURRO float32 tracing for {key} predicted {WRITERS[rerun]}. "
                          f"Grad-CAM targets the saved prediction {WRITERS[target]}.",
                          RuntimeWarning, stacklevel=2)
        attention = received_attention(state["qk"], boundaries)
        return probability, {
            name: churro_explain.to_grid(values, state["window_index"], state["h"], state["w"])
            for name, values in (("gradcam", cam), ("attention", attention))
        }


def replay_model(name, paths, block, device, rows, images):
    if name == "churro":
        explainer = ChurroExplainer(paths[2], paths[1], block, device)
    else:
        import explain_baseline
        import train_baseline

        # Set the class order in this process only. The same checkpoint reader and
        # explanation implementation also run unmodified for Nuremberg-9.
        explain_baseline.SCRIBES = train_baseline.SCRIBES = SCRIBES
        explainer = explain_baseline.BaselineExplainer(paths[2], device)
        if explainer.model_name != name:
            raise ValueError(f"{paths[2]}: expected {name}, got {explainer.model_name}")
    print(f"Explaining {len(rows)} test lines with {MODELS[name]}", flush=True)
    return [
        (probability, {key: project_map(value, image.size) for key, value in maps.items()})
        for row, image in zip(rows, images, strict=True)
        for probability, maps in [explainer.explain(image, row)]
    ]


def draw_panel(path: Path, samples: list, block: int, dpi: int) -> None:
    panels = [(None, None)]
    for method in DISPLAY:
        panels.extend((model, method) for model, (_, maps) in samples[0][2].items() if method in maps)

    label_width, crop_width, prediction_width = 1.53, 4.65, 0.79
    largest_aspect = max(image.height / image.width for _, image, _ in samples)
    strip_height = np.clip(crop_width * largest_aspect, 0.31, 0.67 if len(samples) > 1 else 0.91)
    widths = [min(crop_width, strip_height * image.width / image.height) for _, image, _ in samples]
    width = max(6.7, label_width + sum(widths) + prediction_width * len(samples))
    row_gap, header, footer = 0.095, 0.82, 0.55
    height = header + len(panels) * (strip_height + row_gap) - row_gap + footer
    fig = plt.figure(figsize=(width, height), facecolor="white")
    fig.text(0.10 / width, 1 - 0.18 / height, "MarVen · Test-line explanations",
             fontsize=12, weight="bold", va="top")

    left = label_width
    for column, ((row, image, results), displayed_width) in enumerate(zip(samples, widths, strict=True)):
        x = left / width
        fig.text(x, 1 - .63 / height, f"True writer · {WRITERS[row.label]}", fontsize=9, weight="bold", va="center")
        for index, (model, method) in enumerate(panels):
            y = 1 - (header + index * (strip_height + row_gap) + strip_height) / height
            center = y + strip_height / 2 / height
            ax = fig.add_axes((x, y, displayed_width / width, strip_height / height), anchor="W")
            ax.axis("off")
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            label = "Original"
            if model is not None:
                method_name, cmap = DISPLAY[method]
                label = f"{MODELS[model]}\n{method_name}"
                probability, maps = results[model]
                values = maps[method]
                if method == "attention":
                    values = values - values.min()
                scale = max(float(values.max()), 1e-12)
                ax.imshow(values, cmap=cmap, vmin=0, vmax=scale, alpha=np.clip(values / scale, 0, 1) * 0.68)
                if method == "gradcam":
                    fig.text(x + (displayed_width + .08) / width, center, WRITERS[int(probability.argmax())],
                             fontsize=8, va="center")
            if column == 0:
                fig.text(.10 / width, center, label, fontsize=8, va="center")
        left += displayed_width + prediction_width
    bottom = "Grad-CAM targets the saved predicted writer. Colors are normalized per map."
    if any(model == "churro" for model, _ in panels):
        bottom += f"\nCHURRO uses block {min(8, block)} for Grad-CAM and block {block} for self-attention."
    fig.text(.10 / width, .29 / height, bottom, fontsize=7.5, color="#454545", va="center")
    fig.savefig(path, facecolor="white", dpi=dpi)
    plt.close(fig)


def publication_pair(rows, images) -> tuple[int, int]:
    # Match the Nuremberg gallery rule for the second writer.
    aspects = [np.log(image.width / image.height) for image in images]
    first = 0
    second = min((i for i, row in enumerate(rows) if row.label != rows[first].label),
                 key=lambda i: abs(aspects[i] - aspects[first]))
    return first, second


def publish_gallery(out: Path, rows, images, results, block: int, inputs: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".marven-explanations-", dir=out.parent) as tmp:
        staging = Path(tmp) / "gallery"
        staging.mkdir()
        samples = list(zip(rows, images, results, strict=True))
        catalog = []
        for index, (row, image, result) in enumerate(samples, 1):
            stem = f"{index:02d}-writer-{'ab'[row.label]}"
            arrays = {f"{name}_{method}": values
                      for name, (_, maps) in result.items() for method, values in maps.items()}
            np.savez_compressed(staging / f"{stem}.npz", image=np.asarray(image), **arrays)
            draw_panel(staging / f"{stem}.png", [(row, image, result)], block, dpi=180)
            catalog.append({
                "page_id": row.page_id, "line_id": row.line_id, "writer": WRITERS[row.label],
                "figure": f"{stem}.png", "maps": f"{stem}.npz",
                "probabilities": {name: prob.tolist() for name, (prob, _) in result.items()},
            })
        pair = publication_pair(rows, images)
        examples = [samples[index] for index in pair]
        draw_panel(staging / PANEL, examples, block, dpi=300)
        for name in MODELS:
            folder = staging / name
            folder.mkdir()
            draw_panel(folder / PANEL, [(row, image, {name: result[name]}) for row, image, result in examples],
                       block, dpi=300)
        write_json(staging / "catalog.json", {
            "inputs": inputs, "writers": WRITERS, "churro_block": block, "selection_seed": 42,
            "publication_examples": [catalog[i] for i in pair], "lines": catalog,
        })
        write_readme(staging / "README.md", "MarVen explanations on unseen test pages", [
            f"The same {len(rows)} lines were sampled by writer with seed 42. The joint panel shows "
            "one line per writer. Grad-CAM targets each model's saved class and self-attention is class-independent. "
            "The maps are rescaled individually and the raw projected values are available in the catalog.",
        ], [("Combined publication panel", PANEL), ("Line and map catalog", "catalog.json"),
            *((label, f"{name}/{PANEL}") for name, label in MODELS.items())])
        staging.rename(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device.startswith("cuda"):
        physical_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if any(device not in ("1", "2", "3") for device in physical_devices):
            parser.error("Provide BoXX GPU IDs 1, 2 or 3 in CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    block = depth_selection(args.run_dir)["block"]
    files = {name: fit_paths(args.run_dir, name, block) for name in MODELS}
    selection = publication_selection(args.cache_dir, files["churro"][1])
    cache_rows = {(row.page_id, row.line_id): row for row in load_partitions(args.cache_dir)["test"]}
    rows = [cache_rows[item["page_id"], item["line_id"]] for item in selection]
    if any(row.label != item["label"] for row, item in zip(rows, selection, strict=True)):
        parser.error("The line selection does not match the test cache")
    images = []
    for row in rows:
        with Image.open(row.image_path) as image:
            images.append(image.convert("L"))
    inputs = {
        "fits": {name: [input_digest(path) for path in paths[1:]] for name, paths in files.items()},
        "images": [input_digest(row.image_path) for row in rows],
        "selection": selection,
    }
    out = args.out / "05-explanations"
    if out.exists():
        catalog = read_json(out / "catalog.json")
        product_paths = [out / PANEL, *(out / name / PANEL for name in MODELS)]
        for item in catalog["lines"]:
            product_paths.extend([out / item["figure"], out / item["maps"]])
        if catalog["inputs"] != inputs or catalog["churro_block"] != block or not all(
            path.is_file() and path.stat().st_size for path in product_paths
        ):
            parser.error(f"Existing gallery differs from the requested fits, selected lines or block: {out}")
        print(f"Reused the verified explanation gallery in {out}")
        return
    by_model = {name: replay_model(name, paths, block, args.device, rows, images) for name, paths in files.items()}
    results = [dict(zip(MODELS, group, strict=True)) for group in zip(*by_model.values(), strict=True)]
    publish_gallery(out, rows, images, results, block, inputs)
    print(f"Published {len(rows)} shared explanation figures in {out}")


if __name__ == "__main__":
    main()
