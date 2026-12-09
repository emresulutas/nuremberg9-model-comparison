"""Prepare MarVen's labeled lines using the Nuremberg page split and polygon crop."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.runinfo import provenance  # noqa: E402
from src.data.nuremberg import parse_page  # noqa: E402
from src.data.nuremberg_lines import crop_line  # noqa: E402
from src.data.nuremberg_split import FRACTIONS, band_shortcut_baseline, make_split, summarise  # noqa: E402

MANUSCRIPT = "Ms_Cl_IV_035"
SCRIBE_NAMES = ("Writer A", "Writer B")
SCRIBES = (1, 2)
SPLITS = tuple(FRACTIONS)
SEED = 42
SOURCE_ID = re.compile(rf"({MANUSCRIPT}_[0-9]{{3}})_([0-9]+)")
FIELDS = ("image", "page_id", "line_id", "label", "text", "rgb_image", "source_image",
          "source_line", "xml_line_id", "crop_method")


@dataclass(frozen=True)
class ReleasedLine:
    page_id: str
    ordinal: int
    label: int
    path: Path
    text: str


def released_lines(data_root: Path) -> dict[str, list[ReleasedLine]]:
    pages = defaultdict(list)
    identities: set[tuple[str, int]] = set()
    for label in range(len(SCRIBES)):
        line_dir = data_root / f"LineLevelDataset/Style{label}/lines"
        paths = sorted(line_dir.glob("*.png"))
        if not paths:
            raise FileNotFoundError(f"No released lines in {line_dir}")
        for path in paths:
            match = SOURCE_ID.fullmatch(path.stem)
            if not match:
                raise ValueError(f"Unexpected MarVen line name: {path.name}")
            page_id, ordinal = match[1], int(match[2])
            if (page_id, ordinal) in identities:
                raise ValueError(f"Duplicate MarVen line identity: {path.stem}")
            identities.add((page_id, ordinal))
            text = path.with_suffix(".txt").read_text(encoding="utf-8-sig").strip()
            if not text:
                raise ValueError(f"Empty released line transcription: {path.stem}")
            pages[page_id].append(ReleasedLine(page_id, ordinal, label, path, text))
    return {
        page_id: sorted(lines, key=lambda line: line.ordinal)
        for page_id, lines in sorted(pages.items())
    }


def split_pages(pages: dict[str, list[ReleasedLine]]) -> dict:
    rows = [
        {"page_id": page_id, "band": MANUSCRIPT, "counts": dict(Counter(line.label + 1 for line in lines))}
        for page_id, lines in pages.items()
    ]
    splits = {name: sorted(ids) for name, ids in make_split(rows, SCRIBES, seed=SEED).items()}
    assigned = [page_id for ids in splits.values() for page_id in ids]
    if len(assigned) != len(pages) or set(assigned) != set(pages):
        raise ValueError("The page partition is not disjoint and exhaustive")
    summary = summarise(rows, splits, SCRIBES)
    if any(not cell["lines"] for split in summary.values() for cell in split.values()):
        raise ValueError("Each split must contain both writers")
    return {
        "version": "marven-style0-style1",
        "mode": "fresh",
        "scribes": SCRIBES,
        "writer_names": SCRIBE_NAMES,
        "seed": SEED,
        "fractions": FRACTIONS,
        "splits": splits,
        "summary": summary,
        "band_shortcut_baseline": band_shortcut_baseline(rows, splits, SCRIBES),
    }


def normalize_join_text(text: str) -> str:
    """Compare release texts while keeping the original TXT for word segmentation."""
    normalized = unicodedata.normalize("NFKC", text).strip().removeprefix("1|")
    return " ".join(normalized.split())


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_cache(data_root: Path, cache_dir: Path) -> dict:
    if cache_dir.exists():
        raise FileExistsError(f"Cache already exists: {cache_dir}. Use a new --cache-dir to rebuild.")
    pages = released_lines(data_root)
    split = split_pages(pages)
    line_counts = {name: sum(len(pages[pid]) for pid in split["splits"][name]) for name in SPLITS}
    text_differences: list[str] = []
    fallback_lines: list[str] = []
    source_pages_by_hash: dict[str, str] = {}
    source_hash = hashlib.sha256()

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".marven-lines-", dir=cache_dir.parent) as temp:
        staging = Path(temp) / "lines"
        staging.mkdir()
        (staging / "train_rgb").mkdir()
        for name in SPLITS:
            (staging / name).mkdir()
            index = 0
            with (staging / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                for page_id in split["splits"][name]:
                    xml = data_root / "DatiPAGEXML" / f"{page_id}.xml"
                    page = parse_page(xml)
                    if Path(page.image_name).name != page.image_name or Path(page.image_name).stem != page_id:
                        raise ValueError(f"PAGE XML image name does not match {page_id}")
                    image_path = data_root / "Dataset" / page.image_name
                    image_digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                    if image_digest in source_pages_by_hash:
                        other_page = source_pages_by_hash[image_digest]
                        raise ValueError(f"Identical source pages: {page_id}, {other_page}")
                    source_pages_by_hash[image_digest] = page_id
                    source_hash.update(image_digest.encode())
                    source_hash.update(xml.read_bytes())
                    xml_lines = {line.line_id: line for line in page.lines}
                    if len(xml_lines) != len(page.lines):
                        raise ValueError(f"Duplicate PAGE XML line IDs on {page_id}")
                    with Image.open(image_path) as page_image:
                        if page_image.size != (page.width, page.height):
                            raise ValueError(f"PAGE XML image dimensions differ on {page_id}")
                        page_image.load()
                        for item in pages[page_id]:
                            xml_id = f"r{item.ordinal + 1}_l1"
                            if xml_id not in xml_lines:
                                raise ValueError(f"Cannot join {item.path.stem} to PAGE line {xml_id}")
                            line = xml_lines[xml_id]
                            if normalize_join_text(line.text) != normalize_join_text(item.text):
                                text_differences.append(item.path.stem)
                            left, top, right, bottom = line.bbox
                            if not (0 <= left <= right <= page.width and 0 <= top <= bottom <= page.height):
                                raise ValueError(f"PAGE polygon is outside {page_id} for {xml_id}")
                            if len(line.polygon) < 3 or left == right or top == bottom:
                                with Image.open(item.path) as released:
                                    crop = released.convert("RGB")
                                method = "released_line_crop"
                                fallback_lines.append(item.path.stem)
                                source_hash.update(item.path.read_bytes())
                            else:
                                crop = crop_line(page_image, line.polygon)
                                method = "page_polygon"
                            image = f"{name}/{index:05d}.png"
                            rgb = f"train_rgb/{index:05d}.png" if name == "train" else ""
                            crop.convert("L").save(staging / image)
                            if rgb:
                                crop.save(staging / rgb)
                            record = (image, page_id, item.path.stem, item.label, item.text, rgb,
                                      image_path.relative_to(data_root).as_posix(),
                                      item.path.relative_to(data_root).as_posix(), xml_id, method)
                            writer.writerow(record)
                            source_hash.update(json.dumps(record[1:5], ensure_ascii=False).encode("utf-8"))
                            index += 1
            if index != line_counts[name]:
                raise ValueError(f"Unexpected number of prepared {name} rows: {index}")

        write_json(staging / "split.json", split)
        counts = Counter(line.label for rows in pages.values() for line in rows)
        mixed = [pid for pid, rows in pages.items() if len({line.label for line in rows}) > 1]
        config = {
            "data_root": str(data_root.resolve()),
            "seed": SEED,
            "fractions": FRACTIONS,
            "crop_padding": 4,
            "crop_mask": "paper_color_median",
            "crop_mode": "grayscale",
            "split_strategy": "src.data.nuremberg_split.make_split",
            "class_mapping": {"Style0": 0, "Style1": 1},
        }
        metadata = {
            "scribes": SCRIBES,
            "writer_names": SCRIBE_NAMES,
            "line_counts": line_counts,
            "page_counts": {name: len(split["splits"][name]) for name in SPLITS},
            "source_line_counts": {SCRIBE_NAMES[label]: counts[label] for label in range(len(SCRIBES))},
            "source_page_count": len(pages),
            "mixed_writer_pages": mixed,
            "split_json": "split.json",
            "split_sha256": hashlib.sha256((staging / "split.json").read_bytes()).hexdigest(),
            "source_snapshot_sha256": source_hash.hexdigest(),
            "text_source": "released Style0/Style1 same-stem TXT",
            "txt_xml_text_differences": sorted(text_differences),
            "polygon_crop_count": sum(line_counts.values()) - len(fallback_lines),
            "publisher_crop_fallback": sorted(fallback_lines),
            "provenance": provenance(config, ROOT),
        }
        write_json(staging / "metadata.json", metadata)
        staging.rename(cache_dir)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/marven")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache/marven-lines")
    args = parser.parse_args()
    try:
        metadata = prepare_cache(args.data_root, args.cache_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not prepare MarVen: {error}\n")
    print(f"Prepared {metadata['line_counts']} lines and {metadata['page_counts']} pages in {args.cache_dir}")
    print(f"Released crop fallback: {metadata['publisher_crop_fallback']}")


if __name__ == "__main__":
    main()
