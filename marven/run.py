"""Run MarVen's seed-42 comparison on BoXX, one training process per available GPU."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import IO

ROOT = Path(__file__).resolve().parents[1]
GPUS = (1, 2, 3)
MODELS = ("resnet18", "resnet50", "swin_tiny")


@dataclass(frozen=True)
class Stage:
    name: str
    script: str
    arguments: tuple[str, ...]
    outputs: tuple[Path, ...]
    requires: tuple[str, ...] = ()
    gpu: bool = False


@dataclass
class Running:
    process: subprocess.Popen
    log: IO
    gpu: int | None
    start: float
    started_at: str
    command: list[str]


def build_plan(data: Path, cache: Path, runs: Path, report: Path) -> list[Stage]:
    features = runs / "features"
    common = ("--cache-dir", str(cache), "--run-dir", str(runs), "--out", str(report))
    stages = [
        Stage("prepare", "data.py", ("--data-root", str(data), "--cache-dir", str(cache)),
              tuple(cache / name for name in ("metadata.json", "train.csv", "val.csv", "test.csv"))),
        Stage("data-report", "report.py", ("data", *common), (report / "00-data",), ("prepare",)),
        Stage("extract", "probe.py", ("extract", "--cache-dir", str(cache), "--out", str(features)),
              tuple(features / name for name in ("extract_info.json", "train.npz", "val.npz", "test.npz")),
              ("prepare",), gpu=True),
        Stage("probe", "probe.py", ("fit", "--features", str(features), "--run-dir", str(runs)),
              (runs / "selection.json",), ("extract",)),
        Stage("depth-report", "report.py", ("depth", *common), (report / "00-blocks",), ("probe",)),
    ]
    for model in MODELS:
        fit = runs / "seed-42" / model
        stages.append(Stage(
            model, "baseline.py",
            ("--model", model, "--cache-dir", str(cache), "--out", str(fit),
             "--input-view", "whole_line", "--device", "cuda", "--seed", "42"),
            tuple(fit / file for file in ("metrics.json", "predictions.npz", "best.pt")),
            ("prepare",), gpu=True,
        ))
    stages.extend([
        Stage("explanations", "explain.py", (*common, "--device", "cuda"),
              (report / "05-explanations/catalog.json",), ("probe", *MODELS), gpu=True),
        Stage("report", "report.py", ("final", *common),
              (report / "02-model-comparison/final-result.png", report / "coverage.json"),
              ("data-report", "depth-report", "probe", *MODELS)),
        Stage("timing", "timing.py", ("--run-dir", str(runs), "--out", str(report / "training-time.png")),
              (report / "training-time.png",), ("probe", "report", *MODELS)),
        Stage("verify", "verify.py", common, (runs / "verification.json",),
              ("report", "explanations", "timing")),
    ])
    return stages


def write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_gpu_memory(ids: tuple[int, ...]) -> dict[int, int]:
    if not ids:
        return {}
    result = subprocess.run(
        ["nvidia-smi", "--id=" + ",".join(map(str, ids)),
         "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    return dict(tuple(map(int, row.split(","))) for row in result.stdout.strip().splitlines())


def outputs_present(stage: Stage) -> bool:
    return all((path.is_file() and path.stat().st_size > 0) or
               (path.is_dir() and any(path.iterdir())) for path in stage.outputs)


def start(stage: Stage, gpu: int | None, runs: Path) -> Running:
    command = [sys.executable, "-B", str(ROOT / "marven" / stage.script), *stage.arguments]
    if "@block@" in command:
        choice = json.loads((runs / "selection.json").read_text(encoding="utf-8"))
        command = [str(choice["block"]) if value == "@block@" else value for value in command]
    env = os.environ | {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu),
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
    }
    if "HF_HOME" not in env and Path("/HDD2/esulutas/hf_cache").is_dir():
        env["HF_HOME"] = "/HDD2/esulutas/hf_cache"
    log = (runs / "logs" / f"{stage.name}.log").open("a", encoding="utf-8")
    started_at = datetime.now(timezone.utc).isoformat()
    log.write(f"\n{started_at} {stage.name} · {'CPU' if gpu is None else f'GPU {gpu}'}\n")
    log.flush()
    began = time.perf_counter()
    try:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    except BaseException:
        log.close()
        raise
    print(f"Started {stage.name} on {'CPU' if gpu is None else f'GPU {gpu}'}", flush=True)
    return Running(process, log, gpu, began, started_at, command)


def record_environment(runs: Path) -> None:
    packages = ("torch", "torchvision", "timm", "transformers", "safetensors", "huggingface_hub", "pillow",
                "numpy", "scipy", "scikit-learn", "matplotlib", "seaborn", "albumentations",
                "opencv-python-headless", "defusedxml")
    installed = {}
    for name in packages:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = None
    references = (
        "src/models/churro_encoder.py", "src/models/churro_explain.py", "src/data/augment.py",
        "src/data/nuremberg_split.py", "src/data/nuremberg_lines.py", "src/data/nuremberg_words.py",
        "nuremberg-9/experiments/01_balanced_probe/train_probe.py",
        "nuremberg-7/experiments/01_churro_probe/train_probe.py",
        "nuremberg-9/experiments/05_model_comparison/train_baseline.py",
        "nuremberg-9/experiments/05_model_comparison/whole_line.py",
        "nuremberg-9/experiments/05_model_comparison/compare.py",
    )
    current = {
        "seed": 42, "python": sys.version, "packages": installed, "per_process_cpu_threads": 2,
        "reference_files_sha256": {file: sha256(ROOT / file) for file in references},
    }
    path = runs / "environment.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != current:
        raise ValueError(f"Reference code or environment differs from {path}. Use a fresh --run-dir.")
    write_json(path, current)


def run(plan: list[Stage], ids: tuple[int, ...], runs: Path) -> int:
    timing_dir = runs / "timing"
    done, failed = set(), set()
    active: dict[str, Running] = {}
    pending = {stage.name: stage for stage in plan}

    for stage in plan:
        marker = timing_dir / f"{stage.name}.json"
        previous = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
        if outputs_present(stage) and (previous.get("status") == "completed" or stage.name == "prepare"):
            pending.pop(stage.name)
            done.add(stage.name)

    last_status = None
    while True:
        for name, child in list(active.items()):
            code = child.process.poll()
            if code is None:
                continue
            child.log.close()
            stage = pending.pop(name)
            del active[name]
            success = code == 0 and outputs_present(stage)
            elapsed = time.perf_counter() - child.start
            info = {
                "stage": name, "seed": 42, "started_utc": child.started_at, "elapsed_seconds": elapsed,
                "gpu_ids": [] if child.gpu is None else [child.gpu], "command": child.command,
                "status": "completed" if success else "failed", "returncode": code,
            }
            write_json(timing_dir / f"{name}.json", info)
            (done if success else failed).add(name)
            print(f"{info['status'].capitalize()} {name} in {elapsed:.1f} s", flush=True)

        for name in list(pending):
            if name in active:
                continue
            if set(pending[name].requires) & failed:
                failed.add(name)
                pending.pop(name)

        ready = [stage for stage in pending.values() if stage.name not in active and set(stage.requires) <= done]
        cpu_slots = 2 - sum(task.gpu is None for task in active.values())
        free = []
        if any(stage.gpu for stage in ready):
            occupied = {task.gpu for task in active.values()}
            idle_candidates = tuple(gpu for gpu in ids if gpu not in occupied)
            memory = get_gpu_memory(idle_candidates)
            free = [gpu for gpu in idle_candidates if memory.get(gpu, 256) < 256]

        for stage in ready:
            if stage.gpu and free:
                active[stage.name] = start(stage, free.pop(0), runs)
            if not stage.gpu and cpu_slots > 0:
                active[stage.name] = start(stage, None, runs)
                cpu_slots -= 1

        snapshot = {
            "completed": sorted(done), "failed_or_blocked": sorted(failed),
            "running": {name: {"gpu": child.gpu, "started_utc": child.started_at} for name, child in active.items()},
            "waiting": list(name for name in pending if name not in active),
            "allowed_gpus": list(ids), "seed": 42,
        }
        if snapshot != last_status:
            write_json(runs / "status.json", snapshot)
            last_status = snapshot
        if not pending:
            return bool(failed)
        time.sleep(2 if active else 15)


if __name__ == "__main__":
    import fcntl

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-root", type=Path, default=ROOT / "datasets/marven")
    cli.add_argument("--cache-dir", type=Path, default=ROOT / "cache/marven-lines")
    cli.add_argument("--run-dir", type=Path, default=ROOT / "cache/marven-paper")
    cli.add_argument("--out", type=Path, default=ROOT / "marven/report")
    cli.add_argument("--gpus", type=int, nargs="+", choices=GPUS, default=list(GPUS))
    cli.add_argument("--target", nargs="+", help="Run only these named stages and their prerequisites")
    cli.add_argument("--list", action="store_true", help="Show the stage order and exit")
    args = cli.parse_args()
    run_dir = args.run_dir.resolve()
    stages = build_plan(args.data_root.resolve(), args.cache_dir.resolve(), run_dir, args.out.resolve())
    if args.list:
        for stage in stages:
            print(stage.name, "GPU" if stage.gpu else "CPU", ", ".join(stage.requires))
        sys.exit(0)
    if args.target:
        by_name = {stage.name: stage for stage in stages}
        wanted = set(args.target)
        if not wanted <= by_name.keys():
            cli.error(f"Unknown stages: {sorted(wanted - by_name.keys())}")
        for stage in reversed(stages):
            if stage.name in wanted:
                wanted.update(stage.requires)
        stages = [stage for stage in stages if stage.name in wanted]
    for name in ("logs", "timing"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    with (run_dir / ".run.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"A MarVen pipeline is already running in {run_dir}")
        record_environment(run_dir)
        sys.exit(run(stages, tuple(dict.fromkeys(args.gpus)), run_dir))
