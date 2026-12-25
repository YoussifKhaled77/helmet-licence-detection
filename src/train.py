"""Transfer-learning training script (YOLO11s, COCO pretrained).

Run:      python src/train.py             # full run: 120 epochs -> helmet_yolo11s
          python src/train.py --smoke     # pipeline check: 5 epochs -> helmet_smoke
Options:  --epochs N   override the epoch count
Writes:   runs/detect/<name>/ (gitignored). Full run additionally copies
          weights to model/best.pt and args.yaml/results.csv/results.png
          plus summary.json to results/train/.
Note:     the smoke run never touches model/best.pt or results/train/.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

from config import (
    BATCH,
    BEST_MODEL_PATH,
    DATA_YAML,
    EPOCHS,
    IMGSZ,
    MODEL,
    MODEL_DIR,
    PATIENCE,
    PROJECT_ROOT,
    RESULTS_DIR,
    SEED,
    WORKERS,
    repo_relative,
)

RUN_PROJECT = PROJECT_ROOT / "runs" / "detect"
SMOKE_NAME = "helmet_smoke"
FULL_NAME = "helmet_yolo11s"
SMOKE_EPOCHS = 5
# Files copied from the run into results/train/ after a full run.
TRAIN_ARTIFACTS = ("args.yaml", "results.csv", "results.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO11s on the helmet dataset. "
                    "Default is the full 120-epoch run; --smoke is a 5-epoch "
                    "pipeline check that never updates model/best.pt."
    )
    parser.add_argument("--smoke", action="store_true",
                        help=f"{SMOKE_EPOCHS}-epoch check into runs/detect/{SMOKE_NAME} "
                             "(no copies to model/ or results/train/)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override epoch count (default: 5 with --smoke, "
                             f"{EPOCHS} for the full run)")
    return parser.parse_args()


def to_float(value: object) -> object:
    """Convert numpy/other scalars to plain float for JSON; keep the rest."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def csv_row_metrics(run_dir: Path, row: int = -1) -> dict:
    """Metrics/* columns of one results.csv row (default: the last row)."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return {}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    return {k.strip(): to_float(v) for k, v in rows[row].items()
            if k.strip().startswith("metrics/")}


def completed_epochs(run_dir: Path, requested: int) -> int:
    """Actual epoch count = rows in results.csv (early stopping may cut it short)."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return requested
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = sum(1 for _ in csv.DictReader(fh))
    return rows if rows else requested


def final_train_loss(run_dir: Path) -> float | None:
    """Sum of the last row's train/* losses from results.csv, if present."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return None
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    losses = []
    for key, value in rows[-1].items():
        if key.strip().startswith("train/") and value not in ("", None):
            try:
                losses.append(float(value))
            except ValueError:
                continue
    return round(sum(losses), 4) if losses else None


def print_last_results(run_dir: Path, lines: int = 3) -> None:
    """Print the last few result rows (keeps console output small)."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows[-lines:]:
        cells = []
        for key, value in row.items():
            key = key.strip()
            if key in ("epoch", "time") or key.startswith(("train/", "metrics/")):
                cells.append(f"{key}={float(value):.4g}" if value else f"{key}=?")
        print("  " + "  ".join(cells))


def publish_full_run(run_dir: Path, epochs: int, duration_min: float, trainer) -> None:
    """Copy artifacts of a successful full run into model/ and results/train/."""
    # 1) best weights
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "weights" / "best.pt", BEST_MODEL_PATH)

    # 2) training artifacts
    train_out = RESULTS_DIR / "train"
    train_out.mkdir(parents=True, exist_ok=True)
    for filename in TRAIN_ARTIFACTS:
        src = run_dir / filename
        if src.exists():
            shutil.copy2(src, train_out / filename)

    # args.yaml from ultralytics embeds absolute paths; strip this machine's
    # root prefix so the stored copy stays portable (training args unchanged)
    args_copy = train_out / "args.yaml"
    if args_copy.exists():
        text = args_copy.read_text(encoding="utf-8")
        args_copy.write_text(
            text.replace(str(PROJECT_ROOT) + "\\", "").replace(str(PROJECT_ROOT) + "/", ""),
            encoding="utf-8",
        )

    # 3) machine-readable summary (metrics keys vary between versions -> dump all)
    metrics = {k: to_float(v) for k, v in (getattr(trainer, "metrics", None) or {}).items()}
    if not metrics:
        # trainer.metrics can be empty after the final best.pt validation -> use results.csv
        metrics = csv_row_metrics(run_dir, row=-1)
    summary = {
        "run_dir": repo_relative(run_dir),
        "best_pt": repo_relative(BEST_MODEL_PATH),
        "epochs_completed": completed_epochs(run_dir, epochs),  # actual rows, not requested
        "duration_min": round(duration_min, 2),
        "final_train_loss": final_train_loss(run_dir),
        "metrics": metrics,
    }
    (train_out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    epochs = args.epochs if args.epochs is not None else (SMOKE_EPOCHS if args.smoke else EPOCHS)
    name = SMOKE_NAME if args.smoke else FULL_NAME

    print(f"train: model={MODEL} epochs={epochs} imgsz={IMGSZ} batch={BATCH} "
          f"seed={SEED} workers={WORKERS} name={name}")
    print(f"  data: {DATA_YAML}")

    # Imported late so `--help` stays instant.
    from ultralytics import YOLO

    started = time.time()
    trainer = YOLO(MODEL).train(
        data=str(DATA_YAML),          # absolute path string, verified by data_check
        imgsz=IMGSZ,
        batch=BATCH,
        epochs=epochs,
        patience=PATIENCE,
        seed=SEED,
        workers=WORKERS,
        cache=False,
        amp=True,
        val=True,
        plots=True,
        save=True,
        project=str(RUN_PROJECT),
        name=name,
        exist_ok=False,               # never clobber an earlier run
        optimizer="auto",
    )
    duration_min = (time.time() - started) / 60
    run_dir = Path(trainer.save_dir)

    print(f"done in {duration_min:.1f} min -> {run_dir}")
    print("last results:")
    print_last_results(run_dir)

    if args.smoke:
        print(f"smoke OK: {run_dir / 'weights' / 'best.pt'} "
              f"exists={(run_dir / 'weights' / 'best.pt').exists()} "
              f"(model/best.pt untouched)")
        return 0

    publish_full_run(run_dir, epochs, duration_min, trainer)
    print(f"published: {BEST_MODEL_PATH} + {RESULTS_DIR / 'train'} "
          f"(args.yaml, results.csv, results.png, summary.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
