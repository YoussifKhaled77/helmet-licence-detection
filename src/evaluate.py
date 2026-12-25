"""Evaluation: valid/test/clean-test metrics, plots, confidence sweep.

Run:      python src/evaluate.py
Writes:   results/metrics.json, results/plots/*, data/test_clean/** (derived)
Reads:    model/best.pt and data/dataset/** (raw data is never edited)
Exit:     0 when all evaluations and the sweep complete.
Note:     reruns are safe: new run dirs are auto-incremented by ultralytics
          (exist_ok=False) and data/test_clean is rebuilt from raw data.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import (
    CLASS_NAMES,
    DATA_YAML,
    DATASET_DIR,
    IMGSZ,
    PROJECT_ROOT,
    RESULTS_DIR,
    repo_relative,
)
from data_check import base_stem

MODEL_PATH = PROJECT_ROOT / "model" / "best.pt"
RUN_PROJECT = PROJECT_ROOT / "runs" / "detect"
PLOTS_DIR = RESULTS_DIR / "plots"
CLEAN_DIR = PROJECT_ROOT / "data" / "test_clean"
CLEAN_YAML = CLEAN_DIR / "data.yaml"

# Evaluation protocol (docs/plan.md): near-complete prediction set -> honest AP.
EVAL_CONF = 0.001
EVAL_IOU = 0.7
# Demo-threshold sweep on valid (docs/plan.md).
SWEEP_CONFS = (0.25, 0.30, 0.35, 0.45, 0.50)
# Safety band: a missed no-helmet rider costs more than a false alarm, so we
# accept a conf from this band when its F1 is within F1_MARGIN of the sweep best.
DEMO_CANDIDATES = (0.30, 0.35)
F1_MARGIN = 0.02


def r4(value: object) -> float:
    """Plain float rounded to 4 decimals; non-finite -> 0.0 (JSON-safe)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(v, 4) if math.isfinite(v) else 0.0


def f1_of(p: float, r: float) -> float:
    return 2.0 * p * r / (p + r) if (p + r) else 0.0


def build_clean_test() -> tuple[list[str], list[str]]:
    """Rebuild data/test_clean: test files whose base stem is not in train.

    Uses the same base_stem logic as the T-002 audit (src/data_check.py).
    Returns (kept image names, excluded image names).
    """
    train_stems = {
        base_stem(p.name)
        for p in (DATASET_DIR / "train" / "images").iterdir()
        if p.is_file()
    }
    kept, excluded = [], []
    for img in sorted((DATASET_DIR / "test" / "images").iterdir()):
        if not img.is_file():
            continue
        if base_stem(img.name) in train_stems:
            excluded.append(img.name)
        else:
            kept.append(img.name)

    # Derived folder: safe to rebuild; raw test/ files are only read.
    if CLEAN_DIR.exists():
        shutil.rmtree(CLEAN_DIR)
    (CLEAN_DIR / "images").mkdir(parents=True)
    (CLEAN_DIR / "labels").mkdir(parents=True)
    for name in kept:
        img = DATASET_DIR / "test" / "images" / name
        shutil.copy2(img, CLEAN_DIR / "images" / name)
        lbl = DATASET_DIR / "test" / "labels" / f"{img.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, CLEAN_DIR / "labels" / lbl.name)

    def posix(path: Path) -> str:
        return str(path).replace("\\", "/")

    CLEAN_YAML.write_text(
        "train: {train}\nval: {val}\ntest: {test}\n\nnc: {nc}\nnames: {names}\n".format(
            train=posix(DATASET_DIR / "train" / "images"),
            val=posix(DATASET_DIR / "valid" / "images"),
            test=posix(CLEAN_DIR / "images"),
            nc=len(CLASS_NAMES),
            names=CLASS_NAMES,
        ),
        encoding="utf-8",
    )
    return kept, excluded


def extract(results) -> dict:
    """Overall + per-class metrics from one ultralytics validation result."""
    box = results.box
    names = results.names  # {class_index: name}
    order = list(box.ap_class_index) or list(range(len(box.p)))
    per_class = {}
    for k, cls in enumerate(order):
        cname = names.get(int(cls), str(cls))
        p, r, ap50, ap = r4(box.p[k]), r4(box.r[k]), r4(box.ap50[k]), r4(box.ap[k])
        per_class[cname] = {
            "precision": p,
            "recall": r,
            "f1": r4(f1_of(p, r)),
            "map50": ap50,
            "map50_95": ap,
        }
    nt = getattr(results, "nt_per_class", None)
    return {
        "overall": {
            "precision": r4(box.mp),
            "recall": r4(box.mr),
            "f1": r4(f1_of(r4(box.mp), r4(box.mr))),
            "map50": r4(box.map50),
            "map50_95": r4(box.map),
        },
        "per_class": per_class,
        "instances_per_class": (
            {names[int(i)]: int(v) for i, v in enumerate(nt)}
            if nt is not None else None
        ),
        "run_dir": str(getattr(results, "save_dir", "")),
    }


def run_eval(model, data: Path, split: str, name: str, conf: float = EVAL_CONF,
             plots: bool = True):
    """One validation pass on a split with the approved protocol.

    Returns the raw ultralytics metrics object (caller extracts what it needs).
    """
    return model.val(
        data=str(data), split=split, imgsz=IMGSZ, conf=conf, iou=EVAL_IOU,
        plots=plots, project=str(RUN_PROJECT), name=name, exist_ok=False,
        verbose=False,
    )


def sweep_metrics(results) -> dict:
    """P/R/F1 at the run's conf floor, from its confusion matrix (IoU 0.5).

    box.mp/mr are max-F1 operating points and ignore the conf floor, so the
    sweep reads TP/FP/FN directly from the matrix the validator built with
    this run's conf (rows = predicted class, cols = true class, last = none).
    """
    cm = getattr(results, "confusion_matrix", None)
    if cm is None or cm.matrix is None or not np.asarray(cm.matrix).sum():
        # matrix is only filled when plots=True (ultralytics gates process_batch)
        raise RuntimeError(
            "confusion matrix empty; sweep runs must use plots=True"
        )
    m = cm.matrix
    nc = len(results.names)
    per_class = {}
    for i in range(nc):
        tp = float(m[i, i])
        p = tp / float(m[i, :].sum()) if m[i, :].sum() else 0.0
        r = tp / float(m[:, i].sum()) if m[:, i].sum() else 0.0
        per_class[results.names[i]] = {
            "precision": r4(p), "recall": r4(r), "f1": r4(f1_of(r4(p), r4(r))),
        }
    tp_all = float(np.trace(m[:nc, :nc]))
    p_all = tp_all / float(m[:nc, :].sum()) if m[:nc, :].sum() else 0.0
    r_all = tp_all / float(m[:, :nc].sum()) if m[:, :nc].sum() else 0.0
    return {
        "overall": {"precision": r4(p_all), "recall": r4(r_all),
                    "f1": r4(f1_of(r4(p_all), r4(r_all)))},
        "per_class": per_class,
    }


def copy_plots(run_dir: Path, prefix: str) -> list[str]:
    """Copy a run's .png plots into results/plots/<prefix><name>.png."""
    copied = []
    if not run_dir or not run_dir.exists():
        return copied
    for src in sorted(run_dir.glob("*.png")):
        dst = PLOTS_DIR / f"{prefix}{src.name}"
        shutil.copy2(src, dst)
        copied.append(dst.name)
    return copied


def choose_demo_conf(sweep: dict) -> tuple[float, str]:
    """Pick demo conf from the sweep: safety band first, factual reason."""
    f1s = {float(k): v["overall"]["f1"] for k, v in sweep.items()}
    best = max(f1s, key=lambda c: f1s[c])
    band = [c for c in DEMO_CANDIDATES if f1s[c] >= f1s[best] - F1_MARGIN]
    chosen = max(band, key=lambda c: (f1s[c], -c)) if band else best
    wo = sweep[f"{chosen:.2f}"]["per_class"]["Without Helmet"]
    wo_best = sweep[f"{best:.2f}"]["per_class"]["Without Helmet"]
    reason = (
        f"conf {chosen:.2f}: overall F1 {f1s[chosen]:.4f} vs sweep best "
        f"{f1s[best]:.4f} at conf {best:.2f}; Without Helmet recall "
        f"{wo['recall']:.4f} vs {wo_best['recall']:.4f} at best conf. "
        "Safety favors recall: missing a no-helmet rider costs more than a "
        "false alarm needing review."
    )
    return chosen, reason


def main() -> int:
    if not MODEL_PATH.exists():
        print(f"FATAL: {MODEL_PATH} not found - run training first", file=sys.stderr)
        return 1

    kept, excluded = build_clean_test()
    print(f"clean test: kept {len(kept)}/154 images, excluded {len(excluded)}: "
          f"{', '.join(excluded)}")

    from ultralytics import YOLO  # late import: keeps --help-style imports cheap

    model = YOLO(str(MODEL_PATH))
    # data.yaml uses the key `val` (ultralytics rejects split="valid")
    val = extract(run_eval(model, DATA_YAML, "val", "eval_valid", plots=True))
    test = extract(run_eval(model, DATA_YAML, "test", "eval_test", plots=True))
    test_clean = extract(run_eval(model, CLEAN_YAML, "test", "eval_test_clean",
                                  plots=True))

    sweep: dict[str, dict] = {}
    for conf in SWEEP_CONFS:
        # plots=True is required: ultralytics only fills the confusion matrix
        # when plotting; distinct run names keep sweep output isolated.
        res = run_eval(model, DATA_YAML, "val",
                       f"sweep_{conf:.2f}".replace(".", ""), conf=conf,
                       plots=True)
        key = f"{conf:.2f}"
        sweep[key] = sweep_metrics(res)
        o = sweep[key]["overall"]
        print(f"  sweep conf={key}: P={o.get('precision', 0):.4f} "
              f"R={o.get('recall', 0):.4f} F1={o.get('f1', 0):.4f}")

    chosen, reason = choose_demo_conf(sweep)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for prefix, block in (("val_", val), ("test_", test), ("test_clean_", test_clean)):
        copied += copy_plots(Path(block["run_dir"]), prefix)
    # plots copied from the real run dirs first; reports store relative paths
    for block in (val, test, test_clean):
        block["run_dir"] = repo_relative(block["run_dir"])
    train_png = RESULTS_DIR / "train" / "results.png"
    if train_png.exists():
        shutil.copy2(train_png, PLOTS_DIR / "train_results.png")
        copied.append("train_results.png")

    report = {
        "model": "model/best.pt",
        "imgsz": IMGSZ,
        "conf_eval": EVAL_CONF,
        "iou_eval": EVAL_IOU,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "val": val,
        "test": test,
        "test_clean": test_clean,
        "threshold_sweep": sweep,
        "demo_conf": {"value": chosen, "reason": reason},
        "notes": [
            f"clean test subset: {len(kept)} of 154 test images kept; "
            f"{len(excluded)} excluded for train<->test base-stem collision "
            f"(src/data_check.py base_stem): {', '.join(excluded)}.",
            "Exact duplicate in the dataset is train<->valid only, so the "
            "clean subset only removes stem collisions.",
            f"plots copied to results/plots/ ({len(copied)} files).",
            "threshold_sweep: per-conf P/R/F1 read from the validator's "
            "confusion matrix built at that conf floor (IoU 0.5); AP metrics "
            "are conf-independent, so they are not part of the sweep.",
        ],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "metrics.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"val : {val['overall']}")
    print(f"test: {test['overall']}")
    print(f"clean: {test_clean['overall']}")
    print(f"demo conf={chosen} | plots={len(copied)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
