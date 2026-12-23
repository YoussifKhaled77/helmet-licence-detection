"""Unseen inference: all 154 test images + 1 middle frame per input video.

Run:      python src/predict_unseen.py
Writes:   results/unseen_predictions/predictions.json  (154 test + 3 video entries)
          results/unseen_predictions/selected/          (8-10 annotated examples)
          results/unseen_predictions/video_frames/      (3 annotated frames)
          runs/predict_unseen/                          (gitignored scratch: raw middle frames)
Reads:    model/best.pt, data/dataset/test/**, videos/input/** (never edits them)
Exit:     0 when predictions, selection and video frames all complete.
Notes:    outputs are wiped and rebuilt on every run (no stale files);
          conf=CONF, iou=IOU, imgsz=IMGSZ from config.py (demo thresholds).
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from config import (
    CLASS_NAMES,
    CONF,
    DATASET_DIR,
    IMGSZ,
    IOU,
    PROJECT_ROOT,
    RESULTS_DIR,
    VIDEOS_INPUT_DIR,
)

MODEL_PATH = PROJECT_ROOT / "model" / "best.pt"
OUT_DIR = RESULTS_DIR / "unseen_predictions"
SELECTED_DIR = OUT_DIR / "selected"
VIDEO_DIR = OUT_DIR / "video_frames"
SCRATCH_DIR = PROJECT_ROOT / "runs" / "predict_unseen"
PRED_JSON = OUT_DIR / "predictions.json"

TEST_IMAGES = DATASET_DIR / "test" / "images"
TEST_LABELS = DATASET_DIR / "test" / "labels"

MATCH_IOU = 0.5      # greedy GT<->pred matching threshold (evaluation-style)
BORDERLINE = 0.45    # detections in [CONF, BORDERLINE) are "low-confidence band"


def load_gt(label_path: Path, w: int, h: int) -> list[dict]:
    """GT boxes as xyxy pixel dicts [{cls, xyxy}]; missing/empty file -> []."""
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        boxes.append({
            "cls": cls,
            "xyxy": [
                (cx - bw / 2) * w, (cy - bh / 2) * h,
                (cx + bw / 2) * w, (cy + bh / 2) * h,
            ],
        })
    return boxes


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter) if (area_a + area_b - inter) > 0 else 0.0


def match_boxes(gt: list[dict], preds: list[dict]) -> dict:
    """Greedy conf-ordered matching at IoU >= MATCH_IOU.

    Returns missed GT indices, wrong-class pred indices (IoU>=th, other class),
    extra pred indices (no GT match at all). Cheap: test images have <10 boxes.
    """
    unmatched = set(range(len(gt)))
    wrong, extra = [], []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i]["conf"]):
        best_iou, best_gt = 0.0, None
        for gi in unmatched:
            v = iou(preds[pi]["xyxy"], gt[gi]["xyxy"])
            if v > best_iou:
                best_iou, best_gt = v, gi
        if best_gt is not None and best_iou >= MATCH_IOU:
            unmatched.discard(best_gt)
            if CLASS_NAMES[gt[best_gt]["cls"]] != preds[pi]["class"]:
                wrong.append(pi)  # right box, wrong label
        else:
            extra.append(pi)      # FP (or duplicate) at IoU < MATCH_IOU
    missed = sorted(unmatched)
    return {"missed_gt": missed, "wrong_class": wrong, "extra": extra}


def reset_outputs() -> None:
    """Wipe our own outputs so reruns never accumulate stale files."""
    for d in (OUT_DIR, SELECTED_DIR, VIDEO_DIR, SCRATCH_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)


def predict_one(model, path: Path):
    results = model.predict(str(path), imgsz=IMGSZ, conf=CONF, iou=IOU,
                            verbose=False)
    return results[0]


def pred_records(result, names: dict) -> list[dict]:
    out = []
    boxes = result.boxes
    if boxes is None:
        return out
    for i in range(len(boxes)):
        cls = int(boxes.cls[i])
        out.append({
            "class": names[cls],
            "conf": round(float(boxes.conf[i]), 4),
            "xyxy": [int(round(v)) for v in boxes.xyxy[i].tolist()],
        })
    out.sort(key=lambda p: -p["conf"])
    return out


def select_examples(cases: list[dict]) -> list[dict]:
    """Deterministic 8-10 image pick covering easy/hard/dense/negative/failure."""
    picked: list[dict] = []
    seen: set[str] = set()

    def take(case: dict | None) -> None:
        if case and case["file"] not in seen:
            seen.add(case["file"])
            picked.append(case)

    # 1) negative / empty-label test image (always exactly one in this dataset)
    take(next((c for c in cases if c["n_gt"] == 0), None))
    # 2) densest scene (most GT boxes)
    take(max(cases, key=lambda c: (c["n_gt"], c["file"])))
    # 3) easy multi-object: >=3 GT, everything matched, no extras
    easy = [c for c in cases if c["n_gt"] >= 3 and not c["missed_gt"]
            and not c["wrong"] and not c["extra"]]
    take(max(easy, key=lambda c: (c["n_gt"], c["mean_conf"]), default=None)
         if easy else None)
    # 4) top failures by missed GT, then wrong-class
    fails = sorted(cases, key=lambda c: (-len(c["missed_gt"]), -len(c["wrong"]),
                                         c["file"]))
    for c in fails:
        if len(picked) >= 6:
            break
        if c["missed_gt"] or c["wrong"]:
            take(c)
    # 5) small/distant miss: missed GT with the smallest pixel area
    small = [c for c in cases if c["missed_gt"] and c["min_missed_area"] >= 0]
    take(min(small, key=lambda c: (c["min_missed_area"], c["file"]))
         if small else None)
    # 6) low-confidence borderline: highest conf below 0.45 with GT present
    border = [c for c in cases if c["n_gt"] > 0 and c["max_conf"] < BORDERLINE]
    take(max(border, key=lambda c: (c["max_conf"], c["file"]), default=None)
         if border else None)
    # 7) fill: worst remaining failures, then best easy, both deterministic
    for c in fails:
        if len(picked) >= 9:
            break
        take(c)
    for c in sorted(easy, key=lambda c: (-c["n_gt"], c["file"])):
        if len(picked) >= 10:
            break
        take(c)
    # 8) safety: never ship fewer than 8 (fill by mechanical failure rank)
    for c in fails:
        if len(picked) >= 8:
            break
        take(c)
    return picked[:10]


def video_middle_frames(model, names: dict) -> list[dict]:
    """Extract + annotate the middle frame of each video in videos/input."""
    entries = []
    for vid in sorted(VIDEOS_INPUT_DIR.glob("*.mp4")):
        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            print(f"WARN: cannot open {vid.name}", file=sys.stderr)
            continue
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mid = n // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            print(f"WARN: cannot read frame {mid} of {vid.name}", file=sys.stderr)
            continue
        h, w = frame.shape[:2]
        raw_path = SCRATCH_DIR / f"{vid.stem}_frame{mid}.jpg"
        cv2.imwrite(str(raw_path), frame)
        result = predict_one(model, raw_path)
        preds = pred_records(result, names)
        ann = result.plot(conf=True, line_width=3, font_size=0.9)
        out_name = f"{vid.stem}_frame{mid}.jpg"
        cv2.imwrite(str(VIDEO_DIR / out_name), ann)
        entries.append({
            "video": vid.name,
            "file": out_name,
            "frame_index": mid,
            "width": w,
            "height": h,
            "predictions": preds,
            "pred_counts": dict(Counter(p["class"] for p in preds)),
            "total_predictions": len(preds),
            "annotated": f"results/unseen_predictions/video_frames/{out_name}",
        })
    return entries


def main() -> int:
    if not MODEL_PATH.exists():
        print(f"FATAL: {MODEL_PATH} not found - run training first",
              file=sys.stderr)
        return 1

    reset_outputs()

    from ultralytics import YOLO  # late import: cheap module import

    model = YOLO(str(MODEL_PATH))
    names = model.names  # {index: class name}
    assert [names[i] for i in range(len(names))] == CLASS_NAMES, \
        f"model classes {names} != config CLASS_NAMES"

    image_paths = sorted(p for p in TEST_IMAGES.iterdir() if p.is_file())
    cases: list[dict] = []
    test_entries: list[dict] = []
    totals: Counter = Counter()
    gt_totals: Counter = Counter()
    images_with_missed_classes = 0
    n_pred_total = 0

    for path in image_paths:
        result = predict_one(model, path)
        h, w = result.orig_shape[:2]
        gt = load_gt(TEST_LABELS / f"{path.stem}.txt", w, h)
        preds = pred_records(result, names)
        stats = match_boxes(gt, preds)

        gt_counts = Counter(CLASS_NAMES[g["cls"]] for g in gt)
        pred_counts = Counter(p["class"] for p in preds)
        gt_totals.update(gt_counts)
        totals.update(pred_counts)
        n_pred_total += len(preds)

        # a class present in GT but absent from predictions = missed class
        if any(pred_counts.get(c, 0) == 0 for c in gt_counts):
            images_with_missed_classes += 1

        missed_areas = [
            (gt[gi]["xyxy"][2] - gt[gi]["xyxy"][0])
            * (gt[gi]["xyxy"][3] - gt[gi]["xyxy"][1])
            for gi in stats["missed_gt"]
        ]
        matched_confs = [
            p["conf"] for pi, p in enumerate(preds)
            if pi not in set(stats["wrong_class"]) | set(stats["extra"])
        ]
        case = {
            "file": path.name,
            "n_gt": len(gt),
            "missed_gt": stats["missed_gt"],
            "wrong": stats["wrong_class"],
            "extra": stats["extra"],
            "min_missed_area": min(missed_areas) if missed_areas else -1.0,
            "max_conf": max((p["conf"] for p in preds), default=0.0),
            "mean_conf": float(np.mean(matched_confs)) if matched_confs else 0.0,
        }
        cases.append(case)

        test_entries.append({
            "file": path.name,
            "width": w,
            "height": h,
            "gt_counts": {c: gt_counts.get(c, 0) for c in CLASS_NAMES},
            "gt_total": len(gt),
            "predictions": preds,
            "pred_counts": {c: pred_counts.get(c, 0) for c in CLASS_NAMES},
            "total_predictions": len(preds),
            "missed_gt_indices": stats["missed_gt"],
            "wrong_class_pred_indices": stats["wrong_class"],
            "extra_pred_indices": stats["extra"],
        })

    selected = select_examples(cases)
    for case in selected:
        src = TEST_IMAGES / case["file"]
        result = predict_one(model, src)
        ann = result.plot(conf=True, line_width=3, font_size=0.9)
        cv2.imwrite(str(SELECTED_DIR / case["file"]), ann)

    video_entries = video_middle_frames(model, names)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": "model/best.pt",
        "settings": {"imgsz": IMGSZ, "conf": CONF, "iou": IOU,
                     "match_iou": MATCH_IOU},
        "class_names": CLASS_NAMES,
        "test_images": test_entries,
        "video_frames": video_entries,
        "selected": [c["file"] for c in selected],
        "summary": {
            "test_images": len(test_entries),
            "total_predictions": n_pred_total,
            "predictions_per_class": {c: totals.get(c, 0) for c in CLASS_NAMES},
            "gt_per_class": {c: gt_totals.get(c, 0) for c in CLASS_NAMES},
            "avg_detections_per_image": round(n_pred_total / max(len(test_entries), 1), 4),
            "images_with_missed_classes": images_with_missed_classes,
            "images_with_missed_gt": sum(1 for c in cases if c["missed_gt"]),
            "images_with_wrong_class": sum(1 for c in cases if c["wrong"]),
            "images_with_extra_preds": sum(1 for c in cases if c["extra"]),
            "selected": [c["file"] for c in selected],
        },
    }
    PRED_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                         encoding="utf-8")

    s = report["summary"]
    print(f"test images: {s['test_images']} | predictions: "
          f"{s['total_predictions']} | avg/image: "
          f"{s['avg_detections_per_image']}")
    print("per-class pred vs GT: "
          + ", ".join(f"{c} {s['predictions_per_class'][c]}/"
                      f"{s['gt_per_class'][c]}" for c in CLASS_NAMES))
    print(f"images with missed class (GT present, 0 pred): "
          f"{s['images_with_missed_classes']} | images with missed GT: "
          f"{s['images_with_missed_gt']} | wrong-class: "
          f"{s['images_with_wrong_class']} | extra: "
          f"{s['images_with_extra_preds']}")
    print(f"video frames: {len(video_entries)} -> "
          f"results/unseen_predictions/video_frames/")
    print("selected: " + ", ".join(s["selected"]))
    print(f"-> {PRED_JSON.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
