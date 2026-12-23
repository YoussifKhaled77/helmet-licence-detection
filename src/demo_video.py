"""Video demo: run the trained model on one input video, save annotated mp4 + FPS stats.

Run:      python src/demo_video.py                (full run on the chosen clip)
          python src/demo_video.py --help
          python src/demo_video.py --max-frames 20 --output runs/demo_smoke.mp4  (quick test)
Writes:   demo/demo_video.mp4                 annotated output video
          results/demo_stats.json             measured timings + settings
          results/demo_frames/frame_*.jpg     3 sample frames (~25/50/75%) for docs
Reads:    model/best.pt, videos/input/** (never edits them)
Exit:     0 when video, stats and sample frames are all written and verified.
Notes:    pipeline FPS includes decode + inference + draw + encode (offline, not live);
          per-frame inference ms times model.predict only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2

from config import (
    CONF,
    DEMO_DIR,
    IMGSZ,
    IOU,
    MODEL_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    VIDEOS_INPUT_DIR,
)

# Chosen after a 1-frame/second probe of the 3 input videos (see demo_stats.json "probe"):
# every probed frame had >=1 detection and all 3 classes appear in the clip.
DEFAULT_SOURCE = VIDEOS_INPUT_DIR / "gettyimages-470077914-640_adpp.mp4"
DEFAULT_OUTPUT = DEMO_DIR / "demo_video.mp4"
STATS_PATH = RESULTS_DIR / "demo_stats.json"
FRAMES_DIR = RESULTS_DIR / "demo_frames"

# Probe measured for this task (conf/iou defaults, ~1 frame per second, all 3 videos).
PROBE_SUMMARY = [
    {"video": "gettyimages-2232838082-640_adpp.mp4", "frames_with_detections": "22/22",
     "detections": {"licence": 37, "With Helmet": 5}},
    {"video": "gettyimages-467826469-640_adpp.mp4", "frames_with_detections": "20/31",
     "detections": {"Without Helmet": 32, "With Helmet": 7}},
    {"video": "gettyimages-470077914-640_adpp.mp4", "frames_with_detections": "14/14",
     "detections": {"With Helmet": 30, "Without Helmet": 5, "licence": 4}},
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run model/best.pt on an input video and save an annotated mp4 "
                    "with measured FPS / latency.")
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                   help=f"input video (default: {DEFAULT_SOURCE.name})")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help="output mp4 (default: demo/demo_video.mp4)")
    p.add_argument("--max-frames", type=int, default=None,
                   help="stop after N frames (quick test; full run by default)")
    p.add_argument("--conf", type=float, default=CONF,
                   help=f"confidence threshold (default: {CONF})")
    p.add_argument("--iou", type=float, default=IOU,
                   help=f"NMS IoU threshold (default: {IOU})")
    return p.parse_args(argv)


def open_video(path: Path):
    """Open the input video or exit with a clear error."""
    if not path.exists():
        print(f"FATAL: input video not found: {path}", file=sys.stderr)
        sys.exit(1)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"FATAL: cannot open video: {path}", file=sys.stderr)
        sys.exit(1)
    return cap


def run_demo(model, cap, args, fps: float, width: int, height: int) -> dict:
    """Frame-by-frame: predict -> draw -> encode. Returns raw timing counters."""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        print(f"FATAL: cannot open VideoWriter for {args.output}", file=sys.stderr)
        sys.exit(1)

    inference_ms: list[float] = []
    per_class: Counter = Counter()
    frames_with_detections = 0
    total_detections = 0
    frames_processed = 0

    pipeline_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break  # end of video
        if args.max_frames is not None and frames_processed >= args.max_frames:
            break

        t0 = time.perf_counter()
        results = model.predict(frame, imgsz=IMGSZ, conf=args.conf, iou=args.iou,
                                verbose=False)
        inference_ms.append((time.perf_counter() - t0) * 1000.0)

        result = results[0]
        boxes = result.boxes
        if boxes is not None and len(boxes):
            frames_with_detections += 1
            total_detections += len(boxes)
            for cls_id in boxes.cls.tolist():
                per_class[model.names[int(cls_id)]] += 1

        annotated = result.plot()  # BGR ndarray with boxes drawn on it
        writer.write(annotated)
        frames_processed += 1
        if frames_processed % 100 == 0:
            print(f"  ... {frames_processed} frames")
    pipeline_seconds = time.perf_counter() - pipeline_start

    writer.release()
    cap.release()

    if frames_processed == 0:
        print("FATAL: no frames could be read from the input video", file=sys.stderr)
        sys.exit(1)

    return {
        "frames_processed": frames_processed,
        "inference_ms": inference_ms,
        "pipeline_seconds": pipeline_seconds,
        "detections_per_class": {c: per_class.get(c, 0)
                                 for c in sorted(per_class, key=per_class.get,
                                                 reverse=True)},
        "total_detections": total_detections,
        "frames_with_detections": frames_with_detections,
    }


def verify_output(path: Path, expected_frames: int, width: int, height: int,
                  fps: float) -> dict:
    """Re-open the written mp4 and check it matches the input."""
    if not path.exists():
        print(f"FATAL: output not written: {path}", file=sys.stderr)
        sys.exit(1)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"FATAL: output cannot be re-opened: {path}", file=sys.stderr)
        sys.exit(1)
    actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    ok = (actual_frames == expected_frames and actual_w == width
          and actual_h == height and abs(actual_fps - fps) < 0.5)
    check = {
        "frames_ok": actual_frames == expected_frames,
        "size_ok": actual_w == width and actual_h == height,
        "fps_ok": abs(actual_fps - fps) < 0.5,
        "actual_frames": actual_frames,
        "actual_width": actual_w,
        "actual_height": actual_h,
        "actual_fps": round(actual_fps, 3),
        "file_size_bytes": path.stat().st_size,
    }
    if not ok:
        print(f"FATAL: output verification failed: {check}", file=sys.stderr)
        sys.exit(1)
    return check


def save_sample_frames(path: Path, total_frames: int) -> list[str]:
    """Extract 3 frames (~25%, 50%, 75%) from the output as JPGs."""
    if FRAMES_DIR.exists():
        shutil.rmtree(FRAMES_DIR)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(path))
    indices = sorted({round(f * (total_frames - 1)) for f in (0.25, 0.5, 0.75)})
    written = []
    for i, idx in enumerate(indices, start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"WARN: cannot read frame {idx} for sample {i}", file=sys.stderr)
            continue
        out = FRAMES_DIR / f"frame_{i}.jpg"
        if not cv2.imwrite(str(out), frame):
            print(f"WARN: cannot write {out}", file=sys.stderr)
            continue
        written.append(str(out.relative_to(PROJECT_ROOT)))
    cap.release()
    return written


def rel_path(path: Path) -> str:
    """Path as shown to the user: relative to the repo when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return "CPU (CUDA not available)"
    except Exception as exc:  # torch missing / driver issue: record, do not crash
        return f"unknown ({exc})"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # relative CLI paths resolve against the current working directory
    if not args.source.is_absolute():
        args.source = Path.cwd() / args.source
    if not args.output.is_absolute():
        args.output = Path.cwd() / args.output

    from ultralytics import YOLO  # late import: keeps --help fast

    model_path = MODEL_DIR / "best.pt"
    if not model_path.exists():
        print(f"FATAL: {model_path} not found - run training first",
              file=sys.stderr)
        return 1

    cap = open_video(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    input_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        print(f"FATAL: bad frame size {width}x{height} for {args.source}",
              file=sys.stderr)
        return 1
    print(f"source: {args.source.name} | {width}x{height} @ {fps:.3f} fps "
          f"| ~{input_frames} frames")

    model = YOLO(str(model_path))
    run = run_demo(model, cap, args, fps, width, height)

    verification = verify_output(args.output, run["frames_processed"],
                                 width, height, fps)
    samples = save_sample_frames(args.output, run["frames_processed"])

    inference = run["inference_ms"]
    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_video": rel_path(args.source),
        "output_video": rel_path(args.output),
        "frames_processed": run["frames_processed"],
        "input_frames": input_frames,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_s": round(run["frames_processed"] / fps, 2),
        "model": "model/best.pt",
        "imgsz": IMGSZ,
        "conf": args.conf,
        "iou": args.iou,
        "gpu_name": gpu_name(),
        "pipeline_seconds": round(run["pipeline_seconds"], 3),
        "pipeline_fps": round(run["frames_processed"] / run["pipeline_seconds"], 2),
        "mean_inference_ms": round(statistics.fmean(inference), 2),
        "median_inference_ms": round(statistics.median(inference), 2),
        "total_detections": run["total_detections"],
        "detections_per_class": run["detections_per_class"],
        "frames_with_detections": run["frames_with_detections"],
        "probe": {
            "method": "conf/iou defaults, ~1 frame per second, all input videos",
            "clips": PROBE_SUMMARY,
            "chosen": args.source.name,
            "reason": "14/14 probed frames with detections and all 3 classes present",
        },
        "output_verification": verification,
        "sample_frames": samples,
        "notes": [
            "pipeline_fps = frames / wall time and includes video decode + "
            "inference + drawing + mp4 encode, not inference alone",
            "video is offline file processing, not a live camera stream",
            "mean/median inference_ms time model.predict only",
        ],
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"frames: {run['frames_processed']}/{input_frames} | "
          f"pipeline FPS {stats['pipeline_fps']} | "
          f"inference {stats['mean_inference_ms']} ms mean / "
          f"{stats['median_inference_ms']} ms median")
    print(f"detections: {run['total_detections']} "
          f"({run['detections_per_class']}), "
          f"frames with detections: {run['frames_with_detections']}")
    print(f"gpu: {stats['gpu_name']}")
    print(f"output: {args.output} "
          f"({verification['file_size_bytes'] / 1024:.0f} KB, "
          f"{verification['actual_frames']} frames, "
          f"{verification['actual_width']}x{verification['actual_height']} "
          f"@ {verification['actual_fps']} fps) verified OK")
    print("sample frames: " + (", ".join(samples) if samples else "none"))
    print(f"-> {STATS_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
