"""Reproducible dataset + environment audit.

Run:      python src/data_check.py
Writes:   results/data_audit.json
Reads:    data/dataset/** and videos/input/** (never edits them)
Exit:     0 when the audit completes (warnings may still be printed),
          1 only when data.yaml cannot be resolved (audit would be meaningless).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np

from config import (
    CLASS_NAMES,
    DATA_YAML,
    DATASET_DIR,
    IMGSZ,
    PROJECT_ROOT,
    RESULTS_DIR,
    VIDEOS_INPUT_DIR,
    repo_relative,
)

# Ground-truth instance counts recorded in docs/plan.md (T-001).
EXPECTED_CLASS_COUNTS = {
    "train": {"With Helmet": 582, "Without Helmet": 573, "licence": 580},
    "valid": {"With Helmet": 196, "Without Helmet": 163, "licence": 171},
    "test": {"With Helmet": 79, "Without Helmet": 73, "licence": 85},
}

# Roboflow export suffixes that must collapse to one base stem, e.g.
# "1-10-_jpg" and "1-10-_jpeg" are the same source image.
RF_HASH_SUFFIX = re.compile(r"\.rf\.[0-9a-fA-F]+$")
IMAGE_FORMAT_SUFFIX = re.compile(r"[-_](jpg|jpeg|png|jfif)$", re.IGNORECASE)

BROWSER_CANDIDATES = {
    "edge": [
        ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe"),
        ("ProgramFiles", "Microsoft/Edge/Application/msedge.exe"),
    ],
    "chrome": [
        ("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
        ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe"),
        ("LocalAppData", "Google/Chrome/Application/chrome.exe"),
    ],
}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def base_stem(filename: str) -> str:
    """Collapse an export filename to its source-image stem.

    Strips, in order: extension (.jpg), Roboflow hash suffix (.rf.<hash>),
    then a trailing image-format tag (1-10-_jpg / 1-10-_jpeg / 1-10-_png).
    """
    stem = Path(filename).stem
    stem = RF_HASH_SUFFIX.sub("", stem)
    stem = IMAGE_FORMAT_SUFFIX.sub("", stem)
    return stem.lower()


def parse_label_line(text: str) -> tuple[int, float, float, float, float]:
    """Return (class_id, cx, cy, w, h) or raise ValueError with the reason."""
    parts = text.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 tokens, got {len(parts)}")
    try:
        class_id = int(float(parts[0]))
        cx, cy, w, h = (float(v) for v in parts[1:])
    except ValueError:
        raise ValueError("non-numeric value") from None
    if class_id not in (0, 1, 2):
        raise ValueError(f"class id {class_id} not in 0..2")
    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
        raise ValueError("coordinates outside [0,1]")
    if w <= 0 or h <= 0:
        raise ValueError("box width/height must be > 0")
    return class_id, cx, cy, w, h


def size_stats(values: list[int]) -> dict:
    arr = np.asarray(values, dtype=float)
    return {
        "min": int(arr.min()),
        "median": float(np.median(arr)),
        "max": int(arr.max()),
    }


def pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


# --------------------------------------------------------------------------
# Audit sections
# --------------------------------------------------------------------------
def audit_split(split: str) -> tuple[dict, dict, dict]:
    """Count images/labels, parse label lines, read image sizes for one split.

    Returns (split_info, label_issues, boxes_by_class).
    """
    img_dir = DATASET_DIR / split / "images"
    lbl_dir = DATASET_DIR / split / "labels"
    images = sorted(p for p in img_dir.iterdir() if p.is_file())
    labels = {p.stem: p for p in sorted(lbl_dir.glob("*.txt"))}

    image_stems = {p.stem for p in images}
    missing_labels = sorted(image_stems - labels.keys())   # image without label
    orphan_labels = sorted(labels.keys() - image_stems)    # label without image

    empty_labels, bad_lines, unreadable = [], [], []
    class_counts = Counter()
    widths, heights = [], []
    boxes_by_class: dict[int, list[tuple[float, float]]] = defaultdict(list)

    for img in images:
        im = cv2.imread(str(img))
        if im is None:
            unreadable.append(f"{split}/images/{img.name}")
            continue
        widths.append(im.shape[1])
        heights.append(im.shape[0])

    for stem, lbl in labels.items():
        rel = f"{split}/labels/{lbl.name}"
        lines = [ln for ln in lbl.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        if not lines:
            empty_labels.append(rel)
            continue
        for line_no, line in enumerate(lines, start=1):
            try:
                class_id, _cx, _cy, w, h = parse_label_line(line)
            except ValueError as exc:
                bad_lines.append({"file": rel, "line": line_no, "reason": str(exc)})
                continue
            class_counts[class_id] += 1
            boxes_by_class[class_id].append((w, h))

    named_counts = {CLASS_NAMES[i]: class_counts.get(i, 0) for i in range(len(CLASS_NAMES))}
    split_info = {
        "images": len(images),
        "label_files": len(labels),
        "missing_labels": len(missing_labels),
        "orphan_labels": len(orphan_labels),
        "empty_label_files": len(empty_labels),
        "bad_label_lines": len(bad_lines),
        "boxes": sum(named_counts.values()),
        "class_counts": named_counts,
        "image_sizes": {"width": size_stats(widths), "height": size_stats(heights)} if widths else None,
        "unreadable_images": len(unreadable),
    }
    issues = {
        "missing_labels": [f"{split}/images/{s}.jpg" for s in missing_labels],
        "orphan_labels": [f"{split}/labels/{s}.txt" for s in orphan_labels],
        "empty_label_files": empty_labels,
        "bad_lines": bad_lines,
        "unreadable_images": unreadable,
    }
    boxes = {cid: ws for cid, ws in boxes_by_class.items()}
    return split_info, issues, boxes


def audit_duplicates(image_paths: list[tuple[str, Path]]) -> dict:
    """SHA-256 of raw bytes; identical bytes => duplicate group."""
    by_hash: dict[str, list[str]] = defaultdict(list)
    for split, path in image_paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        by_hash[digest].append(f"{split}/{path.name}")

    groups = []
    for digest, files in sorted(by_hash.items(), key=lambda kv: kv[1][0]):
        if len(files) > 1:
            splits = {f.split("/", 1)[0] for f in files}
            groups.append({"sha256": digest, "cross_split": len(splits) > 1, "files": files})
    return {
        "algorithm": "sha256 of file bytes",
        "group_count": len(groups),
        "cross_split_group_count": sum(1 for g in groups if g["cross_split"]),
        "groups": groups,
    }


def audit_near_duplicates(image_paths: list[tuple[str, Path]]) -> dict:
    """Same base stem (see base_stem) appearing in more than one split."""
    by_base: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for split, path in image_paths:
        by_base[base_stem(path.name)][split].append(path.name)

    collisions = []
    pair_counts = Counter()
    for base, per_split in sorted(by_base.items()):
        if len(per_split) < 2:
            continue
        collisions.append({"base": base, "splits": dict(sorted(per_split.items()))})
        pairs = sorted(per_split.keys())
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                pair_counts[f"{pairs[i]}<->{pairs[j]}"] += 1
    return {
        "method": "base stem = stem minus .rf.<hash> minus trailing _jpg/_jpeg/_png/_jfif",
        "collision_count": len(collisions),
        "by_split_pair": dict(sorted(pair_counts.items())),
        "collisions": collisions,
    }


def audit_box_stats(boxes_by_split: dict[str, dict[int, list[tuple[float, float]]]]) -> dict:
    """Normalized box size per class across all splits + pixel size at IMGSZ."""
    merged: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for per_split in boxes_by_split.values():
        for class_id, boxes in per_split.items():
            merged[class_id].extend(boxes)

    out = {}
    for class_id, name in enumerate(CLASS_NAMES):
        boxes = merged.get(class_id, [])
        if not boxes:
            out[name] = {"boxes": 0}
            continue
        ws = np.asarray([b[0] for b in boxes])
        hs = np.asarray([b[1] for b in boxes])
        out[name] = {
            "boxes": len(boxes),
            "norm_width": {"min": round(float(ws.min()), 4), "median": round(float(np.median(ws)), 4),
                           "mean": round(float(ws.mean()), 4), "max": round(float(ws.max()), 4)},
            "norm_height": {"min": round(float(hs.min()), 4), "median": round(float(np.median(hs)), 4),
                            "mean": round(float(hs.mean()), 4), "max": round(float(hs.max()), 4)},
            "median_px_at_640": {
                "width": round(float(np.median(ws)) * IMGSZ, 1),
                "height": round(float(np.median(hs)) * IMGSZ, 1),
            },
        }
    return out


def audit_data_yaml() -> dict:
    """Resolve data.yaml exactly the way training will (no downloads)."""
    from ultralytics.data.utils import check_det_dataset

    resolved = check_det_dataset(str(DATA_YAML), autodownload=False)
    names = list(resolved.get("names", {}).values()) if isinstance(resolved.get("names"), dict) else list(resolved.get("names") or [])
    raw_paths = {k: resolved.get(k) for k in ("train", "val", "test")}
    # raw paths stay absolute for the existence check; the report stores
    # repo-relative POSIX strings only (no machine-specific absolute paths)
    return {
        "path": repo_relative(DATA_YAML),
        "resolved": True,
        "nc": resolved.get("nc"),
        "names": names,
        "names_match_expected": names == CLASS_NAMES,
        "nc_match": resolved.get("nc") == len(CLASS_NAMES),
        "train": repo_relative(raw_paths["train"]) if raw_paths["train"] else raw_paths["train"],
        "val": repo_relative(raw_paths["val"]) if raw_paths["val"] else raw_paths["val"],
        "test": repo_relative(raw_paths["test"]) if raw_paths["test"] else raw_paths["test"],
        "paths_exist": all(Path(p).exists() for p in raw_paths.values() if p),
    }


def audit_environment() -> dict:
    import torch

    tooling = {name: pkg_version(name) for name in
               ("nbformat", "nbclient", "ipykernel", "nbconvert", "pytest", "pypdf", "reportlab")}
    browsers = {}
    for browser, candidates in BROWSER_CANDIDATES.items():
        hits = []
        for env_var, rel in candidates:
            base = os.environ.get(env_var)
            if base:
                candidate = Path(base) / rel
                if candidate.exists():
                    hits.append(candidate.name)  # executable name only, no dirs
        which = shutil.which("msedge" if browser == "edge" else browser)
        if which:
            hits.append(Path(which).name)
        browsers[browser] = list(dict.fromkeys(hits))  # deduped, order kept

    cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "packages": {
            "ultralytics": pkg_version("ultralytics"),
            "torch": pkg_version("torch"),
            "torchvision": pkg_version("torchvision"),
            "opencv-python": pkg_version("opencv-python"),
            "numpy": pkg_version("numpy"),
        },
        "cuda_available": cuda,
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "tooling_available": {name: version is not None for name, version in tooling.items()},
        "tooling_versions": tooling,
        "browsers": browsers,
    }


def audit_videos() -> list[dict]:
    """Open every clip in videos/input with cv2; read-only probe."""
    if not VIDEOS_INPUT_DIR.exists():
        return []
    out = []
    for path in sorted(VIDEOS_INPUT_DIR.iterdir()):
        if not path.is_file():
            continue
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            out.append({"file": path.name, "ok": False})
            continue
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        out.append({
            "file": path.name, "ok": True,
            "fps": round(fps, 3), "frames": frames,
            "width": width, "height": height,
            "duration_s": round(frames / fps, 2) if fps else None,
        })
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    warnings: list[str] = []   # findings: reported, but do not fail the audit
    checks: dict[str, bool] = {}  # integrity gates: all must be True for ok

    # 1) Per-split image/label audit
    splits, label_issues, boxes_by_split = {}, {}, {}
    for split in ("train", "valid", "test"):
        info, issues, boxes = audit_split(split)
        splits[split] = info
        label_issues[split] = issues
        boxes_by_split[split] = boxes

        expected = EXPECTED_CLASS_COUNTS[split]
        checks[f"{split}_class_counts_match"] = info["class_counts"] == expected
        checks[f"{split}_no_missing_labels"] = info["missing_labels"] == 0
        checks[f"{split}_no_orphan_labels"] = info["orphan_labels"] == 0
        checks[f"{split}_no_bad_label_lines"] = info["bad_label_lines"] == 0
        checks[f"{split}_no_unreadable_images"] = info["unreadable_images"] == 0
        if not checks[f"{split}_class_counts_match"]:
            warnings.append(f"{split} class counts {info['class_counts']} != expected {expected}")
        if info["missing_labels"]:
            warnings.append(f"{split}: {info['missing_labels']} image(s) without label file")
        if info["orphan_labels"]:
            warnings.append(f"{split}: {info['orphan_labels']} label file(s) without image")
        if info["empty_label_files"]:
            warnings.append(f"{split}: {info['empty_label_files']} empty label file(s)")
        if info["bad_label_lines"]:
            warnings.append(f"{split}: {info['bad_label_lines']} bad label line(s)")
        if info["unreadable_images"]:
            warnings.append(f"{split}: {info['unreadable_images']} unreadable image(s)")

    image_paths = [
        (split, p)
        for split in ("train", "valid", "test")
        for p in sorted((DATASET_DIR / split / "images").iterdir()) if p.is_file()
    ]

    # 2) Duplicates + near-duplicates across splits
    duplicates = audit_duplicates(image_paths)
    near_duplicates = audit_near_duplicates(image_paths)
    if duplicates["cross_split_group_count"]:
        warnings.append(f"{duplicates['cross_split_group_count']} exact cross-split duplicate group(s)")
    if near_duplicates["collision_count"]:
        warnings.append(f"{near_duplicates['collision_count']} near-duplicate cross-split stem collision(s)")

    # 3) data.yaml resolution (fatal if it fails)
    try:
        data_yaml = audit_data_yaml()
    except Exception as exc:  # noqa: BLE001 - audit must report, not crash
        print(f"FATAL: data.yaml resolution failed: {exc}", file=sys.stderr)
        return 1
    checks["data_yaml_resolved"] = data_yaml["resolved"]
    checks["data_yaml_names_nc_paths"] = bool(
        data_yaml["names_match_expected"] and data_yaml["nc_match"] and data_yaml["paths_exist"]
    )
    if not checks["data_yaml_names_nc_paths"]:
        warnings.append("data.yaml nc/names/paths do not match expectations")

    totals = {
        "images": sum(s["images"] for s in splits.values()),
        "label_files": sum(s["label_files"] for s in splits.values()),
        "boxes": sum(s["boxes"] for s in splits.values()),
        "missing_labels": sum(s["missing_labels"] for s in splits.values()),
        "orphan_labels": sum(s["orphan_labels"] for s in splits.values()),
        "empty_label_files": sum(s["empty_label_files"] for s in splits.values()),
        "bad_label_lines": sum(s["bad_label_lines"] for s in splits.values()),
        "class_counts": {
            name: sum(s["class_counts"][name] for s in splits.values()) for name in CLASS_NAMES
        },
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ok": all(checks.values()),
        "checks": checks,
        "warnings": warnings,
        "splits": splits,
        "totals": totals,
        "label_issues": {
            **{k: v for k, v in label_issues.items()},
            "expected_class_counts": EXPECTED_CLASS_COUNTS,
        },
        "box_stats": audit_box_stats(boxes_by_split),
        "duplicates": duplicates,
        "near_duplicates": near_duplicates,
        "data_yaml": data_yaml,
        "environment": audit_environment(),
        "videos": audit_videos(),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "data_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- concise summary --------------------------------------------------
    print(f"data audit -> {out_path.relative_to(PROJECT_ROOT)}  ok={report['ok']}  findings={len(warnings)}")
    for split, s in splits.items():
        print(f"  {split:5s} img={s['images']} lbl={s['label_files']} boxes={s['boxes']} "
              f"missing={s['missing_labels']} empty={s['empty_label_files']} bad={s['bad_label_lines']}")
    print(f"  classes total {totals['class_counts']} (expected per-split match: "
          f"{all(splits[k]['class_counts'] == EXPECTED_CLASS_COUNTS[k] for k in splits)})")
    print(f"  exact duplicates: {duplicates['group_count']} group(s), "
          f"{duplicates['cross_split_group_count']} cross-split")
    for g in duplicates["groups"]:
        print(f"    - {' <-> '.join(g['files'])}")
    print(f"  near-duplicate stem collisions: {near_duplicates['collision_count']} "
          f"{near_duplicates['by_split_pair']}")
    for c in near_duplicates["collisions"]:
        detail = " | ".join(f"{sp}: {','.join(files)}" for sp, files in c["splits"].items())
        print(f"    - {c['base']} -> {detail}")
    print(f"  data.yaml: resolved={data_yaml['resolved']} nc={data_yaml['nc']} "
          f"names_ok={data_yaml['names_match_expected']} paths_exist={data_yaml['paths_exist']}")
    env = report["environment"]
    print(f"  env: python {env['python']}, ultralytics {env['packages']['ultralytics']}, "
          f"torch {env['packages']['torch']}, cuda={env['cuda_available']} ({env['gpu_name']})")
    print(f"  tooling: {env['tooling_available']}")
    print(f"  browsers: edge={len(env['browsers']['edge'])} chrome={len(env['browsers']['chrome'])} found")
    print(f"  videos: {sum(1 for v in report['videos'] if v['ok'])}/{len(report['videos'])} probed OK")
    if warnings:
        print("  warnings:")
        for w in warnings:
            print(f"    ! {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
