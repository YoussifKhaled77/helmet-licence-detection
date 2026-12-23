"""Streamlit web app for helmet / licence detection.

Run:      streamlit run app.py
Reads:    model/best.pt (weights) + the file you upload in the browser
Writes:   nothing to the repo; video processing uses a temp folder that is
          deleted after each run
Notes:    conf / IoU / imgsz come from src/config.py (0.35 / 0.45 / 640).
          Processing is local: files never leave this machine.
"""

from __future__ import annotations

import hashlib
import html as html_mod
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

# Make `from src.config import ...` work no matter where the app is started from.
_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from src.config import BEST_MODEL_PATH, CLASS_NAMES, CONF, IMGSZ, IOU  # noqa: E402

# --- Upload rules ----------------------------------------------------------
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_UPLOAD_MB = 200  # matches server.maxUploadSize in .streamlit/config.toml
MAX_VIDEO_FRAMES = 900  # hard cap per run

# Fixed palette for class pills (sidebar legend + result counts).
CLASS_COLORS = {"With Helmet": "green", "Without Helmet": "red", "licence": "blue"}


# ===================================================================
# Pure helpers (no Streamlit calls — testable on their own)
# ===================================================================
def load_model(path=BEST_MODEL_PATH):
    """Load YOLO weights. Raises FileNotFoundError when weights are missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model weights not found: {path}")
    from ultralytics import YOLO  # late import: keeps `import app` fast

    return YOLO(str(path))


def validate_upload(filename, size_bytes, max_mb=MAX_UPLOAD_MB):
    """Classify an upload as "image" or "video"; ValueError on bad input."""
    if size_bytes <= 0:
        raise ValueError("The uploaded file is empty.")
    ext = Path(filename or "").suffix.lower()
    if ext in IMAGE_EXTS:
        kind = "image"
    elif ext in VIDEO_EXTS:
        kind = "video"
    else:
        raise ValueError(
            f"Unsupported file type '{ext or filename}'. "
            f"Images: {', '.join(sorted(IMAGE_EXTS))}. "
            f"Videos: {', '.join(sorted(VIDEO_EXTS))}."
        )
    if size_bytes > max_mb * 1024 * 1024:
        raise ValueError(
            f"File is {size_bytes / 1024 / 1024:.1f} MB; limit is {max_mb} MB."
        )
    return kind


def decode_image(data):
    """Decode image bytes to a BGR ndarray; ValueError if undecodable."""
    if not data:
        raise ValueError("Empty image data.")
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(
            "Cannot decode image: file is corrupt or not a supported image format."
        )
    return image


def predict_image(model, image_bgr, conf, iou, imgsz):
    """Run detection on one image.

    Returns (annotated_bgr, summary) where summary has total, per_class and
    inference_ms. With zero detections the annotated image is a copy of the
    input and all counts are 0.
    """
    start = time.perf_counter()
    results = model.predict(image_bgr, imgsz=imgsz, conf=conf, iou=iou,
                            verbose=False)
    inference_ms = (time.perf_counter() - start) * 1000.0

    result = results[0]
    annotated = result.plot()  # BGR ndarray with boxes drawn (copy of input if none)
    boxes = result.boxes
    total = len(boxes) if boxes is not None else 0

    per_class = {name: 0 for name in CLASS_NAMES}
    if total:
        for cls_id in boxes.cls.tolist():
            name = model.names[int(cls_id)]
            per_class[name] = per_class.get(name, 0) + 1

    summary = {
        "total": total,
        "per_class": per_class,
        "inference_ms": round(inference_ms, 2),
    }
    return annotated, summary


def _verify_output(path, expected_frames, width, height, fps):
    """Re-open a written video and check frames/size/fps match the input."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    return (n > 0 and n == expected_frames and w == width and h == height
            and abs(f - fps) < 0.5)


def _process_pass(model, src_path, dst_path, codec, conf, iou, imgsz, limit,
                  progress_cb):
    """One full decode -> infer -> encode pass with the given codec.

    Returns the summary dict, or None when this codec cannot write a valid
    file (caller then retries with the other codec — no wasted inference in
    that case, the pass stops before/after as needed).
    """
    cap = None
    writer = None
    try:
        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {src_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("Video has an invalid frame size or frame rate.")

        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(dst_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            writer.release()
            writer = None
            return None  # codec unsupported here -> caller retries

        hint = min(source_frames, limit) if source_frames > 0 else 0
        inference_ms = []
        per_class = Counter()
        frames = 0
        frames_with_detections = 0
        total = 0

        start = time.perf_counter()
        while frames < limit:
            ok, frame = cap.read()
            if not ok or frame is None:
                break  # end of video

            t0 = time.perf_counter()
            results = model.predict(frame, imgsz=imgsz, conf=conf, iou=iou,
                                    verbose=False)
            inference_ms.append((time.perf_counter() - t0) * 1000.0)

            result = results[0]
            boxes = result.boxes
            if boxes is not None and len(boxes):
                frames_with_detections += 1
                total += len(boxes)
                for cls_id in boxes.cls.tolist():
                    per_class[model.names[int(cls_id)]] += 1

            writer.write(result.plot())
            frames += 1
            if progress_cb is not None and frames % 2 == 0:
                progress_cb(frames, hint)
        seconds = time.perf_counter() - start
    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()

    if frames == 0:
        raise ValueError("No frames could be read from the video.")
    if not _verify_output(dst_path, frames, width, height, fps):
        return None  # written file is bad -> caller retries with mp4v
    if progress_cb is not None:
        progress_cb(frames, hint)

    mean_ms = statistics.fmean(inference_ms) if inference_ms else 0.0
    median_ms = statistics.median(inference_ms) if inference_ms else 0.0
    truncated = frames >= limit and (source_frames <= 0 or source_frames > frames)
    return {
        "frames": frames,
        "source_frames": source_frames,
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "truncated": truncated,
        "frames_with_detections": frames_with_detections,
        "total": total,
        "per_class": {name: per_class.get(name, 0) for name in CLASS_NAMES},
        "seconds": round(seconds, 3),
        "pipeline_fps": round(frames / seconds, 2) if seconds > 0 else 0.0,
        "mean_inference_ms": round(mean_ms, 2),
        "median_inference_ms": round(median_ms, 2),
    }


def process_video(model, src_path, dst_path, conf, iou, imgsz, max_frames=None,
                  progress_cb=None):
    """Annotate a video into an mp4 (audio dropped).

    Tries codec 'avc1' first (H.264, plays everywhere), falls back to 'mp4v'
    only when avc1 fails to open or fails re-open verification.
    progress_cb(done, total_hint) is called every ~2 frames (total_hint is 0
    when the source frame count is unknown).
    max_frames is capped by MAX_VIDEO_FRAMES (900).
    """
    limit = MAX_VIDEO_FRAMES if max_frames is None else min(max_frames,
                                                            MAX_VIDEO_FRAMES)
    last_problem = None
    for codec in ("avc1", "mp4v"):
        summary = _process_pass(model, src_path, dst_path, codec, conf, iou,
                                imgsz, limit, progress_cb)
        if summary is not None:
            summary["codec"] = codec
            return summary
        last_problem = codec
    raise ValueError(
        f"Could not write a valid output video (codec {last_problem} failed)."
    )


# ===================================================================
# UI helpers
# ===================================================================
@st.cache_resource(show_spinner=False)
def _cached_model():
    """Load the model once per server process (st.cache_resource)."""
    return load_model()


def class_pills(per_class):
    """Row of colored class count pills."""
    pills = "".join(
        f'<span class="pill pill-{CLASS_COLORS.get(name, "blue")}">'
        f"{html_mod.escape(str(name))}: {per_class.get(name, 0)}</span>"
        for name in CLASS_NAMES
    )
    st.markdown(pills, unsafe_allow_html=True)


def render_sidebar():
    """Brand card, class legend, key facts, privacy note, author."""
    with st.sidebar:
        st.markdown(
            '<div class="card"><b>Helmet &amp; Licence Detection</b><br>'
            '<span class="muted">YOLO11s · 3 classes · model/best.pt</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Class legend**")
        class_pills({name: "-" for name in CLASS_NAMES})  # color reference
        st.markdown(
            '<div class="card"><b>Key facts</b><br>'
            '<span class="muted">3 classes · YOLO11s (imgsz 640)<br>'
            "Measured on RTX 5060 Ti: 33.7 FPS demo / "
            "25.07 ms mean inference</span></div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Files processed locally in this app session; not sent to any "
            "external server."
        )
        st.caption("Youssif Khaled — DOTPY Academy")


def render_image_result(res):
    """Side-by-side original/detected + metrics + download for an image."""
    s = res["summary"]
    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        with st.container(border=True):
            st.markdown("#### Original")
            st.image(res["original_bytes"], use_container_width=True)
    with col_b:
        with st.container(border=True):
            st.markdown("#### Detected")
            st.image(res["annotated_bytes"], use_container_width=True)

    m = st.columns(5)
    m[0].metric("Objects detected", s["total"])
    for i, name in enumerate(CLASS_NAMES, start=1):
        m[i].metric(name, s["per_class"].get(name, 0))
    m[4].metric("Inference", f"{s['inference_ms']:.1f} ms")

    if s["total"] == 0:
        st.info("No objects detected at the current thresholds "
                f"(conf {CONF}, IoU {IOU}).")

    st.download_button(
        "Download annotated image (PNG)",
        data=res["annotated_bytes"],
        file_name=_annotated_name(res["filename"], ".png"),
        mime="image/png",
        key="dl_image",
    )


def render_video_result(res):
    """Side-by-side original/detected video + metrics + download."""
    s = res["summary"]
    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        with st.container(border=True):
            st.markdown("#### Original")
            if res["ext"] in {"mp4", "webm", "mov"}:
                st.video(res["original_bytes"])
            else:
                st.info("The browser cannot preview this format inline. "
                        "The annotated output is shown on the right.")
    with col_b:
        with st.container(border=True):
            st.markdown("#### Detected")
            st.video(res["annotated_bytes"])

    m = st.columns(5)
    m[0].metric("Frames processed", s["frames"])
    m[1].metric("Total detections", s["total"])
    m[2].metric("Frames with detections", s["frames_with_detections"])
    m[3].metric("Processing time", f"{s['seconds']:.1f} s")
    m[4].metric("Pipeline FPS", f"{s['pipeline_fps']:.1f}")
    class_pills(s["per_class"])

    notes = ["Output is MP4 with audio dropped (input audio is not carried over)."]
    if s["truncated"]:
        notes.append(f"Truncated at the {s['frames']}-frame limit; "
                     "the rest of the clip was not processed.")
    st.caption(" ".join(notes))
    if s["codec"] == "mp4v":
        st.warning("Output used the mp4v fallback codec: inline playback may "
                   "not work in some browsers, but the download works.")

    if s["total"] == 0:
        st.info("No objects detected at the current thresholds "
                f"(conf {CONF}, IoU {IOU}).")

    st.download_button(
        "Download annotated video (MP4)",
        data=res["annotated_bytes"],
        file_name=_annotated_name(res["filename"], "_detected.mp4"),
        mime="video/mp4",
        key="dl_video",
    )


def _annotated_name(filename, suffix):
    """Build a safe download name from the uploaded filename."""
    stem = Path(filename or "upload").stem
    safe = "".join(ch for ch in stem if ch.isalnum() or ch in "-_ ").strip()
    return f"{safe or 'upload'}{suffix}"


def process_upload(file, kind, limit, bar, status):
    """Run the model on the uploaded file; returns a result dict for
    st.session_state. Raises ValueError/Exception on bad input."""
    data = file.getvalue()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if kind == "image":
            image = decode_image(data)
            model = _cached_model()
            annotated, summary = predict_image(model, image, CONF, IOU, IMGSZ)
            ok, buf = cv2.imencode(".png", annotated)
            if not ok:
                raise ValueError("Failed to encode the annotated image.")
            return {
                "kind": "image",
                "filename": file.name,
                "ext": Path(file.name).suffix.lower().lstrip("."),
                "original_bytes": data,
                "annotated_bytes": buf.tobytes(),
                "summary": summary,
            }

        suffix = Path(file.name).suffix.lower() or ".mp4"
        src = tmp_dir / f"input{suffix}"
        dst = tmp_dir / "output.mp4"
        src.write_bytes(data)
        model = _cached_model()

        def on_progress(done, total_hint):
            if total_hint:
                bar.progress(min(done / total_hint, 1.0))
                status.text(f"Processing frame {done} / {total_hint}")
            else:
                status.text(f"Processing frame {done}")

        summary = process_video(model, src, dst, CONF, IOU, IMGSZ,
                                max_frames=limit, progress_cb=on_progress)
        return {
            "kind": "video",
            "filename": file.name,
            "ext": Path(file.name).suffix.lower().lstrip("."),
            "original_bytes": data,
            "annotated_bytes": dst.read_bytes(),
            "summary": summary,
        }


# ===================================================================
# Page
# ===================================================================
CSS = """
<style>
.stApp { font-family: "Inter", "Segoe UI", sans-serif; }
.hero {
  background: linear-gradient(135deg, #0f2027 0%, #0b1220 55%, #10322e 100%);
  border: 1px solid rgba(45,212,191,.35);
  border-radius: 18px;
  padding: 1.8rem 2.2rem;
  box-shadow: 0 0 34px rgba(45,212,191,.12);
  margin: .4rem 0 1rem;
}
.hero h1 { margin: 0 0 .3rem; font-size: 2rem; color: #eef6f5; }
.hero p { margin: 0; color: #9fb0c3; }
.badge {
  display: inline-block; margin: .7rem .4rem 0 0; padding: .25rem .85rem;
  border-radius: 999px; font-size: .85rem; color: #7ee7dc;
  background: rgba(45,212,191,.10); border: 1px solid rgba(45,212,191,.40);
}
.card {
  background: #111c30; border: 1px solid rgba(148,163,184,.18);
  border-radius: 14px; padding: .7rem .9rem; margin: .4rem 0 .8rem;
}
.muted { color: #93a4b8; font-size: .85rem; }
.pill {
  display: inline-block; margin: .2rem .35rem .2rem 0; padding: .28rem .9rem;
  border-radius: 999px; font-size: .85rem; font-weight: 600;
}
.pill-green { color: #4ade80; background: rgba(34,197,94,.14); border: 1px solid rgba(34,197,94,.45); }
.pill-red   { color: #fb7185; background: rgba(244,63,94,.14);  border: 1px solid rgba(244,63,94,.45); }
.pill-blue  { color: #60a5fa; background: rgba(59,130,246,.14); border: 1px solid rgba(59,130,246,.45); }
div[data-testid="stMetric"] {
  background: #111c30; border: 1px solid rgba(148,163,184,.18);
  border-radius: 12px; padding: .55rem .8rem;
}
footer { color: #7d8ea6; font-size: .82rem; }
</style>
"""

FRAME_LIMITS = {
    "All frames (up to 900)": 900,
    "600 frames": 600,
    "300 frames": 300,
    "150 frames": 150,
}


def main():
    st.set_page_config(page_title="Helmet & Licence Detection",
                       page_icon="🚗", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    render_sidebar()

    st.markdown(
        f'<div class="hero"><h1>Helmet &amp; Licence Detection</h1>'
        f"<p>Upload a traffic photo or video — the model draws helmets and "
        f"licence plates side by side.</p>"
        f'<span class="badge">conf {CONF}</span>'
        f'<span class="badge">IoU {IOU}</span>'
        f'<span class="badge">imgsz {IMGSZ}</span></div>',
        unsafe_allow_html=True,
    )

    with st.form("analyse_form"):
        uploaded = st.file_uploader(
            "Photo or video",
            type=sorted(e.lstrip(".") for e in IMAGE_EXTS | VIDEO_EXTS),
            help="Images: jpg, jpeg, png, bmp, webp · Videos: mp4, mov, avi, "
                 "mkv, webm · max 200 MB",
        )
        limit_label = st.selectbox(
            "Frame limit (video only)",
            list(FRAME_LIMITS),
            help="Only applies to videos; images are always processed fully.",
        )
        submitted = st.form_submit_button("Analyse", type="primary")

    if submitted:
        if uploaded is None:
            st.warning("Upload a photo or video first.")
        else:
            data = uploaded.getvalue()
            try:
                kind = validate_upload(uploaded.name, len(data))
                limit = FRAME_LIMITS[limit_label]
                key = hashlib.sha256(data).hexdigest()
                key = f"{key}|{CONF}|{IOU}|{IMGSZ}|{limit}"

                cached = st.session_state.get("result")
                if cached is not None and cached.get("key") == key:
                    pass  # same file + settings already processed: reuse, no work
                else:
                    st.session_state.pop("result", None)  # drop stale result
                    bar = st.progress(0)
                    status = st.empty()
                    with st.spinner("Running the model..."):
                        result = process_upload(uploaded, kind, limit, bar,
                                                status)
                    bar.progress(1.0)
                    bar.empty()  # don't leave a full bar above the results
                    status.empty()
                    result["key"] = key
                    st.session_state["result"] = result
            except FileNotFoundError as exc:
                st.error(str(exc))
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:  # model/codec failures: friendly, no crash
                st.error(f"Processing failed: {exc}")

    result = st.session_state.get("result")
    if result is not None:
        st.divider()
        if result["kind"] == "image":
            render_image_result(result)
        else:
            render_video_result(result)

    st.markdown(
        "<footer>Helmet &amp; Licence Detection · Youssif Khaled — "
        "DOTPY Academy · processing runs locally in this session</footer>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
