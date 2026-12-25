"""Central project constants.

Importing this module has no side effects: it only computes paths and values.
Every script in src/ imports its settings from here so they stay in one place.
"""

from pathlib import Path

# --- Paths ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def repo_relative(path) -> str:
    """POSIX path relative to PROJECT_ROOT; basename only when outside.

    Keeps absolute local paths out of tracked reports (privacy hygiene).
    """
    p = Path(path)
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.name

DATASET_DIR = PROJECT_ROOT / "data" / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
VIDEOS_INPUT_DIR = PROJECT_ROOT / "videos" / "input"
RESULTS_DIR = PROJECT_ROOT / "results"
DEMO_DIR = PROJECT_ROOT / "demo"
MODEL_DIR = PROJECT_ROOT / "model"
BEST_MODEL_PATH = MODEL_DIR / "best.pt"  # final trained weights (kept in git)

# --- Dataset -------------------------------------------------------------
CLASS_NAMES = ["With Helmet", "Without Helmet", "licence"]
NC = len(CLASS_NAMES)
SPLITS = ("train", "valid", "test")

# --- Training (approved settings) ---------------------------------------
MODEL = "yolo11s.pt"  # COCO-pretrained checkpoint, downloaded once by ultralytics
IMGSZ = 640
BATCH = 16
EPOCHS = 120
PATIENCE = 30
SEED = 0
WORKERS = 4

# --- Demo / inference defaults ------------------------------------------
IOU = 0.45
CONF = 0.35  # sweep pick: F1 0.8201 vs best 0.8322 at 0.45, higher no-helmet recall (see results/metrics.json demo_conf)
