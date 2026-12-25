# Helmet & Licence Detection — YOLO11s Traffic-Safety Object Detection

Real-time-style detection of rider helmet status and licence plates from traffic images and video.
**Author:** Youssif Khaled — DOTPY Academy, Object Detection Final Project.

## 1. Problem & Solution

Traffic safety needs automatic checks: is the rider wearing a helmet, and can the vehicle be identified by its plate?
This project detects three classes in one pass:

| Class id | Class name |
|---|---|
| 0 | `With Helmet` |
| 1 | `Without Helmet` |
| 2 | `licence` |

- **Detection, not classification:** every image can contain any mix of riders and plates at different locations; the model returns a bounding box + class + confidence per object.
- **Transfer learning:** YOLO11s pretrained on COCO (`yolo11s.pt`), fine-tuned on the helmet dataset (imgsz 640, batch 16, max 120 epochs, patience 30, seed 0).
- Trained weights are committed at [`model/best.pt`](model/best.pt) (19.2 MB), so evaluation and demo run without retraining.

## 2. Results

All numbers from [`results/metrics.json`](results/metrics.json) (conf 0.001, IoU 0.7, imgsz 640, `model/best.pt`). The P/R columns are Ultralytics max-F1 operating points (`box.mp`/`box.mr`), not fixed-confidence values; per-confidence P/R is in the threshold sweep.

### Overall metrics

| Split | Images / instances | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| valid | 309 / 530 | 0.8587 | 0.8040 | 0.8437 | 0.4898 |
| test | 154 / 237 | 0.8012 | 0.7435 | 0.7969 | 0.4573 |
| test_clean | 148 / 217 | 0.7915 | 0.7216 | 0.7779 | 0.4460 |

`test_clean` = test split minus the 6 images whose base-stem collides with train (leakage guard).

### Per-class test metrics

| Class | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| With Helmet | 0.7153 | 0.7632 | 0.8060 | 0.4763 |
| Without Helmet | 0.7756 | 0.6438 | 0.6961 | 0.3045 |
| licence | 0.9127 | 0.8235 | 0.8886 | 0.5912 |

### Interpretation

- **Weakest class is `Without Helmet`:** test recall 0.644 and mAP@0.5 0.696 — the class that matters most for safety is the hardest.
- **Strongest class is `licence`:** test mAP@0.5 0.889 (large, high-contrast boxes).
- **Full test is mildly optimistic:** test mAP@0.5 0.797 vs test_clean 0.778 — removing the 6 near-duplicate train↔test stems drops the score by 0.019.
- **Best epoch 48:** val mAP@0.5 0.843 / mAP@0.5:0.95 0.488 ([`results/train/results.csv`](results/train/results.csv)); full run early-stopped at epoch 78 after 15.15 min.
- **Demo conf 0.35:** F1 0.820 vs sweep best 0.832 at 0.45, but higher recall (0.830 vs 0.809) and higher `Without Helmet` recall (0.718 vs 0.687) — safety favours catching a no-helmet rider over reviewing a false alarm.

Full breakdown, threshold sweep and confusion matrix: [`results/findings.md`](results/findings.md), plots in [`results/plots/`](results/plots/).

## 3. Demo

[`demo/demo_video.mp4`](demo/demo_video.mp4) — annotated output of clip `gettyimages-470077914-640_adpp.mp4` (offline file processing, **not** a live camera feed):

- 317 frames, 768×432 @ 24 fps (13.2 s)
- 760 detections total: `With Helmet` 585, `licence` 106, `Without Helmet` 69 (detections in 306/317 frames)
- Pipeline speed 33.7 FPS (decode + inference + draw + encode), 9.42 s wall for the whole clip
- Inference alone: 25.07 ms mean / 20.78 ms median per frame on NVIDIA RTX 5060 Ti 16 GB
- conf 0.35, IoU 0.45, imgsz 640

Stats: [`results/demo_stats.json`](results/demo_stats.json) — sample frames: [`results/demo_frames/`](results/demo_frames/).

## 4. Dataset

**Roboflow Universe — Helmet and no helmet rider detection v6 (Balanced)**
<https://universe.roboflow.com/gw-khadatkar-and-sv-wasule/helmet-and-no-helmet-rider-detection/dataset/6>
Licence **CC BY 4.0** — attribution: **Wasule S.V and Khadatkar G.W**.

1533 images / 2502 boxes total:

| Split | Images | Boxes | With Helmet | Without Helmet | licence |
|---|---|---|---|---|---|
| train | 1070 | 1735 | 582 | 573 | 580 |
| valid | 309 | 530 | 196 | 163 | 171 |
| test | 154 | 237 | 79 | 73 | 85 |
| **total** | **1533** | **2502** | **857** | **809** | **836** |

**Not redistributed in git** (`data/` is gitignored). To set up: export the dataset in **YOLOv11** format from Roboflow and place it at `data/dataset/`, keeping `data/dataset/data.yaml` with `train` / `valid` / `test` pointing at the image+label directories (labels are YOLO txt files in the sibling `labels/` folders).

**Known weaknesses** (audit: [`results/data_audit.json`](results/data_audit.json)):

- 9 empty label files (8 train, 1 test) — kept as background/negative images.
- 1 exact duplicate across train↔valid (byte-identical).
- 13 near-duplicate base-stem collisions, 6 of them train↔test → a `test_clean` subset is used alongside the full test.
- Many small objects (median box ~50×87 px for `Without Helmet` at 640 scale); image widths 170–6144 px.
- Daylight street photos with strong colour bias — little night/low-light coverage.

## 5. Repository Structure

```
README.md                      this file
SRS_Documentation.pdf          SRS (14 parts), rendered from HTML
srs/SRS_Documentation.html     SRS source
notebook.ipynb                 executed end-to-end notebook (imports src/)
requirements.txt               pinned runtime + notebook deps
app.py                         Streamlit web app (upload -> annotated output)
.streamlit/config.toml         Streamlit dark theme + 200 MB upload limit
model/best.pt                  trained YOLO11s weights (committed)
src/
  config.py                    central paths + training/inference constants
  data_check.py                dataset + environment audit -> results/data_audit.json
  train.py                     training (--smoke / full)
  evaluate.py                  valid/test/test_clean metrics, sweep, plots
  predict_unseen.py            inference on all 154 test images + video frames
  demo_video.py                annotated video + FPS stats
results/
  data_audit.json              dataset audit
  metrics.json                 all evaluation metrics
  plots/                       PR/F1 curves, confusion matrices, train curve
  train/                       results.csv, args.yaml, summary.json, results.png
  unseen_predictions/          predictions.json + annotated examples
  failure_analysis.md          4 failure cases + negative case
  findings.md                  evaluation findings
  demo_stats.json              demo timing/detection stats
  demo_frames/                 3 sample demo frames
demo/demo_video.mp4            annotated demo video
```

Local-only (gitignored, not in the repo): `data/`, `videos/input/`, `runs/`.

## 6. Setup

- **Python 3.11** (verified 3.11.9, Windows 11).
- Install dependencies from the project root (Windows PowerShell):

```powershell
pip install -r requirements.txt
```

- **GPU optional.** CUDA GPU is recommended and was verified on an NVIDIA RTX 5060 Ti 16 GB with torch cu128; CPU works but is slower.
- **Dataset:** place the Roboflow YOLOv11 export at `data/dataset/` (see Dataset section).
- **Videos:** put input clips in `videos/input/` for the demo script.
- Run every command below **from the project root** in Windows PowerShell.

## 7. How to Run

```powershell
# 1. Dataset + environment audit (writes results/data_audit.json)
python src/data_check.py

# 2. Quick smoke training (5 epochs) to verify the pipeline
python src/train.py --smoke

# 3. Full training (recorded: 15.15 min, early-stopped at epoch 78 on RTX 5060 Ti;
#    output runs/detect/helmet_yolo11s, best weights copied to model/best.pt)
python src/train.py

# 4. Evaluation on valid / test / test_clean + threshold sweep
#    (writes results/metrics.json and results/plots/)
python src/evaluate.py

# 5. Unseen predictions on all 154 test images + video frames
#    (writes results/unseen_predictions/)
python src/predict_unseen.py

# 6. Annotated video demo (writes demo/demo_video.mp4 + results/demo_stats.json)
python src/demo_video.py
```

Notebook (re-executes all cells in place; or just open `notebook.ipynb`):

```powershell
python -m nbconvert --to notebook --execute --inplace notebook.ipynb
```

Optional SRS rebuild (HTML → PDF with Edge headless):

```powershell
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless --print-to-pdf="SRS_Documentation.pdf" "srs\SRS_Documentation.html"
```

`model/best.pt` is already committed, so steps 4–6 run **without** retraining (steps 1–3 are for full reproduction).

## 8. Streamlit Web App

Local web GUI in [`app.py`](app.py) (theme/limits in [`.streamlit/config.toml`](.streamlit/config.toml)); no cloud deployment is set up or claimed.

```powershell
streamlit run app.py
```

- **Features:** upload one photo or video, view original vs annotated side by side, per-class counts and timing metrics, download the annotated file. Thresholds come from [`src/config.py`](src/config.py): conf 0.35, IoU 0.45, imgsz 640.
- **Required model file:** `model/best.pt` must exist (already committed).
- **Upload formats:** images `.jpg .jpeg .png .bmp .webp`; videos `.mp4 .mov .avi .mkv .webm`. Max 200 MB per file (`.streamlit/config.toml` `server.maxUploadSize`).
- **Video limits:** at most 900 frames per run (selectable 150/300/600/900 in the form). Output is annotated MP4 **without audio** — input audio is dropped. Codec `avc1` (H.264) with `mp4v` fallback; `mp4v` playback varies by browser, the download always works.
- **Privacy:** processing runs locally in your session; files are not sent to any external server.

## 9. Results Reproduction Notes

- Random seed **0** everywhere (`src/config.py`); all metrics come from a **single training run** on the RTX 5060 Ti 16 GB.
- Outputs land in committed paths: `results/metrics.json`, `results/plots/`, `results/train/`, `results/unseen_predictions/`; raw training runs go to `runs/` (gitignored).
- The notebook re-runs the validation evaluation (~21 s) and asserts the metrics match `results/metrics.json` with zero diff.

## 10. Failure Analysis

Details and evidence: [`results/failure_analysis.md`](results/failure_analysis.md). Summary of unseen test predictions (154 images → 268 predictions at conf 0.35, 37 missed GT boxes, 9 images with zero detections):

- **Tiny objects:** heads and plates of 7–18 px are missed (`Cars146`, `Cars277`, `BikesHelmets462`) — far below the median training box size.
- **Vintage black & white photo:** total miss (`BikesHelmets540`) — off-distribution monochrome image with soft caps instead of helmets.
- **Dense back-view riders:** 3 `Without Helmet` heads missed on a watermarked street photo (`1-63-`), only the large foreground plate detected.
- **Empty-label negative image:** duplicate conflicting boxes on one head — `Without Helmet 0.4367` + `With Helmet 0.3916` (`BikesHelmets326`).

## 11. Limitations & Future Improvements

- `Without Helmet` recall is the lowest (0.644 on test) — the safety-critical class needs more data.
- Tiny/distant objects (plates, heads under ~20 px) are reliably missed at imgsz 640.
- Dataset bias: daylight street scenes, strong colour dependence; no night/low-light coverage.
- Leakage caveat: 6 train↔test near-duplicates make the full test slightly optimistic (use `test_clean`).
- Demo is offline video processing, not a live webcam stream.
- Next steps: more `Without Helmet` + low-light data; higher `imgsz` or a tiny-object/tiled strategy; multi-object tracking for video; label cleanup (empty labels, conflicting boxes); compare model sizes (yolo11n/s/m).

## 12. Deliverables

| Brief item | Where |
|---|---|
| SRS document | [`SRS_Documentation.pdf`](SRS_Documentation.pdf) (source: [`srs/SRS_Documentation.html`](srs/SRS_Documentation.html)) |
| Notebook | [`notebook.ipynb`](notebook.ipynb) (executed, 0 errors) |
| Dataset documentation | this README + SRS |
| Model weights | [`model/best.pt`](model/best.pt) |
| Evaluation results | [`results/`](results/) (`metrics.json`, `plots/`, `findings.md`) |
| Unseen test predictions | [`results/unseen_predictions/`](results/unseen_predictions/) |
| Demo video | [`demo/demo_video.mp4`](demo/demo_video.mp4) |
| README | this file |

Repository: <https://github.com/YoussifKhaled77/helmet-licence-detection> (private while building — switch to public before sharing).

## 13. Credits & Licence

- Dataset: *Helmet and no helmet rider detection v6 (Balanced)* by **Wasule S.V and Khadatkar G.W**, Roboflow Universe, licensed **CC BY 4.0** — <https://universe.roboflow.com/gw-khadatkar-and-sv-wasule/helmet-and-no-helmet-rider-detection/dataset/6>.
- Model: YOLO11s (Ultralytics), COCO-pretrained weights.
