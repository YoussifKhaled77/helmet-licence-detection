# Failure analysis — T-006 unseen predictions (2026-12-23)

Protocol: `model/best.pt`, conf 0.35, iou 0.45, imgsz 640 (`src/config.py`).
GT vs prediction matching: greedy, confidence-ordered, IoU >= 0.5 (same code path as
`src/predict_unseen.py match_boxes`). Numbers below come from
`results/unseen_predictions/predictions.json`; images were read visually where noted.
**Observed** = counted from JSON / seen in the annotated image. **Hypothesis** = cause,
not proven.

## Overall (154 test images)
- **Observed:** 268 predictions total, 1.7403/img; per-class pred vs GT: With Helmet 99/79,
  Without Helmet 83/73, licence 86/85. GT totals match `results/data_audit.json` (79/73/85).
- **Observed:** 37 GT boxes unmatched (missed), 14 wrong-class predictions, 68 extra
  (false-positive) predictions; 24 images have >=1 missed GT box, 11 have a wrong-class
  box, 41 have extra boxes; 22 images have a GT class with zero predictions.
- **Observed:** 9 test images get zero detections at conf 0.35; lowest confidence kept
  anywhere is 0.3593; 27 detections sit in the borderline band [0.35, 0.45).
- **Observed:** 1 empty-label image exists (BikesHelmets326) — treated as negative.

## Selected examples (10, `results/unseen_predictions/selected/`)
| file | GT counts | pred counts | verdict |
|---|---|---|---|
| BikesHelmets247_png.rf.abfc8e3bfa181f570d240aa38da75f79.jpg | WH 4 | WH 4 | easy, all matched IoU 0.70-0.84, conf 0.753-0.776 |
| BikesHelmets616_png.rf.955e676b5a26ab7232bea90580415ab9.jpg | WH 4 | WH 4 | easy, all matched IoU 0.65-0.84, conf 0.709-0.815 |
| 1-62-_jpg.rf.fbb0985aa7130c36ed9300cedcb413bf.jpg | WH 10, NH 4 | WH 8, NH 3, lic 5 | dense: 4 missed, 1 wrong-class, 6 extra |
| 1-5-_jpeg.rf.be2dc2f6ff6d1ce03547f76d9d843619.jpg | WH 2, NH 7 | WH 2, NH 5 | dense small riders: 2 missed GT (IoU <= 0.05) |
| 1-63-_jpg.rf.dcd2bbba7df42e9ed42998e6d51179f6.jpg | NH 3 | lic 1 | failure: all 3 helmets missed, 1 extra licence |
| Cars146_png.rf.d4543970f9262985f6c5df66a32ab499.jpg | lic 4 | lic 3, WH 1 | failure: 3 missed tiny plates + 1 FP helmet |
| Cars277_png.rf.5002e0da0178ae131a9540dfa3a55ab0.jpg | lic 4 | lic 1 | failure: 3 missed tiny plates (best IoU 0.00) |
| BikesHelmets462_png.rf.ea78e5a9778270381ff518f2ef62c529.jpg | WH 2 | NH 2 | failure: both missed (best IoU 0.00), 2 extra |
| BikesHelmets540_png.rf.4e7866b0179810c693ce651c3783b09b.jpg | NH 2 | (none) | failure: total miss, 0 detections |
| BikesHelmets326_png.rf.0a85ce02f7f9ba1f7fbf02f3fc5de15c.jpg | (empty) | NH 0.4367, WH 0.3916 | negative image, 2 duplicate conflicting FPs |

Visually verified by reading the annotated file: all rows above except
BikesHelmets616 (numbers only). Class names in every selected annotation are from
{With Helmet, Without Helmet, licence}.

## Failure cases (>= 2 required; 4 given)

### F1 — `1-63-_jpg...jpg`: 3 helmets missed, 1 stray licence
- **Observed:** GT = 3 Without Helmet boxes (xyxy 1189x281, 886x375, 1011x460 on a
  2048x1363 image). Predictions = only `licence 0.3715` at [1397,893,1588,1012].
  Best IoU between any GT head and that box: 0.00.
- **Observed (image):** congested street photo with iStock watermarks; the GT heads are
  distant riders seen from behind; the only detected plate is the large foreground plate.
- **Hypothesis:** heads are small (~50-130 px at 2048 wide) and back-facing, plus
  watermark clutter; head scores likely fell below the conf 0.35 floor (no boxes below
  0.35 are recorded), so the riders vanish while the one large, high-contrast plate passes.

### F2 — `BikesHelmets540...jpg`: total miss (0 detections)
- **Observed:** GT = 2 Without Helmet boxes at [78,12,144,96] and [174,47,218,108]
  (300x429 image, areas 5544 / 2683 px). Predictions = none at conf 0.35.
- **Observed (image):** black-and-white vintage photograph of two people on a motorcycle,
  wearing soft caps rather than modern helmets; no boxes drawn on the annotation.
- **Hypothesis:** monochrome, vintage, unusual headgear — far from the colour street-photo
  training distribution — suppresses both helmet classes below threshold. (Dataset has
  only this style of image in view; not proven.)

### F3 — `BikesHelmets462...jpg`: wrong locations, class disagreement
- **Observed:** GT = 2 With Helmet at [97,24,114,42] (305 px) and [174,33,184,44]
  (110 px). Predictions = 2 Without Helmet at [22,30,41,51] (0.5776) and
  [239,22,262,48] (0.5196). Best GT-pred IoU = 0.00, so both GT are "missed" and both
  predictions "extra".
- **Observed (image):** seaside promenade; heads are ~10-18 px; the drawn boxes sit on
  pedestrians/cyclists that do not overlap the annotated heads.
- **Hypothesis:** tiny heads plus box-placement jitter at that scale (a few pixels of
  offset drops IoU below 0.5); the With/Without Helmet labels may also disagree because
  bare heads at 10 px are ambiguous. GT label correctness is not verifiable from pixels
  at this size — flagged as unverified.

### F4 — `Cars146...jpg` / `Cars277...jpg`: tiny licence plates missed
- **Observed (Cars146):** GT 4 licence plates, areas 216/234/168/180 px (7-11 px tall).
  Predicted: licence 0.5067, 0.4366, 0.4337 + `With Helmet 0.3593` FP at [304,236,325,258].
  GT plates [53,188,77,195] and [110,193,128,203] have best IoU 0.00.
- **Observed (Cars277):** GT 4 licence plates, areas 167/132/162/74 px. Only
  `licence 0.4472` at [46,215,74,226] (IoU 0.55 with GT0); GT1-GT3 best IoU 0.00.
- **Observed (image, Cars146):** dense traffic jam with watermarks; annotated plates are
  on distant cars and are only a few pixels tall.
- **Hypothesis:** plates under ~10 px at 640-scale inference are below what the model
  learned (audit: licence median box 100x106 px at 640), so only the largest/closest
  plates survive conf 0.35. The `With Helmet 0.3593` box in Cars146 is a low-confidence
  FP on non-rider structure — visible in the annotation as the `With...` label at right.

### Negative case — `BikesHelmets326...jpg`
- **Observed:** GT label file is empty. Predictions: `Without Helmet 0.4367`
  [112,7,195,78] and `With Helmet 0.3916` [115,8,197,79] — two nearly identical boxes
  with conflicting labels (IoU between them ~0.93).
- **Observed (image):** a rider on a green sportbike wearing a green full-face helmet.
- **Hypothesis:** duplicate NMS-surviving boxes with opposite labels indicate the two
  helmet classes fire on the same head; the Without Helmet label is likely wrong here,
  and the empty GT may itself be an annotation gap (unverified — raw label left untouched
  per project rules).

## Video middle frames (`results/unseen_predictions/video_frames/`)
- **Observed (JSON):** gettyimages-2232838082 frame 637: licence x2 (0.7503, 0.5924);
  gettyimages-467826469 frame 364: 0 detections; gettyimages-470077914 frame 158:
  With Helmet 0.7541 + licence 0.4260.
- **Unverified:** the three annotated frames were not visually read (image-read tooling
  returned mismatched files repeatedly); no pixel-level claims are made about them.

## What this means for later SRS/README
- Recall gaps concentrate on small/distant objects (heads, plates) and off-distribution
  photos (B&W vintage), consistent with test recall 0.744 and Without Helmet R 0.644
  (`results/metrics.json`).
- conf 0.35 keeps 27 borderline detections [0.35, 0.45) and drops everything below;
  9 images end with zero boxes — a documented trade-off of the sweep pick.
