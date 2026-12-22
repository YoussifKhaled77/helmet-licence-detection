# Findings — T-005 evaluation (facts, 2026-12-22)

## Training summary
- yolo11s COCO-pretrained, imgsz 640, batch 16, max 120 epochs, patience 30, seed 0; early-stopped at epoch 78 after 15.15 min on RTX 5060 Ti 16 GB.
- Best epoch 48: val mAP50 0.843 / mAP50-95 0.488 (results/train/summary.json).
- Dataset: train 1070 img / 1735 boxes, valid 309 / 530, test 154 / 237; 9 empty labels; image sizes 170-6144 px (median 400x303); 1 exact duplicate (train<->valid only); 6 train<->test near-duplicate stems.

## Overall metrics (model/best.pt, conf 0.001, iou 0.7, imgsz 640)
| split | images / instances | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| valid | 309 / 530 | 0.859 | 0.804 | 0.844 | 0.490 |
| test | 154 / 237 | 0.801 | 0.744 | 0.797 | 0.457 |
| test_clean | 148 / 217 | 0.792 | 0.722 | 0.778 | 0.446 |

## Per-class P / R / mAP50 / mAP50-95
| class | valid | test | test_clean |
|---|---|---|---|
| With Helmet | 0.809/0.837/0.848/0.528 | 0.715/0.763/0.806/0.476 | 0.704/0.763/0.809/0.472 |
| Without Helmet | 0.792/0.678/0.740/0.324 | 0.776/0.644/0.696/0.305 | 0.741/0.569/0.632/0.271 |
| licence | 0.975/0.897/0.943/0.618 | 0.913/0.824/0.889/0.591 | 0.929/0.833/0.893/0.596 |

- Weakest class is Without Helmet on every split (test_clean recall 0.569, mAP50 0.632); licence is strongest everywhere.
- test_clean mAP50 is 0.019 below full test (0.778 vs 0.797): removing the 6 train<->test stem collisions lowers the score, so the full test is mildly optimistic.

## Threshold sweep (valid, iou 0.7, plots from each conf run)
| conf | 0.25 | 0.30 | 0.35 | 0.45 | 0.50 |
|---|---|---|---|---|---|
| P | 0.751 | 0.777 | 0.810 | 0.856 | 0.875 |
| R | 0.838 | 0.830 | 0.830 | 0.809 | 0.793 |
| F1 | 0.792 | 0.803 | 0.820 | 0.832 | 0.832 |

- Chosen demo conf 0.35: F1 0.820 vs best 0.832 at 0.45 (gap 0.012), overall recall 0.830 vs 0.809, Without Helmet recall 0.718 vs 0.687. Trade-off: safety favors recall because a missed no-helmet rider costs more than a false alarm needing review.

## Confusion matrix (val run, conf 0.001)
- Observed (results/plots/val_confusion_matrix_normalized.png): diagonal 0.59 / 0.58 / 0.98 (With Helmet / Without Helmet / licence); missed-GT row 0.02 / 0.07 / 0.02; false-positive column 0.29 / 0.49 / 0.22 of 3039 low-confidence FP boxes.
- Hypothesis: matrix matching is class-agnostic IoU > 0.45, so conf 0.001 junk boxes steal GT matches and depress the helmet diagonals. Observed support: raw matrix at conf 0.30 has diagonal 170/196, 115/163, 155/171 (0.867 / 0.706 / 0.906).
