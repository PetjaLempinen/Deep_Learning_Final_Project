# Milestone 3 – Finding the Yoshi mug with YOLO

**Author:** Valtteri Toivonen (Member 4) · Deep Learning 2026 Final Project, Turku UAS

> a pretrained YOLO11n detector, fine-tuned on our 160 training photos,
> finds the Yoshi mug in **all 15** test photos where it is present and draws **no boxes** on any of the
> 15 photos without it, but its boxes are not always tight. 

<p align="center">
  <img src="predictions/test_conf025/s06_pos_004.jpg" height="300" alt="Far balcony shot, mug detected with confidence 0.74">
  <img src="predictions/test_conf025/s16_pos_003.jpg" height="300" alt="Door threshold, mug detected">
  <img src="predictions/test_conf025/s07_pos_003.jpg" height="300" alt="Stovetop, mug detected">
</p>
<p align="center"><i>Test-set detections at confidence ≥ 0.25 (balcony far shot, door threshold, stovetop).</i></p>

---

## 1. The task

The CNN in Milestone 2 answers **"is the mug in the picture?"** (one yes/no per image).
YOLO has to answer **"where is it?"**: it outputs a box and a confidence score for every mug it finds.

| | |
|---|---|
| Target | One specific green Yoshi mug (class ID `0`, `yoshi_mug`) |
| Data | Milestone 1 dataset, same split as the CNN: **160 train / 30 val / 30 test**, half positive and half negative in each |
| Split rule | Whole photo sessions stay in one split, so no near-duplicates leak into val or test |
| Hard negatives | Other mugs (including the green Moomin mug), green objects, the same scenes with the mug removed |

## 2. Pipeline

| Step | What | Where |
|---|---|---|
| 1. Check the data | Image/label pairs match, class ID is 0, boxes are normalised to [0, 1], negatives have empty label files, counts are 80/80, 15/15, 15/15, no image or photo session appears in two splits | `01_yolo_validation.ipynb` |
| 2. Smoke test | 1 epoch only, to check that the pipeline runs before the long run (results are meaningless and not used) | `02_yolo_training.ipynb` → `results/smoke_test/` |
| 3. Train | Fine-tune YOLO11n from COCO-pretrained weights | `results/yolo11n_baseline/` |
| 4. Compare | Train the larger YOLO11s with identical settings | `results/yolo11s_comparison/` |
| 5. Select | Pick the final model **using validation only** | `weights/best.pt` |
| 6. Test once | Evaluate the selected model on the held-out test set, one time | `results/test_eval/`, `results/test_metrics.json` |
| 7. Inspect | Look at hits, false detections and loose boxes | `predictions/` |

Only train and val were used for training and model selection. The test set was opened once, at step 6.

## 3. Training setup

| Setting | Value |
|---|---|
| Model | **YOLO11n**, fine-tuned from `yolo11n.pt` (COCO-pretrained) |
| Library | Ultralytics 8.4.230, PyTorch 2.15.0+cpu, Python 3.12.0 |
| Hardware | CPU only (AMD Ryzen 5 7600X), Windows 11 |
| Epochs | max 50, early stopping with `patience=15` → stopped at epoch 47, best epoch 32 |
| Image size / batch | 640 / 16 |
| Seed / workers | 42 / 0 |
| Augmentation | Ultralytics defaults (mosaic, flips, HSV, scale), training images only |
| Best-epoch criterion | Validation fitness (mAP50-95) |
| Training time | 16.3 min |

<p align="center">
  <img src="results/yolo11n_baseline/results.png" width="800" alt="YOLO11n training curves">
</p>
<p align="center"><i>Training curves. Losses go down and validation mAP50 reaches 1.0 by about epoch 15; mAP50-95 keeps improving until about epoch 32.</i></p>

## 4. Model selection (validation set only)

**Rule, fixed before the comparison run:** pick the higher validation mAP50-95. If the two models are within 0.02, keep the smaller one.

| Model | Parameters | Best epoch | Val mAP50 | Val mAP50-95 | Training time | Inference / image (CPU) |
|---|---|---|---|---|---|---|
| **YOLO11n** | 2.6 M | 32 | 1.000 | 0.824 | 16.3 min | ~18 ms |
| YOLO11s | 9.4 M | 32 | 1.000 | 0.831 | 34.7 min | ~43 ms |

The difference (0.007) is within noise on 15 positive validation images, so **YOLO11n was kept**: it is
3.6× smaller and about 2.4× faster at the same accuracy.

Final model on validation: precision 0.996, recall 1.000, mAP50 1.000, mAP50-95 0.824.

## 5. Held-out test results (evaluated once)

| Metric | Validation | **Test** |
|---|---|---|
| Precision | 0.996 | **0.879** |
| Recall | 1.000 | **1.000** |
| mAP@0.5 | 1.000 | **0.992** |
| mAP@0.5:0.95 | 0.824 | **0.651** |

**Evaluation settings:** `model.val(split="test")` with Ultralytics defaults: `imgsz=640`, `conf=0.001`, NMS `iou=0.7`.
The very low confidence threshold is deliberate. It keeps weak boxes so the whole precision–recall curve
can be computed. It is not the threshold you would use in practice, and it is why precision looks lower here
than in the examples below.

**How detection is scored:** a predicted box counts as correct only if it has the **right class** *and* it
**overlaps the true box enough** (IoU ≥ 0.5 for mAP@0.5; averaged over IoU 0.5–0.95 for mAP@0.5:0.95).
A model that "sees" the mug but boxes the wrong area is wrong.

<p align="center">
  <img src="results/test_eval/BoxPR_curve.png" width="520" alt="Test precision-recall curve">
</p>

> **Note on `results/test_eval/confusion_matrix.png`:** it shows 15 correct mug boxes and 34 "mug on background"
> boxes. Those 34 are the very weak boxes kept by `conf=0.001`. At the practical threshold of 0.25 there are
> none (section 6). The matrix counts boxes, not images.

## 6. What the model gets right and wrong

Test set, run with `predict.py` at the practical threshold `conf=0.25`:

| Outcome | Count |
|---|---|
| Positive images with exactly one correct box | **15 / 15** |
| Missed targets | **0** |
| Duplicate boxes | **0** |
| Negative images with a false detection | **0 / 15** (including the hard negatives: other mugs and the green Moomin mug) |

There were **no missed targets**, so the failures worth showing are a false detection at a very low threshold
and boxes that are in the right place but not tight.

### False detection (only at a very low threshold)

<img src="predictions/false_detections/s16_neg_004.jpg" height="320" align="right" alt="False detection on a door edge, confidence 0.11">

When the threshold is lowered to `conf=0.01`, one false detection appears: **`s16_neg_004`, confidence 0.11**,
on a pale door edge. It is **not** on either of the other mugs in the scene. It disappears at any usual threshold.

<br clear="right">

### Loose boxes (green = ground truth, red = prediction)

| `s07_pos_001`, IoU 0.55 | `s16_pos_002`, IoU 0.56 |
|---|---|
| <img src="predictions/box_comparison/s07_pos_001_gt_green_pred_red.jpg" height="320"> | <img src="predictions/box_comparison/s16_pos_002_gt_green_pred_red.jpg" height="320"> |
| The prediction extends into the mug's **reflection** on the glossy stovetop. | The **ground-truth** box covers only the upper part of the mug; the prediction is closer to correct. This is probably an annotation error. Test labels were **not** changed after seeing test results. |

These loose boxes are why **mAP@0.5:0.95 (0.651) is much lower than mAP@0.5 (0.992)**: the mug is
found every time, but the strict IoU thresholds punish boxes that are not tight.

More examples: `predictions/box_comparison/` (5 lowest-IoU test boxes) and `predictions/test_conf025/` (all 30 test images).

## 7. Limitations

- **Small test set:** only 15 positive test images, so a single box moves the metrics noticeably.
- **Localisation is the weak point:** test boxes are the smallest in the dataset (far balcony shots), and reflective surfaces confuse the box edges.
- **Possible label noise:** `s16_pos_002` (see above).
- **One camera, one home:** all photos come from one phone and one apartment. Other cameras, lighting and places are untested.
- **Validation saturates:** val mAP50 hit 1.000, so validation can barely tell models apart. That is why the n vs s comparison used mAP50-95.

## 8. Detection vs. CNN classification

| | CNN (Milestone 2) | YOLO (Milestone 3) |
|---|---|---|
| Question | Is the mug in the image? | Where is each mug? |
| Output | One probability per image | Box + class + confidence per object |
| Labels needed | Image-level 0/1 | Bounding boxes |
| Training | From scratch | Transfer learning from COCO |
| Judged on | Correct yes/no | Correct class **and** box overlap (IoU) |

The CNN can be "right" while looking at the wrong part of the image. YOLO has to point at the mug, which
makes it more useful and also harder to score well on.

## 9. Files

```
milestone3_yolo/
├── 01_yolo_validation.ipynb    Step 1: dataset checks
├── 02_yolo_training.ipynb      Steps 2–7: training, comparison, test evaluation, examples
├── predict.py                  Reproducible inference script (any image or folder)
├── data_local.yaml             Copy of data.yaml with this machine's absolute path
├── weights/best.pt             FINAL MODEL (YOLO11n, copy of yolo11n_baseline best.pt)
├── yolo11n.pt, yolo11s.pt      Original COCO-pretrained starting weights (downloaded by Ultralytics)
├── results/
│   ├── smoke_test/             1-epoch pipeline check, not used for anything else
│   ├── yolo11n_baseline/       Final model's training run (curves, args.yaml, results.csv)
│   ├── yolo11s_comparison/     Larger model, same settings, for selection
│   ├── test_eval/              One-time test evaluation (PR curve, confusion matrix)
│   └── test_metrics.json       Test metrics as numbers
└── predictions/
    ├── test_conf025/           All 30 test images at conf 0.25 (from the notebook)
    ├── test_check/             Same, produced by predict.py, plus detections.csv (shows the script works)
    ├── false_detections/       The one false box at a low threshold
    └── box_comparison/         Ground truth (green) vs prediction (red) for the 5 loosest boxes
```

## 10. Reproduce

1. Use Python 3.10–3.12, then run
   `pip install ultralytics jupyter ipykernel pandas matplotlib scikit-learn pillow pyyaml`
2. Copy `data/Dataset/data.yaml` to `milestone3_yolo/data_local.yaml` and set `path:` to the **absolute** path of
   your `data/Dataset` folder, using forward slashes. The original `data.yaml` keeps its placeholder.
3. From inside `milestone3_yolo/`, run `01_yolo_validation.ipynb`, then `02_yolo_training.ipynb`.

**Inference on any image or folder** (from the project root):

```bash
python milestone3_yolo/predict.py --source data/Dataset/images/test --name test_check
python milestone3_yolo/predict.py --source my_photo.jpg --conf 0.5
```

| Option | Default |
|---|---|
| `--weights` | `milestone3_yolo/weights/best.pt` |
| `--conf` | 0.25 |
| `--iou` | 0.7 |
| `--imgsz` | 640 |
| `--device` | `cpu` (or a GPU index such as `0`) |

Output: annotated images and `detections.csv` in `milestone3_yolo/predictions/<name>/`.
