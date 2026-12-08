Milestone 3 – YOLO transfer learning (Valtteri Toivonen)

Fine-tuned a pretrained Ultralytics YOLO11n detector to find the Yoshi mug (class 0, yoshi_mug). Same train/val/test split as the CNN (160 / 30 / 30 images, split by photo session).

Final model
Item	Value
Model	YOLO11n, fine-tuned from the pretrained yolo11n.pt (COCO weights)
Library	Ultralytics 8.4.230, PyTorch 2.15.0+cpu, Python 3.12.0
Device	CPU (AMD Ryzen 5 7600X), Windows 11
Training	epochs=50 (max), patience=15, imgsz=640, batch=16, seed=42, workers=0
Augmentation	Ultralytics defaults (mosaic, flips, HSV, scale), applied to training only
Stopping	Early stopping at epoch 47; best epoch 32 (selected on validation mAP50-95)
Training time	16.3 minutes
Weights	weights/best.pt

Only the train and val sets were used for training and model selection.

Model selection (validation set only)
Model	Epochs run	Best epoch	Val mAP50	Val mAP50-95
YOLO11n	47	32	1.000	0.824
YOLO11s	47	32	1.000	0.831

Rule fixed before the comparison run: pick the higher val mAP50-95; if within 0.02, keep the smaller model. The difference (0.007) is within noise on 15 positive val images, so YOLO11n was kept.

Validation results of the final model: precision 0.996, recall 1.000, mAP50 1.000, mAP50-95 0.824.

Held-out test results (evaluated once)
Metric	Value
Precision	0.879
Recall	1.000
mAP50	0.992
mAP50-95	0.651

Evaluation settings: Ultralytics model.val(split="test") defaults, imgsz=640, conf=0.001, NMS IoU=0.7. The very low confidence threshold keeps weak boxes so the full precision-recall curve can be computed; it is not the threshold one would use in practice. Saved in results/test_metrics.json and results/test_eval/.

Detection is scored on both class and localization: a prediction only counts as correct if its box overlaps the true box enough (IoU ≥ 0.5 for mAP50; averaged over IoU 0.5–0.95 for mAP50-95).

Qualitative results (test set, predict.py, conf=0.25)
All 15 positive images: exactly one detection each, no misses, no duplicate boxes.
All 15 negative images: no detections, including the hard negatives (other mugs, the green Moomin mug).
At conf=0.01 one false detection appears: s16_neg_004, confidence 0.11, on a pale door edge (not on either mug in the scene). It disappears at any usual threshold.
Annotated images: predictions/test_conf025/, predictions/false_detections/, predictions/box_comparison/ (green = ground truth, red = prediction).
Limitations
mAP50-95 (0.651) is much lower than mAP50 (0.992): the mug is found every time, but boxes are not always tight. Test boxes are the smallest in the dataset and include far balcony shots.
s07_pos_001: the predicted box extends into the mug's reflection on a glossy stovetop.
s16_pos_002: the ground-truth box appears to cover only the upper part of the mug, so its low IoU is probably an annotation error rather than a detection error. Test labels were not changed after seeing test results.
Only 15 positive test images, so single boxes move the metrics noticeably.
All photos come from one phone and one home; other cameras and places are untested.
Detection vs. CNN classification: the CNN answers "is the mug present?" for the whole image; YOLO must also say where it is, so it is judged on localization as well.
Files
milestone3_yolo/
├── 01_yolo_validation.ipynb   dataset checks (paths, class ID, boxes, empty negatives, split integrity)
├── 02_yolo_training.ipynb     environment, training, comparison, test evaluation, prediction examples
├── predict.py                 reproducible inference script
├── data_local.yaml            local copy of data.yaml with this machine's absolute path
├── weights/best.pt            final weights (YOLO11n)
├── results/                   training runs, test_metrics.json, test_eval/
└── predictions/               annotated example images
Reproduce
Python 3.10–3.12, then pip install ultralytics jupyter ipykernel pandas matplotlib scikit-learn pillow.
Copy data/Dataset/data.yaml to milestone3_yolo/data_local.yaml and set path: to the absolute path of your data/Dataset folder (use forward slashes). The original data.yaml keeps its placeholder.
Run 01_yolo_validation.ipynb, then 02_yolo_training.ipynb.
Inference on any image or folder:
python milestone3_yolo/predict.py --source data/Dataset/images/test --name test_check

Options: --weights, --conf (default 0.25), --iou (0.7), --imgsz (640), --device (cpu). Output: annotated images and detections.csv in milestone3_yolo/predictions/<name>/.