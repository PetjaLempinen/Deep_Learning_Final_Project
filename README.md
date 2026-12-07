# Deep Learning 2026 – Final Project: CNN Classification & YOLO Object Detection

One target object, one dataset, one shared train/val/test split, two models:
a custom CNN (is the target present?) and a fine-tuned YOLO detector (where is it?).

The assignment brief is in [docs/Deep_Learning_Final_Project_2026.pdf](docs/Deep_Learning_Final_Project_2026.pdf).

## Folder layout

```
Deep_Learning_Final_Project/
├── docs/                         Assignment brief and other reference material
├── data/
│   ├── raw/                      Original photos before splitting (Member 1)
│   │   ├── positive/             Target present
│   │   └── negative/             Target absent (incl. hard negatives)
│   ├── Dataset/                  YOLO detection dataset (Member 1)
│   │   ├── images/{train,val,test}/
│   │   ├── labels/{train,val,test}/   one .txt per image, EMPTY .txt for negatives
│   │   └── data.yaml
│   └── Classification/           CNN dataset, Option A (Member 1)
│       └── {train,val,test}/{Target_Absent,Target_Present}/
├── milestone1_dataset/           Split script, annotation description, split counts (Member 1)
├── milestone2_cnn/               Custom CNN (Members 2 & 3)
│   ├── figures/                  Training curves, confusion matrices, sample grids
│   ├── models/                   Saved .keras models
│   └── results/                  Training histories, metric tables (CSV/JSON)
├── milestone3_yolo/              YOLO fine-tuning (Member 4)
│   ├── weights/                  best.pt
│   ├── results/                  Test metrics, settings used
│   └── predictions/              Annotated prediction images (hits, misses, false detections)
├── report/                       Final group report (Member 3)
└── presentation/                 Slides and presentation material (Member 2)
```

## Ownership

| Member | Area | Works in |
|---|---|---|
| 1 | Dataset & annotation | `data/`, `milestone1_dataset/` |
| 2 | CNN baseline & diagnosis | `milestone2_cnn/` (baseline notebook)|
| 3 | CNN optimization & test evaluation, report | `milestone2_cnn/` (optimization notebook), `report/` |
| 4 | YOLO object detection | `milestone3_yolo/` |

## Shared rules (from the brief)

- **Same split everywhere.** An image is in the same split (train/val/test) for both the CNN and YOLO.
  `data/Classification/` must contain exactly the images of `data/Dataset/images/`, just sorted by class.
- **Split before augmentation.** Augmentation is applied only to the training set, only during training.
- **Photo sessions stay together.** Near-duplicates / same short photo session go to the same split.
- **CNN labels:** `Target_Absent = 0`, `Target_Present = 1` (Keras sorts folder names alphabetically).
- **YOLO labels:** class ID `0` = the target object. Negatives have an empty `.txt` file.
- **The test set is touched once**, at the very end, by the final selected model. No tuning on test.
- **Data ethics:** only images we have permission to use; avoid identifiable people.

## Naming conventions

- Image file names are unique across the whole dataset, e.g. `s03_img012.jpg` (session 03, image 12).
  The session prefix makes leakage-aware splitting easy to verify.
- The image and its label share a stem: `images/train/s03_img012.jpg` ↔ `labels/train/s03_img012.txt`.
- Notebooks are numbered in run order inside each milestone folder.
