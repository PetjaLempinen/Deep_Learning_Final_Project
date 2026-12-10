# Deep Learning 2026 – Final Project Report
## Yoshi mug: CNN classification and YOLO object detection

**Group:** Topi Salminen (Member 1), Petja Lempinen (Member 2), Reino Anipuro (Member 3), Valtteri Toivonen (Member 4)
**Repository:** https://github.com/PetjaLempinen/Deep_Learning_Final_Project

In this report, **validation** results were used for decisions. **Test** results come from the held-out test set; each final model was evaluated on it only once.

---

## 1. Dataset and annotation
<!-- Drafted from milestone1_dataset/README.md - Member 1 (Topi) to review -->

**Target (YOLO class 0, `yoshi_mug`):** one specific green ceramic mug with the Yoshi character, seen from any angle. This includes
the back side, and the mug upside down or lying down.
**Negatives:** images without this mug, including difficult lookalikes: a green Moomin mug, other mugs and green objects.

- **220 unique phone photos:** 110 positive and 110 negative, taken in 22 short photo sessions (5 + 5 per session).
- **Variation:** distance from close to very far, different angles, partly hidden mugs, mugs cut by the image edge, many backgrounds, and day, lamp and dim light.
- **Privacy:** no people, all metadata (including GPS) removed, duplicates checked.
- **Annotation:** CVAT, exported as YOLO TXT. Every positive has one tight box including the handle; every negative has an empty `.txt` file. All boxes were checked visually.
- **CNN labels:** Option A folders, `Target_Absent` = 0 and `Target_Present` = 1, made from the same images.

**Split:** 70/15/15, made before augmentation. Whole photo sessions go to one split, so near-identical photos cannot leak between splits.

| Split | Positive | Negative | Total |
|---|---|---|---|
| Train | 80 | 80 | 160 |
| Validation | 15 | 15 | 30 |
| Test | 15 | 15 | 30 |

Most negatives were photographed in the same scene as the positives, with the mug removed or swapped for a lookalike, so the
background does not give away the answer. The CNN and YOLO use exactly the same images in every split.

## 2. CNN – baseline and diagnosis
<!-- Drafted from milestone2_cnn/01_cnn_baseline.ipynb - Member 2 (Petja) to review -->

**Model (built from scratch):** Rescaling (pixels 0–255 → 0–1) → 4 convolution blocks (32, 64, 128, 128 filters, each with max pooling)
→ Flatten → Dense 64 → 1 sigmoid output. Binary cross-entropy loss, Adam optimizer (learning rate 0.001), batch size 16, 765 249 parameters.
Images are resized to **128×128×3**: big enough to see the mug, small enough to train quickly on a CPU.

**Baseline:** 30 epochs, no dropout, L2 or augmentation.

| | Training | Validation |
|---|---|---|
| Accuracy (epoch 30) | 1.000 | 0.967 |
| Loss (epoch 30) | 0.0004 | 0.400 (lowest 0.136 at epoch 14) |

**Diagnosis: overfitting after about epoch 14.** Training loss keeps falling towards 0 while validation loss rises again. The model
memorises the training images. There is no underfitting, because training accuracy is 100 %. The accuracy gap (0.03) looks small, but
the loss curve shows the problem clearly.
**Class balance:** 50/50 in every split, so guessing would give 50 %.
**Errors:** 0 false positives and 1 false negative (a small, far-away mug).

## 3. CNN – optimization and test results
<!-- Member 3 (Reino) -->

### 3.1 What we did
We changed **one thing at a time** and compared each version on the validation set. Everything else stayed the same as the baseline
(data, image size, seed 42).

- **EarlyStopping** stops training when validation loss has not improved for 12 epochs, then goes back to the best epoch.
- **ModelCheckpoint** saves the best model to disk.
- **Both monitor validation loss.** In the baseline, validation accuracy stayed flat while validation loss showed the overfitting. With only 30 validation images, accuracy also jumps in big steps (1 image = 3.3 %).
- **Augmentation** (random flips, rotation, zoom, shift, brightness and contrast) is applied to training images only. We did not change colours, because colour helps separate our mug from the green Moomin mug.

### 3.2 Comparison (validation set)

| # | Experiment | Val accuracy | Val loss | Result |
|---|---|---|---|---|
| – | Baseline, 30 epochs (Member 2) | 0.967 | 0.400 | overfits |
| 1 | Baseline + EarlyStopping | 0.967 | 0.110 | big improvement in loss |
| 2 | + Data augmentation | 0.967 | 0.079 | best regulariser |
| 3 | + Dropout 0.5 | 0.967 | 0.136 | no gain |
| 4 | + L2 (0.0001) | 0.967 | 0.143 | no gain (loss includes the L2 penalty) |
| 5 | **Smaller head: GlobalAveragePooling** | **1.000** | **0.012** | **best** |
| 6 | Smaller head + augmentation | 0.967 | 0.079 | combining did not help |
| 7 | Smaller head, learning rate 0.0003 | 1.000 | 0.012 | same as 5 |
| 8 | Smaller head, batch size 32 | 1.000 | 0.002 | same accuracy as 5 |

**Final model selection (validation only):** we chose the highest validation accuracy and lowest validation loss. Experiments 5, 7 and 8
are practically tied: all 30 validation images are correct and the loss differences are tiny. So we kept **experiment 5**, which has
the fewest changes from the baseline. EarlyStopping restored its epoch 65. Saved as `final_cnn.keras`.

**Why the smaller head works.** Flatten passes 8 192 numbers to the dense layer (524 352 weights), so the model can memorise details
of the 160 training images. GlobalAveragePooling passes one average per feature map (128 numbers): "does this pattern appear anywhere
in the image?". That matches our question, "is the mug in the image?", and cuts the model from 765k to 249k parameters.

### 3.3 Test results (final model, evaluated once)

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| **1.00** | **1.00** | **1.00** | **1.00** |

Confusion matrix: 15 true negatives, 15 true positives, **0 false positives, 0 false negatives.**

**Error analysis.** There were no errors, so we looked at the predictions closest to the 0.5 threshold, where the model would fail first:
- **Possible false positives come from the green Moomin mug.** The three most uncertain negatives all contain it (p = 0.48, 0.41 and 0.11). The first was only 0.02 away from being a false positive. The model partly reacts to "a green mug", not only to the Yoshi print.
- **Possible false negatives are small, far-away mugs.** The least confident positive is the mug far away on the balcony (p = 0.92). At 128×128 pixels it is only a few pixels wide. The baseline's only validation error was the same type of image.

With only 30 test images, 100 % does not mean the model is perfect. It means it made no mistakes on these 30 photos.

## 4. YOLO object detection
<!-- Drafted from milestone3_yolo/README.md - Member 4 (Valtteri) to review -->

**Setup:** YOLO11n (Ultralytics 8.4.230, PyTorch 2.15.0, CPU), fine-tuned from COCO-pretrained `yolo11n.pt`. Settings: up to 50 epochs
(early stopping patience 15), image size 640, batch 16, seed 42, Ultralytics default augmentation. Training stopped at epoch 47 and the
best epoch was 32. Only train and validation data were used. Before training, the labels, class IDs, box coordinates, empty negatives
and the split were all checked.

**Model choice (validation):** YOLO11n reached mAP50 1.000 and mAP50-95 0.824; YOLO11s reached 1.000 and 0.831. The difference was too small to
matter, so the smaller YOLO11n was kept.

**Test results (evaluated once):** precision **0.879**, recall **1.000**, mAP@0.5 **0.992**, mAP@0.5:0.95 **0.651**. These use the
Ultralytics test defaults: image size 640, confidence 0.001, IoU 0.7. A detection only counts as correct if the class is right *and* the box
overlaps the true box enough (IoU ≥ 0.5 for mAP@0.5).

**Examples (confidence 0.25):** every test mug was found with one box, and there were no boxes on the negative images, including the
Moomin mug. At confidence 0.01 one false detection appears, on a pale door edge (confidence 0.11). The lower mAP@0.5:0.95 comes from
boxes that are not perfectly tight: on small, far mugs; on a stovetop reflection; and on one test label that looks too small.

## 5. CNN vs. YOLO

| | CNN | YOLO |
|---|---|---|
| Answers | Is the mug in the image? | Where is the mug? |
| Output | one probability per image | boxes with confidence scores |
| Judged on | the image label | label **and** box position |
| Training | from scratch | pretrained (COCO), then fine-tuned |
| Input size | 128×128 | 640×640 |
| Test result | accuracy 1.00, F1 1.00 | precision 0.879, recall 1.00, mAP@0.5 0.992 |

Both models find the mug in every test image. YOLO also shows where the mug is, and its larger input size and pretraining make it
better at small, far-away mugs. Those are the CNN's weakest cases.

## 6. Failures and limitations
- Small dataset: 30 validation and 30 test images, so one image changes accuracy by 3.3 %.
- All photos come from one phone in one home; other places and cameras are untested.
- CNN: closest to failing on the green Moomin lookalike mug and on very small mugs.
- YOLO: boxes are less tight on small mugs and reflections; one test label looks too small.
- More regularisation is not always better: combining two good techniques (experiment 6) was worse than one alone.

## 7. Division of tasks

| Member | Role | Main work |
|---|---|---|
| Topi Salminen (1) | Dataset & annotation | Target definition, CVAT setup, photo processing, box checking, split script, YOLO and classification folders, `data.yaml`, split counts |
| Petja Lempinen (2) | CNN baseline; presentation | Repository structure, baseline notebook (model, preprocessing, training, curves, diagnosis, class balance, errors), combined slides |
| Reino Anipuro (3) | CNN optimization; report | Optimization notebook (8 experiments, EarlyStopping/ModelCheckpoint, comparison, final model, test evaluation, error analysis), `final_cnn.keras`, this report |
| Valtteri Toivonen (4) | YOLO | YOLO data checks, training, model comparison, test evaluation, prediction images, `predict.py` |
| Everyone | Data | ~55 photos each, boxes on own photos, box checking |

<!-- TODO (group): confirm photo / annotation contributions per member -->

## 8. Active / passive participation
<!-- TODO (group): fill in honestly - the brief asks to name any member who did not contribute at all. -->
*To be completed by the group.*

## 9. Challenges
- **Small validation set:** many experiments reached the same validation accuracy (29/30), so we also compared validation loss and preferred the simpler model when results were tied.
- **Keeping the test set untouched:** it is loaded only at the very end of the notebook, after the final model is saved.
- **CPU-only training:** all models were trained on ordinary computers without a GPU.
<!-- TODO (group): add other challenges (photo collection, CVAT, coordination) -->

## 10. Teamwork reflections
<!-- TODO (group): each member 1-3 sentences on what worked / what to do differently. -->
*To be completed by the group.*

---

## Appendix – Reproducibility

| | CNN | YOLO |
|---|---|---|
| Code | `milestone2_cnn/01_cnn_baseline.ipynb`, `02_cnn_optimization.ipynb` | `milestone3_yolo/01_yolo_validation.ipynb`, `02_yolo_training.ipynb`, `predict.py` |
| Best model | `milestone2_cnn/models/final_cnn.keras` | `milestone3_yolo/weights/best.pt` |
| Seed | 42 | 42 |
| Software | Python 3.13.0, TensorFlow 2.22.0, Keras 3.16.0, NumPy 2.5.5, scikit-learn 1.9.1, CPU | Python 3.12.0, Ultralytics 8.4.230, PyTorch 2.15.0+cpu, CPU |
| Results | `milestone2_cnn/results/comparison.csv`, `final_test_metrics.json` | `milestone3_yolo/results/test_metrics.json` |
