# CNN baseline

**Task:** is our green Yoshi mug in the photo, yes or no?

**Result:** 29 of 30 validation photos correct, but the model overfits after epoch 14.

## Setup

- **Data:** 160 training and 30 validation photos, half with the mug. The test set was not used.
- **Preprocessing:** photos resized to 128×128, pixel values scaled from 0–255 to 0–1
- **Model:** built from scratch, 4 conv layers (32, 64, 128, 128 filters) with max pooling → Dense 64 → 1 sigmoid output
- **Training:** 30 epochs, Adam (learning rate 0.001), batch size 16, binary cross-entropy
- **Baseline:** no dropout, L2 or augmentation

## Diagnosis: overfitting

![Training and validation accuracy and loss over 30 epochs](figures/baseline_curves.png)

- Training loss falls to almost 0, while validation loss rises from 0.136 (epoch 14) to 0.400 (epoch 30)
- Validation accuracy stays at 96.7 %, so only the loss shows the problem
- Not underfitting: training accuracy reaches 100 %

## Validation results

![Confusion matrix: 15 true negatives, 0 false positives, 1 false negative, 14 true positives](figures/baseline_val_confusion_matrix.png)

![The one missed photo: a small Yoshi mug near the top of a wooden floor](figures/baseline_val_errors.png)

- **Accuracy 96.7 %, precision 100 %, recall 93.3 %.** Classes are balanced, so guessing gives 50 %.
- **False positives: 0.** Other mugs were never mistaken for ours.
- **False negatives: 1.** The missed mug is the smallest in the validation photos and near the top edge, which is the likely reason.
- **Limitation:** with only 30 validation photos, one photo changes accuracy by 3.3 %.
