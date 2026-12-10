# Milestone 2B – Making the CNN better, and evaluating it

**Author:** Reino Anipuro (Member 3) · Deep Learning 2026 Final Project, Turku UAS

> Starting from Member 2's baseline, which memorises its training photos, I tried 8 improvements one at a time.
> The winner is a **smaller model** (Global Average Pooling instead of Flatten): it classifies **all 30** validation
> photos correctly, and on the held-out test set it also gets **all 30 right** (accuracy, precision, recall and F1 = 1.00).

---

## 1. The task

> **The baseline model was memorising the training photos.** Its training loss fell to almost zero, but its validation loss
> started rising after epoch 14, from 0.14 to 0.40. This is called overfitting. My job was to fix it, pick the best model
> using validation data only, and then test it once.

| Fixed for every experiment | |
|---|---|
| Data | The shared split: 160 train / 30 validation / 30 test (Milestone 1) |
| Settings | Image size 128×128, batch size 16, learning rate 0.001, seed 42 (same as the baseline) |

## 2. Pipeline

**Experiments → compare → choose (validation only) → test once.**

<details>
<summary><b>Show the steps</b></summary>

| Step | What | Data used |
|---|---|---|
| 1. Starting point | Member 2's baseline, 30 epochs (for comparison) | train + validation |
| 2. Experiments | 8 versions, **one change at a time** | train + validation |
| 3. Compare | Table and chart of validation results | validation |
| 4. Choose | Rule fixed in advance (section 5) | validation |
| 5. Test | Evaluate the chosen model **once** | **test (first time it is opened)** |
| 6. Explain | Look at where the model is closest to failing | test |

The test set is loaded only in step 5, after the final model is saved. Nothing was tuned on it.

</details>

## 3. How I trained and why

### Early stopping and checkpointing

> **I watched the validation loss, not the accuracy.** In the baseline, accuracy stayed at 96.7 % while the loss showed the model
> getting worse. EarlyStopping stops training after 12 epochs without improvement and goes back to the best epoch.
> ModelCheckpoint saves that best model to a file.

*(EarlyStopping never stops before epoch 10, because the network needs a few epochs to start learning.)*

### Data augmentation

> **We have only 160 training photos, so the model can easily memorise them.** Augmentation shows it a slightly different version
> each time: flipped, rotated, zoomed, shifted, lighter or darker. This way it has to learn the mug itself, not one exact photo.
> It is used on training photos only, and I did not change colours, because one of the other mugs is also green.

<p align="center">
  <img src="figures/opt_augmentation_examples.png" width="900" alt="One training photo and 6 augmented versions">
</p>
<p align="center"><i>One training photo (left) and six random variants. The mug is still clearly the target. Validation and test photos are never changed.</i></p>

<details>
<summary><b>Key words explained</b></summary>

| Word | Meaning | How I used it |
|---|---|---|
| **Validation loss** | One number for how wrong the predictions are on photos the model never trains on (lower is better). Confident wrong answers are punished most. | This is what I watch. Guessing 50/50 gives 0.693 |
| **Overfitting** | Model memorises the training photos instead of learning the mug | Training loss ↓ while validation loss ↑ |
| **EarlyStopping** | Stop training when validation loss stops improving, then go back to the best epoch | Patience 12 epochs |
| **ModelCheckpoint** | Save the best model to a file every time validation loss improves | The best model is never lost |
| **Augmentation** | Random flips, rotations, zooms, shifts, brightness changes of training photos | Training images only |
| **Dropout** | Randomly switch off neurons while training so none is relied on too much | 0.5 |
| **L2** | Penalty for large weights, keeps the model simple | 0.0001 |
| **Flatten** | Turns the last feature maps into a long list (8 192 numbers, still containing *where* things are) | The baseline's way |
| **GAP (Global Average Pooling)** | Takes one average per feature map (128 numbers): "is this pattern anywhere in the image?" | **My winner** |
| **Learning rate** | How much the model changes its weights after each batch of photos. Too high: it overshoots and learns unstably. Too low: it learns very slowly. | 0.001 in the final model. 0.0003 gave the same validation accuracy, so I kept 0.001 |

</details>

## 4. The experiments (validation set)

> **I tried 8 improvements, mostly one change at a time,** so I could see what each one does. All of them used the same data,
> the same random seed, early stopping and checkpointing.

| # | Experiment | Change | Why I tried it |
|---|---|---|---|
| 1 | `baseline_es` | + EarlyStopping | Validation loss was best at epoch 14, then rose |
| 2 | `augmentation` | + augmentation | Training accuracy was 100 %: the 160 photos were memorised |
| 3 | `dropout` | + dropout 0.5 | Same overfitting, targets the big dense layer |
| 4 | `l2` | + L2 0.0001 | Same overfitting, keeps weights small |
| 5 | `smaller_head` | Flatten → GAP | **Less capacity:** 765 249 → 249 153 parameters |
| 6 | `smaller_head_aug` | 5 + augmentation | Do the two best ideas combine? |
| 7 | `smaller_head_lr3e-4` | 5 + learning rate 0.0003 | Tuning: smaller steps |
| 8 | `smaller_head_bs32` | 5 + batch size 32 | Tuning: larger batches |

### The one change that mattered: a smaller model

> **I replaced Flatten with Global Average Pooling.** Flatten passes 8 192 numbers on, including *where* things are, so the model
> can memorise positions. Pooling passes only 128 numbers that say *whether* a pattern is anywhere in the image. That fits the
> question "is the mug there?", and the model went from 765 000 to 249 000 parameters.

| | Flatten (baseline) | GAP |
|---|---|---|
| Numbers passed to the dense layer | 8 192 | 128 |
| Parameters in that layer | 524 352 | 8 256 |
| Whole model | 765 249 parameters | **249 153 parameters** |
| Knows *where* the pattern is? | yes (can memorise positions) | no, only *whether* it is there |

## 5. Results and model selection (validation only)

> **Early stopping alone cut the validation loss from 0.40 to 0.11.** Augmentation brought it to 0.079, but the smaller model was
> clearly best at 0.012, with all 30 validation photos correct. Combining the smaller model with augmentation made it worse,
> so more tricks are not always better.

<p align="center">
  <img src="figures/opt_comparison.png" width="900" alt="Validation accuracy and loss for all experiments">
</p>

<details>
<summary><b>Full results table</b></summary>

| Experiment | Best epoch / epochs run | Train acc | **Val acc** | **Val loss** |
|---|---|---|---|---|
| Baseline, 30 epochs (Member 2) | 30 / 30 | 1.000 | 0.967 | 0.400 |
| 1. + EarlyStopping | 18 / 30 | 0.969 | 0.967 | 0.110 |
| 2. + Augmentation | 52 / 64 | 0.913 | 0.967 | 0.079 |
| 3. + Dropout | 26 / 38 | 0.962 | 0.967 | 0.136 |
| 4. + L2 | 16 / 28 | 0.988 | 0.967 | 0.143 |
| **5. Smaller head (GAP)** | **65 / 77** | 0.981 | **1.000** | **0.012** |
| 6. GAP + augmentation | 94 / 100 | 0.931 | 0.967 | 0.079 |
| 7. GAP, learning rate 0.0003 | 91 / 100 | 1.000 | 1.000 | 0.012 |
| 8. GAP, batch size 32 | 89 / 100 | 1.000 | 1.000 | 0.002 |

*(Metrics are taken at the best epoch that EarlyStopping restores. The L2 loss also contains the small L2 penalty. Experiments 6–8 reached the 100-epoch limit.)*

</details>

<details>
<summary><b>What each experiment showed</b></summary>

- **EarlyStopping alone** cut validation loss from 0.40 to 0.11 by stopping at the best epoch.
- **Augmentation** was the best of the usual regularisers (0.079), and its training accuracy (0.91) shows it no longer memorises.
- **Dropout and L2** gave no gain over EarlyStopping alone.
- **The smaller head** was the only change that made every validation photo correct, with the lowest loss of the single changes.
- **Combining** the smaller head with augmentation was worse (6): too much regularisation for 160 photos.
- **Learning rate and batch size** (7, 8) matched experiment 5, so the default settings are fine.

</details>

### How the final model was chosen

> **Three versions got every validation photo right, so I chose the simplest one:** the smaller model with default settings.
> I decided this rule beforehand. The final model uses early stopping, which kept epoch 65, but no augmentation, dropout or L2.

<details>
<summary><b>The exact rule</b></summary>

**Rule, fixed before looking at the table:** highest validation accuracy, then lowest validation loss. If models are practically tied (same accuracy, loss within 0.02), keep the one with the **fewest changes** from the baseline. With 30 validation photos, tiny differences are noise, and the simpler model is easier to trust.

Experiments 5, 7 and 8 are tied (all 30 correct), so **experiment 5, the smaller head with default settings, is the final model.** EarlyStopping restored its epoch 65.

</details>

<p align="center">
  <img src="figures/opt_final_curves.png" width="900" alt="Final model vs baseline curves">
</p>
<p align="center"><i>The baseline's validation loss (grey) rises after epoch 14. The final model's validation loss (red) keeps falling and stays low. The dotted line is the restored epoch 65.</i></p>

## 6. Held-out test results (evaluated once)

> **I used the test set only once, after the model was chosen.** It got all 30 photos right: accuracy, precision, recall and F1
> are all 1.00, with no false positives and no false negatives.

The saved `final_cnn.keras` was loaded from disk and evaluated on the 30 test photos (sessions s06, s07, s16). The threshold was fixed at 0.5.

| Metric | Validation | **Test** |
|---|---|---|
| Accuracy | 1.000 | **1.000** |
| Precision | 1.000 | **1.000** |
| Recall | 1.000 | **1.000** |
| F1 | 1.000 | **1.000** |

<p align="center">
  <img src="figures/final_test_confusion_matrix.png" width="420" alt="Test confusion matrix: 15 correct absent, 15 correct present">
</p>

| | Predicted absent | Predicted present |
|---|---|---|
| **Actually absent** | 15 (true negatives) | **0** (false positives) |
| **Actually present** | **0** (false negatives) | 15 (true positives) |

## 7. Where would the model fail first? (error analysis)

> **There were no errors, so I looked at the photos the model was least sure about.** The closest call was a green Moomin mug at
> 0.48, almost over the 0.5 line, so the model partly reacts to "a green mug". Tiny, far-away mugs are also harder.

<p align="center">
  <img src="figures/final_test_closest_calls.png" width="900" alt="The 5 closest calls on the test set">
</p>
<p align="center"><i>No test errors, so these are the 5 closest calls: the green Moomin mug (left three, p = 0.48 / 0.41 / 0.11) and a far-away Yoshi mug (p = 0.92, 0.95).</i></p>

<details>
<summary><b>The five closest calls</b></summary>

| Photo | True label | p(present) | What it shows |
|---|---|---|---|
| `s06_neg_003` | absent | **0.48** | the green **Moomin mug**, only 0.02 from a false positive |
| `s07_neg_002` | absent | 0.41 | Moomin mug behind a blue mug |
| `s07_neg_004` | absent | 0.11 | Moomin mug next to another mug |
| `s06_pos_004` | present | 0.92 | tiny **far-away** Yoshi mug on the balcony |
| `s07_pos_005` | present | 0.95 | Yoshi mug upside down next to other mugs |

</details>

## 8. Limitations

> **A perfect score on 30 photos does not mean a perfect model.** All photos are from one phone and one home, and I ran each
> experiment only once. Next I would collect more photos of lookalike mugs and far-away mugs.

<details>
<summary><b>All limitations</b></summary>

- **Small validation and test sets:** 30 photos each, so 1 photo = 3.3 %. A perfect score means "no mistakes on these 30 photos", not "perfect".
- **One run per experiment (seed 42):** a different seed could change small differences, especially between experiments that all got 29/30 or 30/30.
- **Validation barely separates the models:** five experiments tied at 0.967 accuracy, which is why I also compared loss.
- **One camera, one home:** other mugs, rooms and phones are untested.
- **Small input (128×128):** limits very small, far-away mugs.
- **Next step:** more photos of lookalike mugs and far-away mugs.

</details>

## 9. Challenges and what I learned

> **My main challenge was the tiny validation set:** many experiments tied on accuracy, so I compared the loss too. I learned that
> overfitting shows in the loss first, and that a model which fits the question beats piling on more tricks.

<details>
<summary><b>More detail</b></summary>

**Challenges**
- **Tiny validation set:** five of the eight experiments tied at 0.967 accuracy, so accuracy could not tell them apart. I also compared validation loss and used a tie rule that prefers the simpler model.
- **Telling overfitting from noise:** with 30 photos, one photo changes accuracy by 3.3 %, so I avoided reading too much into small differences.
- **Keeping the test set clean:** it is opened only after the final model is saved.

**What I learned**
- Overfitting shows up in the **loss** before it shows up in accuracy.
- **Making the model smaller** beat adding more regularisation. Matching the model to the question (is it there? not where?) mattered most.
- **More tricks are not always better:** combining two helpful changes made things worse.
- A perfect test score is not the end: looking at the **closest calls** showed where the model is fragile.

</details>
