# Milestone 2 – Custom CNN

| Notebook | Owner | Content |
|---|---|---|
| `01_cnn_baseline.ipynb` | Member 2 | Data loading (Option A), preprocessing, CNN architecture, baseline training, curves, under/overfitting diagnosis, class balance, validation error analysis |
| `02_cnn_optimization.ipynb` | Member 3 | 8 improvement experiments, EarlyStopping + ModelCheckpoint, comparison table, final model selection, one-time test evaluation, error analysis |

The baseline notebook **never touches the test set**. The optimization notebook uses the same data, architecture, image size,
batch size, learning rate and seed (read from `results/baseline_summary.json`), so the comparison is like-for-like.

## Results in short

| | Val accuracy | Val loss | Test accuracy / precision / recall / F1 |
|---|---|---|---|
| Baseline (Flatten head, 30 epochs) | 0.967 | 0.400 | not evaluated on test (by design) |
| **Final: GlobalAveragePooling head** + EarlyStopping | **1.000** | **0.012** | **1.00 / 1.00 / 1.00 / 1.00** (30/30, evaluated once) |

Final model: `models/final_cnn.keras` (seed 42, best epoch 65).

## Outputs

| Folder | Baseline (Member 2) | Optimization & test (Member 3) |
|---|---|---|
| `figures/` | `baseline_*.png` | `opt_augmentation_examples.png`, `opt_comparison.png`, `opt_final_curves.png`, `final_test_confusion_matrix.png`, `final_test_closest_calls.png` |
| `models/` | `baseline_cnn.keras` | `final_cnn.keras`. The `checkpoints/` folder (best model of each experiment) is git-ignored. |
| `results/` | `baseline_history.csv`, `baseline_summary.json`, `baseline_val_errors.csv` | `comparison.csv`, `final_history.csv`, `final_test_metrics.json`, `final_test_predictions.csv`, `final_summary.json` (seed, settings, versions) |

## Reproduce

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace milestone2_cnn/02_cnn_optimization.ipynb
```

The run takes about 14 minutes on a CPU. Tested with Python 3.13.0, TensorFlow 2.22.0, Keras 3.16.0, NumPy 2.5.5 and scikit-learn 1.9.1.
Seed 42 and op determinism are set, so re-running gives the same model.
