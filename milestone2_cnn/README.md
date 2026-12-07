# Milestone 2 – Custom CNN

| Notebook | Owner | Content |
|---|---|---|
| `01_cnn_baseline.ipynb` | Member 2 | Data loading (Option A), preprocessing, CNN architecture, baseline training, curves, under/overfitting diagnosis, class balance, validation error analysis |
| `02_cnn_optimization.ipynb` | Member 3 | Improvement experiments, EarlyStopping + ModelCheckpoint, comparison table, final model selection, one-time test evaluation |

Outputs:
- `figures/` – plots (`baseline_*.png`, …)
- `models/`  – `baseline_cnn.keras`, final best model `.keras`
- `results/` – `baseline_history.csv`, `baseline_summary.json`, comparison tables

The baseline notebook **never touches the test set**. Member 3 reuses `build_cnn()`, `IMG_SIZE`,
`BATCH_SIZE`, `SEED` and `results/baseline_summary.json` so the comparison is like-for-like.
