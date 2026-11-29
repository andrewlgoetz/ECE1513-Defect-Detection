# ECE1513 Wafer Defect Classification

## Preprocessing

Place the Kaggle WM-811K file at `data/LSWMD.pkl`. Only load a trusted pickle file.
With the dependencies in `requirements.txt` installed, run from the project root:

```bash
python src/preprocessing.py
```

The script excludes `none` and unlabelled wafers, keeps the eight defect classes,
and resizes each map directly to 64 × 64 using nearest-neighbor interpolation.
This preserves values 0 (outside), 1 (passing die), and 2 (failing die).
Direct square resizing changes the aspect ratio of rectangular maps; no padding,
augmentation, normalization, or learned transformations are applied.

The split targets 60% training, 20% validation, and 20% testing with seed 42.
Stratified group splitting keeps manufacturing lots separate and approximates
the class proportions, so actual split sizes and proportions can vary.
All eight classes must appear in each split. The dataset's original
`trianTestLabel` assignments are replaced by these shared splits.

Outputs (ignored by Git under `data/`):

- `data/processed/wafer_splits.npz`: images, integer labels, lot names, and
  original dataframe row indices for each split, plus class names, image size,
  and random seed.
- `data/processed/class_counts.csv`: per-class counts for each split.

Load the same arrays in all four experiments:

```python
import numpy as np

with np.load("data/processed/wafer_splits.npz", allow_pickle=False) as data:
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    class_names = data["class_names"]
```

Images have shape `(samples, 64, 64)` and dtype `uint8`. Labels are integers
0–7; `class_names[label]` gives the defect name. Fit any later scaler or PCA
on training data only. Use validation data for model choices and reserve the
test data for final evaluation. Class counts are intentionally left unchanged;
macro-F1 will help evaluate the less common defects.

To try another resolution or seed, save to a separate directory:

```bash
python src/preprocessing.py --image-size 32 --seed 42 --output-dir data/processed_32
```
