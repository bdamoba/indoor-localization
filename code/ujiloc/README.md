# Data pipeline and Method 1: Regularized linear models

The data pipeline and validation shared by all methods, and **Method 1, regularized linear models**, implemented from scratch in NumPy. Method 2 is in `../ujiloc_rf` and Method 3 in `../ujiloc_nn`.

The dataset is not included. Download it from https://doi.org/10.24432/C5MS59.

## Files

| File | What it does |
|---|---|
| `data.py` | Loads the CSVs, cleans them, recodes RSSI, builds the 13 building-floor classes, scales features |
| `validation.py` | Plain and grouped k-fold splits, position error, accuracy, confusion matrix |
| `linear_models.py` | `RidgeRegression`, `LassoRegression`, `SoftmaxRegression` (L2 or L1) |
| `check_models.py` | Correctness tests: finite-difference gradient check, optimality conditions, comparison with scikit-learn |
| `run_explore.py` | Dataset statistics (`results/data_stats.json`) and the `eda_*` figures |
| `run_linear.py` | All Method 1 experiments: cross-validation, refit, test evaluation (about 30 min on 2 cores) |
| `make_figures.py` | The `linear_*` figures from the saved results |
| `plotstyle.py` | Shared figure style |

To run: put `trainingData.csv` and `validationData.csv` in `data/`, then

```
python check_models.py
python run_explore.py
python run_linear.py
python make_figures.py
```

Only NumPy and Matplotlib are needed. scikit-learn is imported in `check_models.py` alone, as an independent reference, and that part is skipped if it is not installed.

## Data pipeline

1. Training file: 19,937 scans. 637 exact duplicate rows and 73 scans with no detected access point (AP) are removed, leaving **19,227**. Test file (`validationData.csv`): **1,111** scans, untouched.
2. RSSI recoding: "not detected" (+100) becomes 0 and a detected value of r dBm becomes r + 105, so the weakest real reading (−104 dBm) is 1 and stronger is always larger. This equals replacing +100 with −105 dBm and shifting the axis.
3. 55 of the 520 APs are never detected in training and are dropped, leaving **465** inputs.
4. Inputs are standardized per AP with training statistics. Inside cross-validation the scaler is refitted on each training fold.
5. Classification target: one of 13 building-floor classes (buildings 0 and 1 have 4 floors, building 2 has 5). Regression target: longitude and latitude in metres.

## Models

| Model | Objective | Solver |
|---|---|---|
| Ridge regression | RSS + λ‖β‖₂² | closed form, (XᵀX + λI)⁻¹Xᵀy on centred data |
| Lasso regression | RSS + λ‖β‖₁ | cyclic coordinate descent with soft-thresholding |
| Softmax regression | NLL + λ‖W‖₂² or NLL + λ‖W‖₁ | accelerated proximal gradient (FISTA), step 1/L from the largest eigenvalue of XᵀX |

Intercepts are never penalized. The objectives use the course's sum (not mean) convention.

## Protocol

- λ is chosen by **5-fold cross-validation on the training file only**. Folds are grouped by reference point: all scans taken at one of the 933 surveyed positions stay in the same fold.
- The selected model is refitted on the full training file and evaluated once on the test file.
- For the L1 models the one-standard-error (1-SE) rule is also reported: the largest λ whose CV error is within one standard error of the minimum.

## Results on the test file

Classification (softmax over 13 classes):

| Model | λ | APs used | CV error | Building accuracy | Floor accuracy |
|---|---|---|---|---|---|
| L2, CV minimum | 10 | 465 | 2.4% | 99.8% | 90.3% |
| L1, CV minimum | 10 | 303 | 2.6% | 99.9% | 90.3% |
| L1, 1-SE rule | 30 | 264 | 3.0% | 100.0% | 91.1% |

Regression (position error in metres):

| Model | APs used | CV mean | Test mean | Test median | Test 90th pct |
|---|---|---|---|---|---|
| Global ridge | 465 | 28.0 | 49.9 | 37.7 | 106.4 |
| Global lasso, CV minimum | 386 | 27.9 | 49.1 | 36.9 | 104.3 |
| Global lasso, 1-SE rule | 270 | 28.5 | 47.2 | 36.3 | 95.9 |
| Building-wise ridge | 465 | 14.4 | 17.5 | 14.1 | 33.2 |
| Building-wise lasso | 415 | 14.3 | 17.3 | 13.7 | 33.0 |

"Building-wise" fits one linear model per building; at test time the building comes from the L2 softmax classifier.

What the results show:

- **Building is easy, floor is the hard part.** 93% of floor errors are off by exactly one floor. Building 1 is the weakest (about 80% floor accuracy against 93–95% in the other two).
- **One linear map cannot cover the campus.** The global model spreads its predictions along the campus diagonal (`linear_prediction_map.png`). Splitting by building cuts the test error from 49.9 m to 17.5 m.
- **Test error is well above CV error** (floor error 9.7% against 2.4%; global ridge 49.9 m against 28.0 m). The test file was recorded 3–4 months later by a new user, 9 of its 11 phones do not appear in training, and 5.4% of its detections are on APs never seen in training.
- **Grouped CV is less optimistic than plain CV** (28.0 m against 25.4 m for global ridge), but neither anticipates the shift to new devices.
- **The L1 penalty removes about 40% of the APs at no cost in accuracy.** APs seen in fewer than 10 training scans are mostly dropped; APs seen in over 1,000 scans are mostly kept (`linear_ap_selection.png`).
- **Input representation** (global ridge, `results/linear_results.json` → `representation`): adding a detected/not-detected indicator next to the signal strength lowers the CV error from 28.0 m to 24.9 m.

## Checks

- Softmax analytic gradient against central finite differences: relative error 6·10⁻⁸.
- Ridge satisfies the normal equations; lasso and L1 softmax satisfy their optimality conditions to 10⁻⁸ or better on a test problem.
- On the real data, scikit-learn fitted to the same objectives gives the same test predictions: ridge to 10⁻¹¹ m, lasso to 3·10⁻⁴ m, and the same class for all 1,111 test scans with the L2 softmax.

## Notes

- 775 training readings are stronger than −30 dBm (430 of the 492 affected scans come from user 6), which is implausible indoors. They are kept.
- With plain L1 the softmax zeros individual weights; an AP counts as removed only when all 13 of its weights are zero.
