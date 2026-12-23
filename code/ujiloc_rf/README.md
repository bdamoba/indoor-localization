# Method 2: Random forests

Random forests for building-floor classification and position regression on UJIIndoorLoc, written from scratch in NumPy. The data pipeline and validation folds are the same as in Method 1, so the results can be compared directly.

## Folder layout and data

Put this folder **next to** Method 1's `ujiloc` folder:

```
code/
  ujiloc/          <- Method 1 (its data/ folder already has the two CSVs)
  ujiloc_rf/       <- this folder
```

- **Data:** the scripts look for `trainingData.csv` and `validationData.csv` in `ujiloc_rf/data/` first, then in `../ujiloc/data/`. If the folders sit side by side, you don't need to copy anything.
- **Method 1 comparisons:** `make_forest_figures.py` reads `../ujiloc/results/` when it exists and adds Method 1 to the comparison figures and table. Without it, the figures show Method 2 alone.

## Files

| File | What it does |
|---|---|
| `random_forest.py` | `DecisionTree`, `build_tree` and `RandomForest`: splits, random feature subsets, grouped bootstrap, out-of-bag error, importance |
| `check_forest.py` | Correctness tests on synthetic data (about 2 seconds) |
| `run_forest.py` | All Method 2 experiments: tuning, grouped CV, final forests, test evaluation |
| `make_forest_figures.py` | The `rf_*` figures and `results/comparison_table.md` |
| `run_timing.py` | Training and prediction time of Methods 1 and 2 on one CPU core (optional, about 6-10 min) |
| `data.py`, `validation.py`, `plotstyle.py` | Identical copies of Method 1's files (cleaning, folds, metrics, figure style) |

## How to run

From inside this folder:

```
python3 check_forest.py         # should end with ALL CHECKS PASSED
python3 run_forest.py           # about 10 min on 2 cores; uses all cores of your machine
python3 make_forest_figures.py  # under a minute
```

Only NumPy and Matplotlib are needed. scikit-learn is used only in the last part of `check_forest.py`, as a reference, and that part is skipped if it isn't installed.

`run_forest.py` builds trees in parallel on all CPU cores (`N_JOBS = -1` at the top of the file; set it to 1 to switch this off). The results are the same with any number of cores, because every tree has its own fixed random seed.

## Inputs

- The same 19,227 training scans, 1,111 test scans, 465 access points and 13 building-floor classes as Method 1.
- No standardisation: a tree split "x ≤ t" gives the same partition after any increasing transformation, so trees don't need it. The recoded RSSI is used as is: 0 = not detected, 1…105 = −104…0 dBm. A split at threshold 0.5 asks exactly "is this access point heard?".

## How the forest works

**One tree (CART).** At each node, choose the feature j and threshold t that minimise the impurity of the two children:

- Classification uses Gini impurity. Minimising $n_L G_L + n_R G_R$ is the same as maximising $\sum_k L_k^2/n_L + \sum_k R_k^2/n_R$, where $L_k, R_k$ are the class counts on each side.
- Regression uses squared error summed over longitude and latitude. With targets centred at the node mean, minimise the children's error by maximising $\sum_d S_{L,d}^2/n_L + \sum_d S_{R,d}^2/n_R$, where $S_{L,d}$ is the sum of output $d$ on the left. Summing over both coordinates means the tree directly reduces the squared Euclidean position error.
- **Exact split search with histograms.** The inputs are integers 0…105, so for each feature a histogram of (value, class) or (value, target sum) followed by a cumulative sum gives the left-side statistics for every threshold at once. This is exact, not binned. The threshold is placed halfway between the largest value sent left and the smallest sent right.
- Trees grow until leaves are pure or smaller than `min_samples_leaf`. Leaves store class proportions or the mean position.

**The forest.**

- Each tree is trained on a bootstrap sample.
- At every split, only `max_features` randomly chosen features are tried. Features already known to be constant in the node are skipped, the same convention as CART and scikit-learn.
- The forest averages the trees' class probabilities (then takes the argmax) or positions.

**Grouped bootstrap and out-of-bag (OOB) error.** About 20 scans are taken at every reference point. Each tree draws *reference points* with replacement and gets all scans of each drawn point. A scan's OOB prediction averages only the trees that never saw its reference point. This makes the OOB error a grouped held-out estimate, playing the same role as the grouped CV of Method 1, at no extra cost.

**Importance.** Mean decrease in impurity: the impurity reduction of every split, credited to its feature, normalised per tree and averaged over trees.

## Protocol

1. **Tuning.** `max_features` and `min_samples_leaf` are chosen on a small grid by the grouped OOB error on the training file (60 trees for classification, 40 for regression).
2. **Grouped 5-fold CV** of the selected settings, using **exactly Method 1's folds**, so the CV errors of the two methods are directly comparable.
3. **Final forest** (200 trees for classification, 150 for regression), refitted on all training data and evaluated **once** on the test file.
4. **Plain bootstrap** (scans instead of reference points), run once with the same settings to show how optimistic its OOB error is.

## Results

Selected settings:
- Classification: `max_features` = 44, `min_samples_leaf` = 3 (trees have about 574 leaves and depth 57).
- Regression: `max_features` = 88, `min_samples_leaf` = 1 (about 3,640 leaves, depth 60).

| | Method 1 (softmax L2 / building-wise lasso) | Method 2 (random forest) |
|---|---|---|
| Building accuracy (test) | 99.8% | **100.0%** |
| Floor accuracy (test) | **90.3%** | 90.0% |
| Building+floor CV error (same folds) | **2.37%** | 3.20% |
| Position: mean test error | 17.3 m | **11.0 m** |
| Position: median test error | 13.7 m | **7.7 m** |
| Position: 90th percentile | 33.0 m | **23.9 m** |
| Position: CV mean error (same folds) | 14.3 m | **8.9 m** |

Main findings:

- **Positioning improves a lot.** The mean error is 36% lower and the median 44% lower than Method 1's best model. The forest is better in every building (8.1 / 12.8 / 14.8 m against 13.6 / 21.6 / 19.7 m) and beats Method 1 on 74% of the test scans. One forest covers the whole campus: it learns the building itself, and 99.5% of its predictions land in the right building.
- **The predictions follow the corridors** (`rf_prediction_map.png`). The building-wise linear model pulls predictions towards each building's centre, filling building 2's courtyard and shortening building 0's arms. A forest predicts averages of training positions in the same leaves, so its predictions stay where people can actually be.
- **The floor is not easier for the forest.** Floor accuracy (90.0%) and CV error (3.2%) are about the same as, or slightly worse than, the linear softmax (90.3%, 2.4%). Building 1 floor 1 is again the weak spot: 40 of its 143 scans are predicted one floor up. The linear model made the opposite mistake, predicting one floor down. 85% of the forest's floor errors are one floor off (against 93% for the linear model).
- **The plain bootstrap is badly optimistic.** Its OOB error is 0.2% (classification) and 3.2 m (regression), against 2.0% and 8.1 m for the grouped bootstrap, and test errors of 10.0% and 11.0 m. This is the same "same reference point in training and validation" leak as plain CV in Method 1, only much larger, because a deep tree memorises the near-identical scans of each point.
- **The grouped OOB error agrees with grouped 5-fold CV** (8.1 m against 8.9 m; 2.0% against 3.2%), so it can replace CV for tuning. Both still underestimate the test error, because the test file was recorded later, by a new user, on different phones.
- **Importance follows detection frequency**, and it agrees with Method 1's lasso. Access points the L1 models dropped carry only 5.8% (classification) and 10% (regression) of the forest's importance. 78 and 159 APs have importance below 0.0001%.

All numbers are in `results/forest_results.json`, `results/comparison_table.md` and `results/importance_summary.json`. The run log is in `results/run_forest.log`.

## Figures (`figures/`)

| File | Shows |
|---|---|
| `rf_tuning.png` | Grouped OOB error for each setting; the selected one is circled |
| `rf_oob_curves.png` | OOB error vs number of trees, grouped vs plain bootstrap, with the grouped CV and test errors |
| `rf_confusion_matrix.png` | Test-set confusion matrix of the 13 building-floor classes |
| `rf_error_cdf.png` | Cumulative test position error, random forest vs Method 1 |
| `rf_prediction_map.png` | Predicted test positions: Method 1 building-wise ridge vs random forest |
| `rf_importance.png` | Importance of each access point vs how often it is detected, coloured by Method 1's L1 selection |

## Checks (`check_forest.py`)

- The histogram split search finds the same best impurity as a brute-force search over all features and thresholds, computed from the definitions (20 data sets, both tasks).
- A full tree fits its training data exactly; `min_samples_leaf` is respected.
- Grouped bootstrap: no reference point is both in-bag and out-of-bag; OOB counts and predictions match a manual recomputation.
- Parallel and serial fitting give identical forests.
- Importances are non-negative and sum to 1.
- The root split matches scikit-learn's `DecisionTreeClassifier` / `DecisionTreeRegressor` (20 of 20).
- On the real data, scikit-learn's random forest with the same settings and plain bootstrap gives similar results (89.9% vs 89.7% test accuracy with 50 trees; 11.1 m vs 11.7 m with 30 regression trees). These runs differ by random chance.
