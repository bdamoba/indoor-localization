"""
run_forest.py -- Method 2: random forests on UJIIndoorLoc.

Run:  python run_forest.py            (uses all CPU cores; see N_JOBS below)
Then: python make_forest_figures.py

Data and pipeline are identical to Method 1 (data.py is the same file):
same cleaning, the same 465 access points, the same 13 building-floor classes,
the same test file.  The only difference in the inputs: trees do not care
about scaling (a split "x <= t" gives the same partition after any
increasing transformation), so the recoded RSSI 0 ... 105 is used directly,
without standardisation.  0 still means "not detected", and a split at
threshold 0.5 asks exactly "is this access point heard?".

Protocol
    * Settings (max_features, min_samples_leaf) are chosen by the grouped
      out-of-bag (OOB) error on the TRAINING file: every tree is trained on
      a bootstrap sample of reference points, and every scan is predicted
      only by the trees that never saw its reference point.
    * The selected forest is refitted with more trees and evaluated ONCE on
      the test file (validationData.csv).
    * Check of the OOB estimate: grouped 5-fold cross-validation with exactly
      the folds of Method 1, so the CV numbers of the two methods are
      directly comparable.
    * Plain bootstrap (scans instead of reference points) is run once for
      comparison: its OOB error shows the same optimism as plain CV.

Experiments
    C. Classification forest: building-floor class (13 classes, Gini)
    R. Regression forest:     (longitude, latitude) for the whole campus,
                              one forest, squared error on both coordinates
"""
import json
import os
import time
import numpy as np

from data import load_datasets, LabelMap
from random_forest import RandomForest
from validation import group_kfold_indices, position_errors, error_summary, accuracy, confusion_matrix

N_JOBS = -1                     # worker processes: -1 = all cores, 1 = no parallelism
SEED = 0
K_FOLDS = 5

CLS_GRID = {"max_features": [11, 22, 44, 88], "min_samples_leaf": [1, 3]}
REG_GRID = {"max_features": [22, 44, 88, 155], "min_samples_leaf": [1, 5]}
TUNE_TREES = {"classification": 60, "regression": 40}      # per grid point
FINAL_TREES = {"classification": 200, "regression": 150}   # selected forest
CV_TREES = {"classification": 100, "regression": 60}       # per CV fold
PLAIN_TREES = {"classification": 100, "regression": 60}    # plain-bootstrap comparison

t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def find_data_dir():
    """Use ./data if the CSVs are there, otherwise Method 1's folder next to this one."""
    for d in ("data", os.path.join("..", "ujiloc", "data")):
        if os.path.exists(os.path.join(d, "trainingData.csv")) and os.path.exists(os.path.join(d, "validationData.csv")):
            return d
    raise FileNotFoundError("put trainingData.csv and validationData.csv in ./data "
                            "(or keep this folder next to Method 1's 'ujiloc' folder)")


def forest(task, n_trees, max_features, min_leaf, bootstrap="group"):
    return RandomForest(task, n_trees=n_trees, max_features=max_features, min_samples_leaf=min_leaf,
                        bootstrap=bootstrap, seed=SEED, n_jobs=N_JOBS)


def run_task(task, X, y, X_te, y_te, place, fold, grid, labels=None):
    """Tune, cross-validate, refit and test one forest.  Returns (results, arrays)."""
    res, arr = {"grid": grid}, {}
    fit_args = {"n_classes": labels.K} if task == "classification" else {}

    # ---- 1. tuning by grouped OOB error ----------------------------------------
    oob = np.zeros((len(grid["min_samples_leaf"]), len(grid["max_features"])))
    for a, leaf in enumerate(grid["min_samples_leaf"]):
        for b, m in enumerate(grid["max_features"]):
            f = forest(task, TUNE_TREES[task], m, leaf).fit(X, y, place, **fit_args)
            oob[a, b] = f.oob_error
            log(f"{task} tuning  min_leaf={leaf:2d}  max_features={m:3d}: grouped OOB error {f.oob_error:.4f}")
    a, b = np.unravel_index(np.argmin(oob), oob.shape)
    leaf, m = grid["min_samples_leaf"][a], grid["max_features"][b]
    res["tuning_oob"] = oob.tolist()
    res["selected"] = {"min_samples_leaf": int(leaf), "max_features": int(m)}
    log(f"{task}: selected min_samples_leaf={leaf}, max_features={m}")

    # ---- 2. grouped 5-fold CV with Method 1's folds ----------------------------
    cv_err, cv_pred = [], (np.zeros(len(y), dtype=int) if task == "classification" else np.zeros_like(y))
    for k in range(K_FOLDS):
        tr, ho = fold != k, fold == k
        f = forest(task, CV_TREES[task], m, leaf).fit(X[tr], y[tr], place[tr], **fit_args)
        cv_pred[ho] = f.predict(X[ho])
        cv_err.append(1 - accuracy(y[ho], cv_pred[ho]) if task == "classification"
                      else float(position_errors(y[ho], cv_pred[ho]).mean()))
        log(f"{task} CV fold {k}: held-out error {cv_err[-1]:.4f}")
    res["cv_err_folds"] = cv_err
    res["cv_err"] = float(np.mean(cv_err))
    res["cv_err_se"] = float(np.std(cv_err, ddof=1) / np.sqrt(K_FOLDS))

    # ---- 3. final forest on all training data, evaluated once on the test file -
    f = forest(task, FINAL_TREES[task], m, leaf).fit(X, y, place, **fit_args)
    res["final"] = {"oob_error": f.oob_error, **f.summary()}
    arr["oob_curve_group"] = f.oob_curve
    arr["importance"] = f.feature_importances
    pred = f.predict(X_te)
    arr["pred"] = pred
    if task == "classification":
        b_hat, f_hat = labels.decode(pred)
        b_true, f_true = labels.decode(y_te)
        oob_pred = f.oob_prediction()
        res["test"] = {"acc_joint": accuracy(y_te, pred), "acc_building": accuracy(b_true, b_hat),
                       "acc_floor": accuracy(f_true, f_hat),
                       "acc_floor_per_building": [accuracy(f_true[b_true == b], f_hat[b_true == b]) for b in range(3)],
                       "floor_errors_off_by_one": float((np.abs(f_hat - f_true)[f_hat != f_true] == 1).mean()),
                       "train_acc": accuracy(y, f.predict(X))}
        arr["proba"] = f.predict_proba(X_te)
        arr["confusion"] = confusion_matrix(y_te, pred, labels.K)
        arr["oob_pred"] = oob_pred
    else:
        e = position_errors(y_te, pred)
        res["test"] = {**error_summary(e), "train_mean": float(position_errors(y, f.predict(X)).mean())}
        arr["err"] = e
    log(f"{task} final forest: {json.dumps(res['final'])}")
    log(f"{task} TEST: {json.dumps(res['test'])}")
    del f

    # ---- 4. plain bootstrap: how optimistic is its OOB error? ------------------
    f = forest(task, PLAIN_TREES[task], m, leaf, bootstrap="sample").fit(X, y, None, **fit_args)
    arr["oob_curve_plain"] = f.oob_curve
    res["plain_oob_error"] = f.oob_error
    log(f"{task} plain-bootstrap OOB error {f.oob_error:.4f} (grouped OOB {res['final']['oob_error']:.4f}, "
        f"grouped CV {res['cv_err']:.4f})")
    return res, arr


def main():
    log(f"loading data, {os.cpu_count()} CPU cores, N_JOBS={N_JOBS}")
    train, test = load_datasets(find_data_dir())
    keep = (train.S > 0).any(axis=0)                     # the same 465 APs as Method 1
    X, X_te = train.S[:, keep].astype(np.uint8), test.S[:, keep].astype(np.uint8)
    labels = LabelMap(train.building, train.floor)
    y_tr, y_te = labels.encode(train.building, train.floor), labels.encode(test.building, test.floor)
    place = train.place_id()
    fold = group_kfold_indices(place, K_FOLDS, SEED)     # identical folds to Method 1
    R = {"n_train": train.n, "n_test": test.n, "n_features": int(keep.sum()), "classes": labels.names,
         "seed": SEED, "trees": {"tune": TUNE_TREES, "final": FINAL_TREES, "cv": CV_TREES, "plain": PLAIN_TREES}}
    A = {"ap_kept": keep, "train_detect_count": (train.S > 0).sum(0), "P_te": test.coords, "y_te": y_te,
         "building_te": test.building, "floor_te": test.floor}

    log("C. classification forest")
    R["classification"], arr = run_task("classification", X, y_tr, X_te, y_te, place, fold, CLS_GRID, labels)
    A.update({f"cls_{k}": v for k, v in arr.items()})

    log("R. regression forest (longitude, latitude)")
    R["regression"], arr = run_task("regression", X, train.coords, X_te, test.coords, place, fold, REG_GRID)
    A.update({f"reg_{k}": v for k, v in arr.items()})

    # does the regression forest put the scan in the right building?
    # (building of the nearest training reference point to each prediction)
    ref_xy, ref_b = train.coords, train.building
    nearest = np.array([np.argmin(((ref_xy - p) ** 2).sum(1)) for p in A["reg_pred"]])
    R["regression"]["test"]["prediction_in_true_building"] = accuracy(test.building, ref_b[nearest])

    np.savez_compressed("results/forest_arrays.npz", **A)
    with open("results/forest_results.json", "w") as fh:
        json.dump(R, fh, indent=1)
    log("saved results/forest_results.json and results/forest_arrays.npz")


if __name__ == "__main__":
    main()
