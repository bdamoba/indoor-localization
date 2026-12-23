"""
run_timing.py -- training and prediction time of every final model, on ONE CPU core.

Run (from the ujiloc_rf folder, next to Method 1's ujiloc folder):
    python run_timing.py            (about 6-10 minutes)

Every final model of Methods 1 and 2 is trained once from scratch (no warm
start) on the full training file with its selected settings, then predicts
the 1,111 test scans. The forests use n_jobs=1 so the numbers are per core;
with k cores the forest times shrink almost k-fold. Results are written to
results/timing.json.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"                                         # matrix routines on one core too
import json                                                      # noqa: E402
import sys                                                       # noqa: E402
import time                                                      # noqa: E402
import numpy as np                                               # noqa: E402

sys.path.insert(0, os.path.join("..", "ujiloc"))               # Method 1 code
from data import load_datasets, Scaler, LabelMap                 # noqa: E402
from linear_models import RidgeRegression, LassoRegression, SoftmaxRegression    # noqa: E402
from random_forest import RandomForest                           # noqa: E402
from validation import position_errors                           # noqa: E402
from run_forest import find_data_dir                             # noqa: E402


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def main():
    m1 = json.load(open(os.path.join("..", "ujiloc", "results", "linear_results.json")))
    m2 = json.load(open(os.path.join("results", "forest_results.json")))
    train, test = load_datasets(find_data_dir(), verbose=False)
    labels = LabelMap(train.building, train.floor)
    y_tr, y_te = labels.encode(train.building, train.floor), labels.encode(test.building, test.floor)
    P_tr, P_te = train.coords, test.coords
    T = {}

    def record(name, fit, predict, metric):
        model, t_fit = timed(fit)
        pred, t_pred = timed(lambda: predict(model))
        T[name] = {"train_s": round(t_fit, 3), "predict_1111_s": round(t_pred, 4), "test": metric(pred)}
        print(f"{name:42s} train {t_fit:8.2f} s   predict {t_pred:7.4f} s   {T[name]['test']}", flush=True)

    acc = lambda p: f"accuracy {np.mean(p == y_te):.4f}"                          # noqa: E731
    dist = lambda p: f"mean error {position_errors(P_te, p).mean():.2f} m"        # noqa: E731

    # ---------------- Method 1 (scaler fitting is included in the training time)
    lam = m1["regression_global"]["ridge"]["test"]["min"]["lam"]
    record("M1 global ridge", lambda: (lambda s: (s, RidgeRegression(lam).fit(s.transform(train.S), P_tr)))(Scaler().fit(train.S)),
           lambda sm: sm[1].predict(sm[0].transform(test.S)), dist)
    lam = m1["regression_global"]["lasso"]["test"]["1se"]["lam"]
    record("M1 global lasso (1-SE)", lambda: (lambda s: (s, LassoRegression(lam).fit(s.transform(train.S), P_tr)))(Scaler().fit(train.S)),
           lambda sm: sm[1].predict(sm[0].transform(test.S)), dist)

    for kind, cls in (("ridge", RidgeRegression), ("lasso", LassoRegression)):
        lams = [m1["regression_buildingwise"][kind]["per_building"][str(b)]["lam"] for b in range(3)]

        def fit_bw(lams=lams, cls=cls):
            models = []
            for b in range(3):
                m = train.building == b
                s = Scaler().fit(train.S[m])
                models.append((s, cls(lams[b]).fit(s.transform(train.S[m]), P_tr[m])))
            return models

        def pred_bw(models):                     # routed by the TRUE building here (timing only)
            out = np.zeros_like(P_te)
            for b, (s, m) in enumerate(models):
                r = test.building == b
                out[r] = m.predict(s.transform(test.S[r]))
            return out
        record(f"M1 building-wise {kind} (3 models)", fit_bw, pred_bw, dist)

    for pen, tag in (("l2", "min"), ("l1", "1se")):
        lam = m1["classification"][pen]["test"][tag]["lam"]
        record(f"M1 softmax {pen.upper()} (lambda={lam:g})",
               lambda lam=lam, pen=pen: (lambda s: (s, SoftmaxRegression(lam, pen, tol=1e-5, max_iter=10000)
                                                    .fit(s.transform(train.S), y_tr, labels.K)))(Scaler().fit(train.S)),
               lambda sm: sm[1].predict(sm[0].transform(test.S)), acc)

    # ---------------- Method 2 (one core)
    keep = (train.S > 0).any(0)
    X, X_te = train.S[:, keep].astype(np.uint8), test.S[:, keep].astype(np.uint8)
    place = train.place_id()
    for task, key, y, metric, fit_kw in (("classification", "classification", y_tr, acc, {"n_classes": labels.K}),
                                          ("regression", "regression", P_tr, dist, {})):
        s, n_trees = m2[key]["selected"], m2["trees"]["final"][task]
        record(f"M2 random forest, {task} ({n_trees} trees)",
               lambda task=task, y=y, s=s, n_trees=n_trees, fit_kw=fit_kw:
               RandomForest(task, n_trees, s["max_features"], s["min_samples_leaf"], bootstrap="group",
                             seed=0, n_jobs=1).fit(X, y, place, **fit_kw),
               lambda f: f.predict(X_te), metric)

    T["_note"] = "one CPU core; forests use n_jobs=1; time includes feature scaling for Method 1"
    T["_cpu_count"] = os.cpu_count()
    with open("results/timing.json", "w") as fh:
        json.dump(T, fh, indent=1)
    print("saved results/timing.json")


if __name__ == "__main__":
    main()
