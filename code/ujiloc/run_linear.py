"""
run_linear.py -- Method 1: regularized linear models on UJIIndoorLoc.

Run:  python run_linear.py            (about 30-40 minutes on a 2-core machine)
Then: python make_figures.py

Protocol
    * The penalty strength lam is chosen by 5-fold cross-validation on the
      TRAINING file only.  Folds are grouped by reference point (see
      validation.group_kfold_indices).  The scaler is refitted in every fold.
    * Each selected model is refitted on the whole training file and
      evaluated ONCE on the held-out file (validationData.csv = our test set).
    * Softmax stopping tolerance: 1e-4 inside CV, 1e-5 for the final fits
      (the tighter value gives cleaner counts of exactly-zero weights).

Experiments
    A. Global regression        one linear map RSSI -> (longitude, latitude)
    B. Building-wise regression one linear map per building; the building is
                                taken from the softmax classifier of part C
    C. Classification           softmax regression over the 13 building-floor classes
    D. Input representation     ridge with different encodings of "not detected"
    E. Plain vs grouped CV      shows why grouping matters
"""
import json
import time
import numpy as np

from data import load_datasets, features, Scaler, LabelMap
from linear_models import RidgeRegression, LassoRegression, SoftmaxRegression
from validation import (kfold_indices, group_kfold_indices, position_errors,
                        error_summary, accuracy, confusion_matrix)

K_FOLDS, SEED = 5, 0
SCALING = "zscore"                              # main setting (as in the proposal)
RIDGE_LAMS = np.logspace(0, 5, 11)              # 1 ... 1e5
LASSO_LAMS = np.logspace(2.5, 6, 15)            # ~316 ... 1e6   (RSS + lam*||beta||_1)
SOFTMAX_L2_LAMS = np.array([1000., 300., 100., 30., 10., 3., 1.])
SOFTMAX_L1_LAMS = np.array([1000., 300., 100., 30., 10., 3.])

t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def select(lams, cv_mean, cv_se):
    """Index of the CV minimiser and of the one-standard-error choice
    (largest lam whose CV error is within one standard error of the minimum)."""
    i_min = int(np.argmin(cv_mean))
    within = np.flatnonzero(cv_mean <= cv_mean[i_min] + cv_se[i_min])
    i_1se = int(within[np.argmax(lams[within])])
    return i_min, i_1se


def cv_regression(F, Y, fold, scaling=SCALING, ridge_lams=RIDGE_LAMS, lasso_lams=LASSO_LAMS):
    """Grouped CV for ridge and lasso.  Returns per-fold mean squared
    distance (the CV(k) criterion) and mean distance for each lam."""
    k = fold.max() + 1
    out = {m: {"mse": np.zeros((k, len(l))), "dist": np.zeros((k, len(l)))}
           for m, l in (("ridge", ridge_lams), ("lasso", lasso_lams))}
    for f in range(k):
        tr, ho = fold != f, fold == f
        sc = Scaler(scaling).fit(F[tr])
        Xtr, Xho = sc.transform(F[tr]), sc.transform(F[ho])
        x_mean, y_mean = Xtr.mean(0), Y[tr].mean(0)
        Xc = Xtr - x_mean
        G, C = Xc.T @ Xc, Xc.T @ (Y[tr] - y_mean)          # computed once per fold

        def held_out(model, name, i):
            model.x_mean, model.y_mean = x_mean, y_mean
            e = position_errors(Y[ho], model.predict(Xho))
            out[name]["mse"][f, i], out[name]["dist"][f, i] = (e ** 2).mean(), e.mean()

        for i, lam in enumerate(ridge_lams):
            held_out(RidgeRegression(lam).fit_gram(G, C), "ridge", i)
        warm = None
        for i in np.argsort(-lasso_lams):                   # large -> small lam, warm starts
            m = LassoRegression(lasso_lams[i]).fit_gram(G, C, warm)
            warm = m.coef
            held_out(m, "lasso", i)
    return out


def fit_regressor(kind, lam, F, Y, scaling=SCALING):
    sc = Scaler(scaling).fit(F)
    model = (RidgeRegression(lam) if kind == "ridge" else LassoRegression(lam)).fit(sc.transform(F), Y)
    return sc, model


def n_aps_used(sc, coef, p=520):
    """Number of access points with at least one non-zero weight."""
    used = np.zeros(sc.keep.size, dtype=bool)
    used[np.flatnonzero(sc.keep)] = np.abs(coef).sum(axis=1) > 0
    return int((used.reshape(-1, p).any(axis=0)).sum()), used.reshape(-1, p).any(axis=0)


def summarize_cv(lams, cv):
    mean = cv["mse"].mean(0)
    se = cv["mse"].std(0, ddof=1) / np.sqrt(cv["mse"].shape[0])
    i_min, i_1se = select(lams, mean, se)
    return {"lams": lams.tolist(), "cv_mse": mean.tolist(), "cv_mse_se": se.tolist(),
            "cv_dist": cv["dist"].mean(0).tolist(), "i_min": i_min, "i_1se": i_1se}


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
log("loading data")
train, test = load_datasets()
labels = LabelMap(train.building, train.floor)
y_tr, y_te = labels.encode(train.building, train.floor), labels.encode(test.building, test.floor)
place = train.place_id()
fold = group_kfold_indices(place, K_FOLDS, SEED)
F_tr, F_te = features(train.S, "rssi"), features(test.S, "rssi")
P_tr, P_te = train.coords, test.coords
R = {"n_train": train.n, "n_test": test.n, "n_places": int(place.max() + 1),
     "classes": labels.names, "scaling": SCALING}
A = {}                                                        # arrays for the figures

# ----------------------------------------------------------------------------
# C. classification (done first: part B needs the predicted building)
# ----------------------------------------------------------------------------
R["classification"] = {}
for pen, lams in (("l2", SOFTMAX_L2_LAMS), ("l1", SOFTMAX_L1_LAMS)):
    err = np.zeros((K_FOLDS, len(lams)))            # joint building-floor error
    err_b, err_f = np.zeros_like(err), np.zeros_like(err)
    for f in range(K_FOLDS):
        tr, ho = fold != f, fold == f
        sc = Scaler(SCALING).fit(F_tr[tr])
        Xtr, Xho = sc.transform(F_tr[tr]), sc.transform(F_tr[ho])
        L = SoftmaxRegression.lipschitz(Xtr)
        warm = None
        for i in np.argsort(-lams):
            m = SoftmaxRegression(lams[i], pen).fit(Xtr, y_tr[tr], labels.K, warm, L)
            warm = (m.W, m.b)
            pred = m.predict(Xho)
            b_hat, f_hat = labels.decode(pred)
            err[f, i] = 1 - accuracy(y_tr[ho], pred)
            err_b[f, i] = 1 - accuracy(train.building[ho], b_hat)
            err_f[f, i] = 1 - accuracy(train.floor[ho], f_hat)
            log(f"softmax-{pen} fold {f} lam={lams[i]:g}: {m.n_iter} it, converged={m.converged}, "
                f"held-out error {err[f, i]:.4f}")
    mean, se = err.mean(0), err.std(0, ddof=1) / np.sqrt(K_FOLDS)
    i_min, i_1se = select(lams, mean, se)
    res = {"lams": lams.tolist(), "cv_err": mean.tolist(), "cv_err_se": se.tolist(),
           "cv_err_building": err_b.mean(0).tolist(), "cv_err_floor": err_f.mean(0).tolist(),
           "i_min": i_min, "i_1se": i_1se, "test": {}}

    # refit on all training data along the path (warm starts), test at the selected lam
    sc = Scaler(SCALING).fit(F_tr)
    Xtr, Xte = sc.transform(F_tr), sc.transform(F_te)
    L = SoftmaxRegression.lipschitz(Xtr)
    warm, n_used = None, np.zeros(len(lams), dtype=int)
    for i in np.argsort(-lams):
        m = SoftmaxRegression(lams[i], pen, tol=1e-5, max_iter=10000).fit(Xtr, y_tr, labels.K, warm, L)
        warm = (m.W, m.b)
        n_used[i], used = n_aps_used(sc, m.W)
        log(f"softmax-{pen} full fit lam={lams[i]:g}: {m.n_iter} it, converged={m.converged}, APs used {n_used[i]}")
        for tag, idx in (("min", i_min), ("1se", i_1se)):
            if i == idx:
                pred = m.predict(Xte)
                b_hat, f_hat = labels.decode(pred)
                res["test"][tag] = {
                    "lam": float(lams[i]), "aps_used": int(n_used[i]),
                    "train_acc": accuracy(y_tr, m.predict(Xtr)),
                    "acc_joint": accuracy(y_te, pred),
                    "acc_building": accuracy(test.building, b_hat),
                    "acc_floor": accuracy(test.floor, f_hat)}
                A[f"softmax_{pen}_{tag}_pred"] = pred
                A[f"softmax_{pen}_{tag}_W"] = m.W
                A[f"softmax_{pen}_{tag}_used"] = used
                A[f"softmax_{pen}_{tag}_confusion"] = confusion_matrix(y_te, pred, labels.K)
    res["aps_used_path"] = n_used.tolist()
    R["classification"][pen] = res
    log(f"softmax-{pen} done: {json.dumps(res['test'])}")

building_hat_te = labels.decode(A["softmax_l2_min_pred"])[0]     # stage 1 of part B

# ----------------------------------------------------------------------------
# A. global regression
# ----------------------------------------------------------------------------
log("A. global regression CV")
cv = cv_regression(F_tr, P_tr, fold)
R["regression_global"] = {}
for kind, lams in (("ridge", RIDGE_LAMS), ("lasso", LASSO_LAMS)):
    res = summarize_cv(lams, cv[kind])
    res["test"] = {}
    for tag in ("min", "1se") if kind == "lasso" else ("min",):
        lam = lams[res[f"i_{tag}"]]
        sc, m = fit_regressor(kind, lam, F_tr, P_tr)
        e_tr = position_errors(P_tr, m.predict(sc.transform(F_tr)))
        pred = m.predict(sc.transform(F_te))
        e = position_errors(P_te, pred)
        n_used, used = n_aps_used(sc, m.coef)
        res["test"][tag] = {"lam": float(lam), "aps_used": n_used, "train_mean": float(e_tr.mean()),
                            **error_summary(e)}
        A[f"global_{kind}_{tag}_pred"], A[f"global_{kind}_{tag}_err"] = pred, e
        A[f"global_{kind}_{tag}_coef"], A[f"global_{kind}_{tag}_used"] = m.coef, used
    R["regression_global"][kind] = res
    log(f"global {kind}: {json.dumps(res['test'])}")

# lasso path on the full training set: how many APs survive at each lam
sc = Scaler(SCALING).fit(F_tr)
Xtr = sc.transform(F_tr)
warm, path = None, np.zeros(len(LASSO_LAMS), dtype=int)
for i in np.argsort(-LASSO_LAMS):
    m = LassoRegression(LASSO_LAMS[i]).fit(Xtr, P_tr, warm)
    warm = m.coef
    path[i] = n_aps_used(sc, m.coef)[0]
R["regression_global"]["lasso"]["aps_used_path"] = path.tolist()

# ----------------------------------------------------------------------------
# B. building-wise regression
# ----------------------------------------------------------------------------
log("B. building-wise regression")
R["regression_buildingwise"] = {}
bw_cv = {}
for b in range(3):
    in_b = train.building == b
    bw_cv[b] = cv_regression(F_tr[in_b], P_tr[in_b], group_kfold_indices(place[in_b], K_FOLDS, SEED))
for kind, lams in (("ridge", RIDGE_LAMS), ("lasso", LASSO_LAMS)):
    res = {"per_building": {}, "test": {}}
    pred = np.zeros_like(P_te)
    used_any = np.zeros(520, dtype=bool)
    cv_sq, cv_d = 0.0, 0.0
    for b in range(3):
        in_b = train.building == b
        s = summarize_cv(lams, bw_cv[b][kind])
        lam = lams[s["i_min"]]
        sc, m = fit_regressor(kind, lam, F_tr[in_b], P_tr[in_b])
        route = building_hat_te == b                         # routed by PREDICTED building
        pred[route] = m.predict(sc.transform(F_te[route]))
        n_used, used = n_aps_used(sc, m.coef)
        used_any |= used
        s.update({"lam": float(lam), "aps_used": n_used, "n_train": int(in_b.sum())})
        res["per_building"][str(b)] = s
        cv_sq += s["cv_mse"][s["i_min"]] * in_b.mean()
        cv_d += s["cv_dist"][s["i_min"]] * in_b.mean()
        A[f"bw_{kind}_coef_b{b}"], A[f"bw_{kind}_used_b{b}"] = m.coef, used
    e = position_errors(P_te, pred)
    res["cv_mse"], res["cv_dist"] = float(cv_sq), float(cv_d)
    res["test"] = {"aps_used": int(used_any.sum()), **error_summary(e),
                   "mean_when_building_correct": float(e[building_hat_te == test.building].mean())}
    A[f"bw_{kind}_pred"], A[f"bw_{kind}_err"] = pred, e
    R["regression_buildingwise"][kind] = res
    log(f"building-wise {kind}: cv_dist={cv_d:.2f}  test={json.dumps(res['test'])}")

# ----------------------------------------------------------------------------
# D. input representation (ridge, global model)
# ----------------------------------------------------------------------------
log("D. representation study")
R["representation"] = {}
for kind, scaling in (("rssi", "zscore"), ("rssi", "global"), ("binary", "zscore"), ("both", "zscore")):
    Fa, Fb = features(train.S, kind), features(test.S, kind)
    lams = RIDGE_LAMS if scaling == "zscore" else RIDGE_LAMS / 1000.0
    s = summarize_cv(lams, cv_regression(Fa, P_tr, fold, scaling, lams, lams[:0])["ridge"])
    lam = lams[s["i_min"]]
    sc, m = fit_regressor("ridge", lam, Fa, P_tr, scaling)
    e = position_errors(P_te, m.predict(sc.transform(Fb)))
    R["representation"][f"{kind}/{scaling}"] = {"lam": float(lam), "cv_dist": s["cv_dist"][s["i_min"]],
                                                **error_summary(e)}
    log(f"  {kind}/{scaling}: {json.dumps(R['representation'][f'{kind}/{scaling}'])}")

# ----------------------------------------------------------------------------
# E. plain vs grouped cross-validation (ridge, global model)
# ----------------------------------------------------------------------------
log("E. plain vs grouped CV")
plain = summarize_cv(RIDGE_LAMS, cv_regression(F_tr, P_tr, kfold_indices(train.n, K_FOLDS, SEED),
                                               lasso_lams=LASSO_LAMS[:0])["ridge"])
R["cv_comparison"] = {"lams": RIDGE_LAMS.tolist(), "plain_cv_dist": plain["cv_dist"],
                      "grouped_cv_dist": R["regression_global"]["ridge"]["cv_dist"]}

# ----------------------------------------------------------------------------
# save
# ----------------------------------------------------------------------------
A.update(P_te=P_te, y_te=y_te, building_te=test.building, floor_te=test.floor, phone_te=test.phone,
         n_detected_te=(test.S > 0).sum(1), train_detect_count=(train.S > 0).sum(0))
np.savez_compressed("results/linear_arrays.npz", **A)
with open("results/linear_results.json", "w") as fh:
    json.dump(R, fh, indent=1)
log("saved results/linear_results.json and results/linear_arrays.npz")
