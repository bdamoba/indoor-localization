"""
run_nn.py -- Method 3: neural network with autoencoder pretraining on UJIIndoorLoc.

Run:  python run_nn.py            (about 25-40 minutes)
Then: python run_combine.py       (seconds; needs Method 2's results)
      python make_nn_figures.py

Network (settings in nn_pipeline.DEFAULTS, chosen with tune_nn.py on the training file)
    input 465 APs -> 256 -> 128 -> 64 (ReLU, dropout)  = shared trunk
    classification head: 64 -> 64 -> 13 (softmax, building-floor class)
    regression head:     64 -> 64 -> 2  (longitude, latitude)
    loss: cross-entropy + w_reg * squared position error + L2 penalty; Adam; early stopping
Pretraining
    a denoising autoencoder 465 -> 256 -> 128 -> 64 -> 128 -> 256 -> 465 learns to
    reconstruct clean scans from scans with 20% of their detected APs switched off;
    its encoder initialises the trunk.

Protocol
    A. Grouped 5-fold CV with exactly the folds of Methods 1 and 2: pretrained vs
       randomly initialised network (same seed, same settings).  In every fold the
       autoencoder is trained only on that fold's training part.
    B. Final networks on the whole training file, 3 seeds each, pretrained and random.
       Method 3 = the average of the 3 pretrained networks (probabilities and positions).
       Every network is evaluated once on the test file.
    C. The autoencoder's 64-number code against PCA with 64 components:
       reconstruction error, and how well the same small network predicts from
       each frozen 64-number representation.
"""
import json
import os
import time
import numpy as np

from nn_pipeline import Prepared, Inputs, fit_network, predict, scores, group_holdout, DEFAULTS, ES_FRACTION
from neural_net import MultiTaskNet, PCA, train_multitask
from validation import group_kfold_indices, confusion_matrix

K_FOLDS, CV_SEED = 5, 0
SEEDS = (0, 1, 2)
t0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - t0:7.1f}s] {msg}", flush=True)


def fmt(s):
    return (f"class err {100 * s['class_err']:.2f}%  building err {100 * s['building_err']:.2f}%  "
            f"position {s['dist_mean']:.2f} m (median {s['dist_median']:.2f})")


def main():
    log(f"loading data (settings: {json.dumps(DEFAULTS)})")
    prep = Prepared(verbose=True)
    all_idx = np.arange(len(prep.y))
    R = {"settings": DEFAULTS, "seeds": list(SEEDS), "n_train": len(prep.y), "n_test": len(prep.y_te),
         "es_fraction": ES_FRACTION, "threads_note": "NumPy matrix routines use all cores of the machine"}
    A = {"P_te": prep.P_te, "y_te": prep.y_te, "building_te": prep.building_te, "floor_te": prep.floor_te}

    # ---------------------------------------------------------------- A. grouped CV
    fold = group_kfold_indices(prep.place, K_FOLDS, CV_SEED)
    cv = {"pretrained": [], "random": []}
    for k in range(K_FOLDS):
        tr, ho = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        for variant in ("pretrained", "random"):
            net, inp, hist, _, ae_hist = fit_network(prep, tr, {"pretrain": variant == "pretrained"}, seed=0)
            P, pos = predict(net, inp, prep.S[ho])
            s = scores(prep, P, pos, prep.y[ho], prep.P[ho])
            s["best_epoch"] = hist["best_epoch"]
            cv[variant].append(s)
            log(f"CV fold {k} {variant:10s}: {fmt(s)}  (best epoch {hist['best_epoch']})")
    R["cv"] = {}
    for variant, rows in cv.items():
        summ = {}
        for key in ("class_err", "building_err", "floor_err", "dist_mean", "dist_median"):
            v = np.array([r[key] for r in rows])
            summ[key] = float(v.mean())
            summ[key + "_se"] = float(v.std(ddof=1) / np.sqrt(K_FOLDS))
        summ["folds"] = rows
        R["cv"][variant] = summ
        log(f"CV {variant:10s}: class err {100 * summ['class_err']:.2f}% ± {100 * summ['class_err_se']:.2f}  "
            f"position {summ['dist_mean']:.2f} ± {summ['dist_mean_se']:.2f} m")

    # ---------------------------------------------------------------- B. final networks
    R["final"] = {"pretrained": [], "random": []}
    probs, posits = {"pretrained": [], "random": []}, {"pretrained": [], "random": []}
    ae_keep = None
    for seed in SEEDS:
        for variant in ("pretrained", "random"):
            t_fit = time.perf_counter()
            net, inp, hist, ae, ae_hist = fit_network(prep, all_idx, {"pretrain": variant == "pretrained"}, seed=seed)
            t_fit = time.perf_counter() - t_fit
            t_pred = time.perf_counter()
            P, pos = predict(net, inp, prep.S_te)
            t_pred = time.perf_counter() - t_pred
            s = scores(prep, P, pos, prep.y_te, prep.P_te)
            s.update(seed=seed, best_epoch=hist["best_epoch"], epochs_run=hist["epochs_run"],
                     train_seconds=t_fit, predict_seconds=t_pred,
                     pretrain_seconds=ae_hist["time"] if ae_hist else 0.0,
                     ae_best_epoch=ae_hist["best_epoch"] if ae_hist else None)
            R["final"][variant].append(s)
            probs[variant].append(P)
            posits[variant].append(pos)
            if seed == SEEDS[0]:
                A.update({f"hist_{variant}_{k}": np.array(v) for k, v in hist.items() if isinstance(v, list)})
                if ae_hist:
                    A["ae_train"], A["ae_val"] = np.array(ae_hist["train"]), np.array(ae_hist["val"])
                    ae_keep = (ae, inp)
            log(f"final {variant:10s} seed {seed}: {fmt(s)}  ({t_fit:.0f} s, best epoch {hist['best_epoch']})")

    for variant in ("pretrained", "random"):
        P, pos = np.mean(probs[variant], axis=0), np.mean(posits[variant], axis=0)
        s = scores(prep, P, pos, prep.y_te, prep.P_te)
        rows = R["final"][variant]
        s["single_seed_mean"] = {k: float(np.mean([r[k] for r in rows])) for k in ("class_err", "floor_err", "dist_mean", "dist_median")}
        s["single_seed_sd"] = {k: float(np.std([r[k] for r in rows], ddof=1)) for k in ("class_err", "floor_err", "dist_mean", "dist_median")}
        R[f"ensemble_{variant}"] = s
        A[f"proba_{variant}"], A[f"pos_{variant}"] = P, pos
        log(f"3-seed average {variant:10s}: {fmt(s)}")

    # details of Method 3 (= 3-seed average of the pretrained networks)
    P, pos = A["proba_pretrained"], A["pos_pretrained"]
    k_hat = P.argmax(1)
    b_hat, f_hat = prep.labels.decode(k_hat)
    e = np.sqrt(((pos - prep.P_te) ** 2).sum(1))
    nearest = np.array([np.argmin(((prep.P - q) ** 2).sum(1)) for q in pos])
    R["method3"] = {
        "acc_building": float((b_hat == prep.building_te).mean()), "acc_floor": float((f_hat == prep.floor_te).mean()),
        "acc_floor_per_building": [float((f_hat == prep.floor_te)[prep.building_te == b].mean()) for b in range(3)],
        "floor_errors_off_by_one": float((np.abs(f_hat - prep.floor_te)[f_hat != prep.floor_te] == 1).mean()),
        "dist_mean": float(e.mean()), "dist_median": float(np.median(e)), "dist_p90": float(np.percentile(e, 90)),
        "dist_per_building": [float(e[prep.building_te == b].mean()) for b in range(3)],
        "prediction_in_true_building": float((prep.train.building[nearest] == prep.building_te).mean()),
        "train_seconds_per_network": float(np.mean([r["train_seconds"] for r in R["final"]["pretrained"]])),
        "pretrain_seconds_per_network": float(np.mean([r["pretrain_seconds"] for r in R["final"]["pretrained"]])),
    }
    A["confusion"] = confusion_matrix(prep.y_te, k_hat, prep.K)
    A["err"] = e
    log(f"Method 3: {json.dumps(R['method3'])}")

    # ---------------------------------------------------------------- C. code vs PCA
    ae, inp = ae_keep
    es = group_holdout(prep.place, ES_FRACTION, seed=1000 + SEEDS[0])     # same split as the seed-0 network
    fit_rows, es_rows = all_idx[~es], all_idx[es]
    X, Xv, Xt = inp.x(prep.S[fit_rows]), inp.x(prep.S[es_rows]), inp.x(prep.S_te)
    pca = PCA(64).fit(X)
    ks = np.unique(np.r_[np.arange(1, 33), np.arange(32, 129, 8), np.arange(128, X.shape[1] + 1, 32), X.shape[1]])
    A["pca_k"] = ks
    A["pca_err_es"] = np.array([pca.reconstruction_error(Xv, k) for k in ks])
    A["pca_err_test"] = np.array([pca.reconstruction_error(Xt, k) for k in ks])
    R["code_vs_pca"] = {"ae_err_es": ae.reconstruction_error(Xv), "ae_err_test": ae.reconstruction_error(Xt),
                        "pca64_err_es": pca.reconstruction_error(Xv), "pca64_err_test": pca.reconstruction_error(Xt),
                        "pca64_explained_variance": float(pca.explained_ratio_all[:64].sum()),
                        "pca_components_to_match_ae_test": int(ks[np.argmax(A["pca_err_test"] <= ae.reconstruction_error(Xt))])
                        if (A["pca_err_test"] <= ae.reconstruction_error(Xt)).any() else None}
    log(f"reconstruction: {json.dumps(R['code_vs_pca'])}")

    # same small network on each frozen 64-number representation
    for name, enc in (("autoencoder code", lambda Z: ae.encode(Z)), ("PCA, 64 components", lambda Z: pca.transform(Z))):
        F, Fv, Ft = enc(X), enc(Xv), enc(Xt)
        mu, sd = F.mean(0), F.std(0) + 1e-6                   # standardise both representations the same way
        F, Fv, Ft = [((Z - mu) / sd).astype(np.float32) for Z in (F, Fv, Ft)]
        small = MultiTaskNet(64, prep.K, trunk=(64,), head_hidden=64, dropout=DEFAULTS["dropout"], seed=0)
        hist = train_multitask(small, F, prep.y[fit_rows], inp.t(prep.P[fit_rows]), np.zeros(F.shape, bool),
                               Fv, prep.y[es_rows], inp.t(prep.P[es_rows]), np.zeros(64, np.float32), inp.p_scale,
                               epochs=DEFAULTS["epochs"], batch=DEFAULTS["batch"], lr=DEFAULTS["lr"],
                               lam=DEFAULTS["lam"], w_reg=DEFAULTS["w_reg"], patience=DEFAULTS["patience"], seed=0)
        Pf, Tf = small.predict(Ft)
        s = scores(prep, Pf, inp.positions(Tf), prep.y_te, prep.P_te)
        s["best_epoch"] = hist["best_epoch"]
        R["code_vs_pca"][f"frozen: {name}"] = s
        log(f"frozen {name:20s}: {fmt(s)}")

    np.savez_compressed("results/nn_arrays.npz", **A)
    with open("results/nn_results.json", "w") as fh:
        json.dump(R, fh, indent=1)
    log("saved results/nn_results.json and results/nn_arrays.npz")


if __name__ == "__main__":
    main()
