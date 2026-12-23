"""
run_label_efficiency.py -- when does autoencoder pretraining help? (about 10-15 minutes)

Run after run_nn.py:  python run_label_efficiency.py

Pretraining needs only fingerprints, no labels.  To test whether it helps when
labels are scarce, the autoencoder is trained once on ALL training scans (inputs
only), and the network is then trained with labels from only a fraction of the
training reference points (2%, 5%, 10%, 25%, 50%), pretrained vs randomly
initialised, 2 seeds each.  The full-data results come from run_nn.py.
Early stopping uses 15% of the LABELLED reference points, as everywhere else.
With fewer labelled scans an epoch has fewer updates, so the epoch limit and
the patience are scaled by 1/fraction (capped), giving every run a comparable
number of updates.

Evaluation: the test file (an analysis of the method, no setting is chosen from it).
Writes results/label_efficiency.json.
"""
import json
import time
import numpy as np

from nn_pipeline import Prepared, Inputs, group_holdout, scores, DEFAULTS, ES_FRACTION
from neural_net import Autoencoder, MultiTaskNet, pretrain_autoencoder, train_multitask

FRACTIONS = (0.02, 0.05, 0.10, 0.25, 0.50)
SEEDS = (0, 1)


def main():
    t0 = time.perf_counter()
    cfg = DEFAULTS
    prep = Prepared()
    all_idx = np.arange(len(prep.y))
    es_all = group_holdout(prep.place, ES_FRACTION, seed=1000)          # same split as run_nn's seed-0 network
    inp = Inputs(prep, all_idx[~es_all], cfg["scaling"])
    X_all, D_all = inp.x(prep.S), inp.d(prep.D)
    X_te = inp.x(prep.S_te)

    ae = Autoencoder(X_all.shape[1], seed=0)
    ae_hist = pretrain_autoencoder(ae, X_all[~es_all], D_all[~es_all], X_all[es_all], inp.z0,
                                   epochs=cfg["ae_epochs"], batch=cfg["batch"], lr=cfg["lr"], lam=cfg["ae_lam"],
                                   mask_rate=cfg["ae_mask_rate"], patience=cfg["ae_patience"], seed=0)
    print(f"[{time.perf_counter() - t0:6.0f}s] autoencoder trained on all {len(all_idx)} training scans "
          f"(inputs only), best epoch {ae_hist['best_epoch']}", flush=True)

    rows = []
    places = np.unique(prep.place)
    for frac in FRACTIONS:
        for seed in SEEDS:
            rng = np.random.default_rng(500 + seed)
            chosen = rng.choice(places, size=max(4, int(round(frac * places.size))), replace=False)
            lab = np.flatnonzero(np.isin(prep.place, chosen))
            es = group_holdout(prep.place[lab], ES_FRACTION, seed=1000 + seed)
            fit_rows, es_rows = lab[~es], lab[es]
            scale = min(1.0 / frac, 20.0)
            for variant in ("pretrained", "random"):
                net = MultiTaskNet(X_all.shape[1], prep.K, head_hidden=cfg["head_hidden"], dropout=cfg["dropout"], seed=seed)
                if variant == "pretrained":
                    net.load_encoder(ae)
                hist = train_multitask(net, X_all[fit_rows], prep.y[fit_rows], inp.t(prep.P[fit_rows]), D_all[fit_rows],
                                       X_all[es_rows], prep.y[es_rows], inp.t(prep.P[es_rows]), inp.z0, inp.p_scale,
                                       epochs=int(cfg["epochs"] * scale), batch=cfg["batch"], lr=cfg["lr"], lam=cfg["lam"],
                                       w_reg=cfg["w_reg"], mask_rate=cfg["mask_rate"],
                                       patience=int(cfg["patience"] * scale), lr_patience=int(cfg["lr_patience"] * scale),
                                       seed=seed)
                P, T = net.predict(X_te)
                s = scores(prep, P, inp.positions(T), prep.y_te, prep.P_te)
                s.update(fraction=frac, seed=seed, variant=variant, n_labelled=int(lab.size),
                         n_points=int(chosen.size), best_epoch=hist["best_epoch"])
                rows.append(s)
                print(f"[{time.perf_counter() - t0:6.0f}s] {100 * frac:4.0f}% of points ({lab.size:5d} scans) seed {seed} "
                      f"{variant:10s}: class err {100 * s['class_err']:5.2f}%  position {s['dist_mean']:6.2f} m",
                      flush=True)

    full = json.load(open("results/nn_results.json"))["final"]
    for variant in ("pretrained", "random"):
        for r in full[variant][:len(SEEDS)]:
            rows.append({**{k: r[k] for k in ("class_err", "building_err", "floor_err", "dist_mean", "dist_median")},
                         "fraction": 1.0, "seed": r["seed"], "variant": variant, "n_labelled": len(prep.y)})
    json.dump({"fractions": list(FRACTIONS) + [1.0], "seeds": list(SEEDS), "rows": rows},
              open("results/label_efficiency.json", "w"), indent=1)
    print("saved results/label_efficiency.json")


if __name__ == "__main__":
    main()
