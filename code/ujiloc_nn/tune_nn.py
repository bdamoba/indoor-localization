"""
tune_nn.py -- how the network settings were chosen (optional; about 15-25 minutes).

Run:  python tune_nn.py            (about 10-15 minutes)

Only the TRAINING file is used.  20% of its reference points (a fixed random
choice, different from the CV folds) form a validation set; the network is
trained on the other 80% (with its own early-stopping points) and scored on
the validation points.  Starting from a base setting, one setting is changed
at a time.  The test file is never loaded into the comparison.

The settings used in run_nn.py (nn_pipeline.DEFAULTS) were chosen from this table.
Results: results/tuning.json and results/tuning.md
"""
import json
import time
import numpy as np

from nn_pipeline import Prepared, fit_network, predict, scores, group_holdout, DEFAULTS

SPLIT_SEED = 123
VARIANTS = [
    ("base (DEFAULTS)", {}),
    ("dropout 0.1", {"dropout": 0.1}),
    ("dropout 0.2", {"dropout": 0.2}),
    ("position loss weight 1", {"w_reg": 1.0}),
    ("position loss weight 3", {"w_reg": 3.0}),
    ("position loss weight 30", {"w_reg": 30.0}),
    ("weight decay 1e-5", {"lam": 1e-5}),
    ("weight decay 1e-3", {"lam": 1e-3}),
    ("no input masking", {"mask_rate": 0.0}),
    ("input masking 0.25", {"mask_rate": 0.25}),
    ("per-AP z-score scaling", {"scaling": "zscore"}),
    ("no pretraining (random init)", {"pretrain": False}),
]


def main():
    prep = Prepared()
    val = group_holdout(prep.place, 0.20, SPLIT_SEED)
    tr_idx, va_idx = np.flatnonzero(~val), np.flatnonzero(val)
    print(f"tuning split: {tr_idx.size} training scans, {va_idx.size} validation scans "
          f"({np.unique(prep.place[va_idx]).size} reference points)", flush=True)
    cache, rows = {}, []
    for name, change in VARIANTS:
        t0 = time.perf_counter()
        net, inp, hist, _, _ = fit_network(prep, tr_idx, change, seed=0, ae_cache=cache)
        P, pos = predict(net, inp, prep.S[va_idx])
        s = scores(prep, P, pos, prep.y[va_idx], prep.P[va_idx])
        s.update(setting=name, change=change, best_epoch=hist["best_epoch"], seconds=time.perf_counter() - t0)
        rows.append(s)
        print(f"{name:34s} class error {100 * s['class_err']:5.2f}%  floor error {100 * s['floor_err']:5.2f}%  "
              f"position {s['dist_mean']:5.2f} m (median {s['dist_median']:5.2f})  "
              f"best epoch {s['best_epoch']:3d}  {s['seconds']:4.0f} s", flush=True)
    json.dump({"defaults": DEFAULTS, "split_seed": SPLIT_SEED, "rows": rows}, open("results/tuning.json", "w"), indent=1)
    lines = ["| Setting | Class error | Floor error | Mean position error | Median | Best epoch |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['setting']} | {100 * r['class_err']:.2f}% | {100 * r['floor_err']:.2f}% | {r['dist_mean']:.2f} m | "
              f"{r['dist_median']:.2f} m | {r['best_epoch']} |" for r in rows]
    open("results/tuning.md", "w").write("\n".join(lines) + "\n")
    print("saved results/tuning.json and results/tuning.md")


if __name__ == "__main__":
    main()
