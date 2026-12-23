"""
run_nn_timing.py -- training and prediction time of the final network on ONE CPU core
(optional; about 2-4 minutes).  Comparable with Method 2's run_timing.py.

Run:  python run_nn_timing.py

The matrix routines are limited to one thread, then the final Method 3 network
(seed 0) is trained exactly as in run_nn.py: autoencoder pretraining, then
supervised training with early stopping.  Writes results/nn_timing.json.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json                                                      # noqa: E402
import time                                                      # noqa: E402
import numpy as np                                               # noqa: E402

from nn_pipeline import Prepared, fit_network, predict, scores   # noqa: E402


def main():
    prep = Prepared()
    t = time.perf_counter()
    net, inp, hist, ae, ae_hist = fit_network(prep, np.arange(len(prep.y)), {}, seed=0)
    total = time.perf_counter() - t
    t = time.perf_counter()
    P, pos = predict(net, inp, prep.S_te)
    t_pred = time.perf_counter() - t
    s = scores(prep, P, pos, prep.y_te, prep.P_te)
    out = {"pretrain_s": round(ae_hist["time"], 1), "supervised_s": round(hist["time"], 1),
           "total_train_s": round(total, 1), "predict_1111_s": round(t_pred, 4),
           "ae_epochs": len(ae_hist["val"]), "epochs": hist["epochs_run"], "best_epoch": hist["best_epoch"],
           "seconds_per_epoch": round(hist["time"] / hist["epochs_run"], 3),
           "test": {k: round(v, 4) for k, v in s.items()}, "note": "one CPU core (matrix routines on 1 thread)"}
    print(json.dumps(out, indent=1))
    json.dump(out, open("results/nn_timing.json", "w"), indent=1)
    print("saved results/nn_timing.json")


if __name__ == "__main__":
    main()
