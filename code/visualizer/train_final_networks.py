"""
train_final_networks.py -- train the three final Method 3 networks and SAVE their weights.

run_nn.py saved only the predictions of the final networks.  The visualizer also runs
the network inside the browser, so it needs the weights.  This script repeats part B of
run_nn.py (pretrained variant, seeds 0, 1, 2, same settings, same code) and writes

    weights/networks.npz     weights, input means, coordinate scaling
    weights/check.json       how close these networks are to ../ujiloc_nn/results/nn_arrays.npz

On the machine that produced nn_arrays.npz the result should be identical (difference 0);
on another machine it is close but not equal, because of rounding in the matrix library.

Run from this folder:  python3 train_final_networks.py      (about 7 minutes)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NN_DIR = os.path.join(HERE, "..", "ujiloc_nn")
sys.path.insert(0, NN_DIR)
os.chdir(NN_DIR)                         # nn_pipeline looks for the data relative to its own folder
from nn_pipeline import Prepared, fit_network, predict, scores  # noqa: E402

SEEDS = (0, 1, 2)


def main():
    prep = Prepared(verbose=False)
    rows = np.arange(len(prep.y))
    W, probs, posits = {"ap_keep": np.flatnonzero(prep.keep), "class_pairs": prep.labels.pairs}, [], []
    for s in SEEDS:
        t = time.perf_counter()
        net, inp, hist, _, _ = fit_network(prep, rows, {"pretrain": True}, seed=s)
        P, pos = predict(net, inp, prep.S_te)
        probs.append(P)
        posits.append(pos)
        W[f"s{s}_cols"] = np.flatnonzero(inp.cols)          # which of the 465 inputs this network uses
        W[f"s{s}_mean"] = inp.scaler.mean
        W[f"s{s}_p_mean"], W[f"s{s}_p_scale"] = inp.p_mean, inp.p_scale
        for part, name in ((net.trunk, "trunk"), (net.cls_head, "cls"), (net.reg_head, "reg")):
            for i, layer in enumerate(part.dense_layers()):
                W[f"s{s}_{name}{i}_W"], W[f"s{s}_{name}{i}_b"] = layer.W, layer.b
        r = scores(prep, P, pos, prep.y_te, prep.P_te)
        print(f"seed {s}: class error {100 * r['class_err']:.2f}%, position {r['dist_mean']:.2f} m "
              f"(best epoch {hist['best_epoch']}, {time.perf_counter() - t:.0f} s)", flush=True)
    P, pos = np.mean(probs, axis=0), np.mean(posits, axis=0)
    W["proba"], W["pos"] = P, pos
    r = scores(prep, P, pos, prep.y_te, prep.P_te)
    old = np.load(os.path.join(NN_DIR, "results", "nn_arrays.npz"))
    gap = np.sqrt(((pos - old["pos_pretrained"]) ** 2).sum(1))
    check = {"floor_accuracy": 1 - r["floor_err"], "building_accuracy": 1 - r["building_err"],
             "dist_mean": r["dist_mean"], "dist_median": r["dist_median"], "dist_p90": r["dist_p90"],
             "gap_to_report_median_m": float(np.median(gap)), "gap_to_report_max_m": float(gap.max()),
             "same_class_as_report": float((P.argmax(1) == old["proba_pretrained"].argmax(1)).mean())}
    os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
    np.savez_compressed(os.path.join(HERE, "weights", "networks.npz"), **W)
    json.dump(check, open(os.path.join(HERE, "weights", "check.json"), "w"), indent=1)
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
