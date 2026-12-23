"""
run_combine.py -- combine the methods and compare all of them (seconds).

Run after run_nn.py, with Method 1's folder ("ujiloc") and Method 2's folder
("ujiloc_rf") next to this one, each with its results:
    python run_combine.py

Combined system (fixed in advance, NOT chosen on the test file):
    random forest + neural network, equal weights:
        class probabilities  = (forest probabilities + network probabilities) / 2
        position             = (forest position + network position) / 2
Two other combinations are reported for reference only:
    majority vote of the three classifiers (Method 1 softmax L2, forest, network;
        if all three disagree, the forest+network average decides)
    equal-weight average of the three position predictions
        (Method 1 building-wise lasso, forest, network)

Writes results/combined_results.json, results/combined_arrays.npz and
results/comparison_all.md (one table with every method).
"""
import json
import os
import numpy as np

from data import LabelMap

M1, M2 = os.path.join("..", "ujiloc", "results"), os.path.join("..", "ujiloc_rf", "results")


def summary(labels, k_hat, pos, y, building, floor, P_true):
    b_hat, f_hat = labels.decode(k_hat)
    out = {}
    if k_hat is not None:
        out.update(acc_building=float((b_hat == building).mean()), acc_floor=float((f_hat == floor).mean()),
                   acc_joint=float((k_hat == y).mean()))
    if pos is not None:
        e = np.sqrt(((pos - P_true) ** 2).sum(1))
        out.update(dist_mean=float(e.mean()), dist_median=float(np.median(e)), dist_p90=float(np.percentile(e, 90)),
                   dist_per_building=[float(e[building == b].mean()) for b in range(3)])
    return out


def main():
    for d in (M1, M2):
        if not os.path.exists(d):
            raise FileNotFoundError(f"{d} not found: keep this folder next to 'ujiloc' and 'ujiloc_rf' with their results")
    L, Lr = np.load(os.path.join(M1, "linear_arrays.npz")), json.load(open(os.path.join(M1, "linear_results.json")))
    F, Fr = np.load(os.path.join(M2, "forest_arrays.npz")), json.load(open(os.path.join(M2, "forest_results.json")))
    N, Nr = np.load("results/nn_arrays.npz"), json.load(open("results/nn_results.json"))
    y, building, floor, P_true = N["y_te"], N["building_te"], N["floor_te"], N["P_te"]
    assert np.array_equal(y, F["y_te"]) and np.array_equal(P_true, F["P_te"]), "test files do not match"
    names = Fr["classes"]
    labels = LabelMap(np.array([int(n[1]) for n in names]), np.array([int(n[3]) for n in names]))

    m1_cls, m1_pos = L["softmax_l2_min_pred"], L["bw_lasso_pred"]
    rf_proba, rf_pos = F["cls_proba"], F["reg_pred"]
    nn_proba, nn_pos = N["proba_pretrained"], N["pos_pretrained"]

    comb_proba, comb_pos = (rf_proba + nn_proba) / 2, (rf_pos + nn_pos) / 2
    votes = np.stack([m1_cls, rf_proba.argmax(1), nn_proba.argmax(1)], axis=1)
    vote = comb_proba.argmax(1).copy()
    for i, v in enumerate(votes):
        vals, cnt = np.unique(v, return_counts=True)
        if cnt.max() >= 2:
            vote[i] = vals[cnt.argmax()]
    pos3 = (m1_pos + rf_pos + nn_pos) / 3

    R = {
        "method1": summary(labels, m1_cls, m1_pos, y, building, floor, P_true),
        "method2": summary(labels, rf_proba.argmax(1), rf_pos, y, building, floor, P_true),
        "method3": summary(labels, nn_proba.argmax(1), nn_pos, y, building, floor, P_true),
        "combined_rf_nn": summary(labels, comb_proba.argmax(1), comb_pos, y, building, floor, P_true),
        "reference_vote_of_three": summary(labels, vote, None, y, building, floor, P_true),
        "reference_average_of_three_positions": summary(labels, None, pos3, y, building, floor, P_true),
    }
    e_rf = np.sqrt(((rf_pos - P_true) ** 2).sum(1))
    e_nn = np.sqrt(((nn_pos - P_true) ** 2).sum(1))
    e_c = np.sqrt(((comb_pos - P_true) ** 2).sum(1))
    R["share_of_scans_combined_beats_rf"] = float((e_c < e_rf).mean())
    R["share_of_scans_nn_beats_rf"] = float((e_nn < e_rf).mean())
    R["error_correlation_rf_nn"] = float(np.corrcoef(e_rf, e_nn)[0, 1])
    k_c = comb_proba.argmax(1)
    b_c, f_c = labels.decode(k_c)
    R["combined_rf_nn"]["acc_floor_per_building"] = [float((f_c == floor)[building == b].mean()) for b in range(3)]
    R["combined_rf_nn"]["floor_errors_off_by_one"] = float((np.abs(f_c - floor)[f_c != floor] == 1).mean())

    # one table with every method (CV columns: grouped 5-fold CV, same folds everywhere)
    s2, cvn = Lr["classification"]["l2"], Nr["cv"]["pretrained"]
    rows = [
        ("Building accuracy", "{:.1f}%".format(100 * R["method1"]["acc_building"]), "{:.1f}%".format(100 * R["method2"]["acc_building"]),
         "{:.1f}%".format(100 * R["method3"]["acc_building"]), "{:.1f}%".format(100 * R["combined_rf_nn"]["acc_building"])),
        ("Floor accuracy", "{:.1f}%".format(100 * R["method1"]["acc_floor"]), "{:.1f}%".format(100 * R["method2"]["acc_floor"]),
         "{:.1f}%".format(100 * R["method3"]["acc_floor"]), "{:.1f}%".format(100 * R["combined_rf_nn"]["acc_floor"])),
        ("Building-floor CV error", "{:.2f}%".format(100 * s2["cv_err"][s2["i_min"]]),
         "{:.2f}%".format(100 * Fr["classification"]["cv_err"]), "{:.2f}%".format(100 * cvn["class_err"]), "–"),
        ("Position: mean error", "{:.1f} m".format(R["method1"]["dist_mean"]), "{:.1f} m".format(R["method2"]["dist_mean"]),
         "{:.1f} m".format(R["method3"]["dist_mean"]), "{:.1f} m".format(R["combined_rf_nn"]["dist_mean"])),
        ("Position: median error", "{:.1f} m".format(R["method1"]["dist_median"]), "{:.1f} m".format(R["method2"]["dist_median"]),
         "{:.1f} m".format(R["method3"]["dist_median"]), "{:.1f} m".format(R["combined_rf_nn"]["dist_median"])),
        ("Position: 90th percentile", "{:.1f} m".format(R["method1"]["dist_p90"]), "{:.1f} m".format(R["method2"]["dist_p90"]),
         "{:.1f} m".format(R["method3"]["dist_p90"]), "{:.1f} m".format(R["combined_rf_nn"]["dist_p90"])),
        ("Position: CV mean error", "{:.1f} m".format(Lr["regression_buildingwise"]["lasso"]["cv_dist"]),
         "{:.1f} m".format(Fr["regression"]["cv_err"]), "{:.1f} m".format(cvn["dist_mean"]), "–"),
    ]
    lines = ["| Test file | Method 1 (softmax L2 / building-wise lasso) | Method 2 (random forest) | "
             "Method 3 (neural network) | Forest + network |", "|---|---|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    open("results/comparison_all.md", "w").write("\n".join(lines) + "\n")
    np.savez_compressed("results/combined_arrays.npz", proba=comb_proba, pos=comb_pos, err=e_c, vote=vote, pos3=pos3)
    json.dump(R, open("results/combined_results.json", "w"), indent=1)
    print("\n".join(lines))
    print(json.dumps({k: R[k] for k in ("reference_vote_of_three", "reference_average_of_three_positions",
                                        "share_of_scans_combined_beats_rf", "share_of_scans_nn_beats_rf",
                                        "error_correlation_rf_nn")}, indent=1))
    print("saved results/combined_results.json, results/combined_arrays.npz, results/comparison_all.md")


if __name__ == "__main__":
    main()
