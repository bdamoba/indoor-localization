"""
make_forest_figures.py -- figures for Method 2 from the files written by run_forest.py.

Run:  python make_forest_figures.py

If Method 1's folder ("ujiloc") sits next to this folder and contains its
results, the error CDF, the prediction map, the importance figure and the
comparison table also show Method 1.  Otherwise those parts show Method 2 alone.
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from data import load_datasets
from plotstyle import BLUE, ORANGE, AQUA, BUILDING_COLORS, INK, INK2, SEQ, save

METHOD1_DIR = os.path.join("..", "ujiloc", "results")


def main():
    R = json.load(open("results/forest_results.json"))
    A = np.load("results/forest_arrays.npz")
    names = R["classes"]
    m1 = None
    if os.path.exists(os.path.join(METHOD1_DIR, "linear_arrays.npz")):
        m1 = (json.load(open(os.path.join(METHOD1_DIR, "linear_results.json"))),
              np.load(os.path.join(METHOD1_DIR, "linear_arrays.npz")))
        print("  Method 1 results found -> comparisons included")
    else:
        print("  Method 1 results not found -> Method 2 only")
    C, G = R["classification"], R["regression"]

    # ------------------------------------------------------------------ 1. tuning
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
    for ax, res, scale, ylabel, title in (
            (axes[0], C, 100, "Grouped OOB misclassification (%)", "Classification forest: choosing the settings"),
            (axes[1], G, 1, "Grouped OOB mean position error (m)", "Regression forest: choosing the settings")):
        mf = res["grid"]["max_features"]
        oob = np.array(res["tuning_oob"]) * scale
        for a, (leaf, color) in enumerate(zip(res["grid"]["min_samples_leaf"], (BLUE, ORANGE, AQUA))):
            ax.plot(mf, oob[a], "-o", color=color, ms=4)
            ax.annotate(f"min_samples_leaf = {leaf}", (mf[0], oob[a, 0]), textcoords="offset points",
                        xytext=(-7, 0), ha="right", va="center", fontsize=8, color=INK)
        s_ = res["selected"]
        a = res["grid"]["min_samples_leaf"].index(s_["min_samples_leaf"])
        b = mf.index(s_["max_features"])
        ax.plot([mf[b]], [oob[a, b]], "o", ms=11, mfc="none", mec=INK, mew=1.2)
        ax.annotate("selected", (mf[b], oob[a, b]), textcoords="offset points", xytext=(0, -15),
                    ha="center", va="top", fontsize=8, color=INK)
        lo, hi = oob.min(), oob.max()
        ax.set(xscale="log", xlabel="Features tried at each split (max_features)", ylabel=ylabel, title=title,
               xlim=(mf[0] / 4.5, mf[-1] * 1.25), ylim=(lo - 0.18 * (hi - lo), hi + 0.08 * (hi - lo)))
        ax.set_xticks(mf, [str(v) for v in mf])
        ax.minorticks_off()
    fig.tight_layout()
    save(fig, "rf_tuning")

    # ------------------------------------------------------------------ 2. OOB vs number of trees
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, res, key, task, scale, ylabel, title in (
            (axes[0], C, "cls", "classification", 100, "Misclassification (%)", "Classification: error vs number of trees"),
            (axes[1], G, "reg", "regression", 1, "Mean position error (m)", "Regression: error vs number of trees")):
        g, p = A[f"{key}_oob_curve_group"] * scale, A[f"{key}_oob_curve_plain"] * scale
        ax.plot(np.arange(1, g.size + 1), g, color=ORANGE, label="OOB error, grouped bootstrap (reference points)")
        ax.plot(np.arange(1, p.size + 1), p, color=BLUE, label="OOB error, plain bootstrap (scans)")
        n_cv = R["trees"]["cv"][task]
        ax.errorbar([n_cv], [res["cv_err"] * scale], [res["cv_err_se"] * scale], fmt="s", color=INK, ms=5,
                    capsize=3, label="Grouped 5-fold CV, same folds as Method 1 (±1 SE)")
        test = (1 - res["test"]["acc_joint"]) * 100 if key == "cls" else res["test"]["mean"]
        ax.axhline(test, color=INK2, lw=1.0, ls=":", label="Error on the test file")
        unit = "%" if key == "cls" else " m"
        ax.text(g.size * 0.5, test, f"test {test:.1f}{unit}", ha="center", va="bottom", fontsize=8, color=INK2)
        top = max(test, np.max(g[min(9, g.size - 1):])) * 1.2
        ax.set(xlabel="Number of trees", ylabel=ylabel, title=title, ylim=(0, top), xlim=(0, g.size + 5))
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncols=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "rf_oob_curves")

    # ------------------------------------------------------------------ 3. confusion matrix
    cm = A["cls_confusion"]
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    share = cm / cm.sum(1, keepdims=True)
    ax.imshow(share, cmap=SEQ, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7.5,
                        color="white" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Predicted class", ylabel="True class")
    t = C["test"]
    ax.set_title(f"Random forest on the test set: building {100 * t['acc_building']:.1f}%, "
                 f"floor {100 * t['acc_floor']:.1f}%", fontsize=9)
    ax.grid(False)
    for k in (3.5, 7.5):
        ax.axhline(k, color=INK2, lw=0.8)
        ax.axvline(k, color=INK2, lw=0.8)
    save(fig, "rf_confusion_matrix")

    # ------------------------------------------------------------------ 4. error CDF
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    series = [("Random forest", A["reg_err"], ORANGE, "-")]
    if m1:
        series = [("Method 1: global ridge", m1[1]["global_ridge_min_err"], INK2, ":"),
                  ("Method 1: building-wise lasso", m1[1]["bw_lasso_err"], BLUE, "-")] + series
    for label, e, color, ls in series:
        e = np.sort(e)
        ax.plot(e, np.arange(1, e.size + 1) / e.size, ls, color=color,
                label=f"{label} (mean {e.mean():.1f} m, median {np.median(e):.1f} m)")
    ax.set(xlim=(0, 100), ylim=(0, 1), xlabel="Position error on the test set (m)", ylabel="Share of test scans",
           title="Cumulative distribution of the test position error")
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "rf_error_cdf")

    # ------------------------------------------------------------------ 5. prediction map
    train, test = load_datasets(find_data_dir(), verbose=False)
    panels = [("Random forest", A["reg_pred"], G["test"]["mean"])]
    if m1:
        panels = [("Method 1: building-wise ridge", m1[1]["bw_ridge_pred"],
                   m1[0]["regression_buildingwise"]["ridge"]["test"]["mean"])] + panels
    else:
        panels = [("True test positions", A["P_te"], 0.0)] + panels
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharex=True, sharey=True)
    for ax, (title, P, err) in zip(axes, panels):
        ax.scatter(train.lon, train.lat, s=3, color="#c9c8c3", linewidths=0, label="Training reference points")
        for b in range(3):
            mask = A["building_te"] == b
            ax.scatter(P[mask, 0], P[mask, 1], s=6, color=BUILDING_COLORS[b], linewidths=0,
                       label=f"Prediction, true building {b}")
        ax.set_title(f"{title} (mean error {err:.1f} m)" if err else title, fontsize=9)
        ax.set_xlabel("Longitude (m)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Latitude (m)")
    axes[0].ticklabel_format(style="plain", useOffset=False)
    axes[0].legend(loc="lower left", markerscale=2.2, handletextpad=0.2, fontsize=7)
    fig.tight_layout()
    save(fig, "rf_prediction_map")

    # ------------------------------------------------------------------ 6. importance
    keep = A["ap_kept"]
    count = A["train_detect_count"][keep]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), sharex=True)
    imp_summary = {}
    for ax, key, m1key, title in ((axes[0], "cls", "softmax_l1_1se_used", "Classification forest"),
                                  (axes[1], "reg", "global_lasso_1se_used", "Regression forest")):
        imp_raw = A[f"{key}_importance"] * 100
        floor = 1e-4                                  # % ; smaller values are drawn on the bottom edge
        imp = np.maximum(imp_raw, floor)
        n_floor = int((imp_raw < floor).sum())
        if m1:
            kept = m1[1][m1key][keep]
            ax.scatter(count[kept], imp[kept], s=10, color=BLUE, linewidths=0, label="Kept by the L1 model of Method 1")
            ax.scatter(count[~kept], imp[~kept], s=10, color=ORANGE, linewidths=0,
                       label="Dropped by the L1 model of Method 1")
            ax.legend(loc="upper left", fontsize=7.5, markerscale=1.5)
            imp_summary[key] = {"share_of_importance_on_aps_dropped_by_L1": float(imp_raw[~kept].sum() / 100),
                                "aps_dropped_by_L1": int((~kept).sum())}
        else:
            ax.scatter(count, imp, s=10, color=BLUE, linewidths=0)
        top10 = np.sort(imp_raw)[::-1][:10].sum()
        imp_summary.setdefault(key, {})["share_of_importance_top_10_aps"] = float(top10 / 100)
        imp_summary[key]["aps_below_0.0001_percent"] = n_floor
        ax.set(xscale="log", yscale="log", ylabel="Importance (% of total)",
               xlabel=f"Training scans in which the access point is detected\n"
                      f"({n_floor} APs with importance below 0.0001% are drawn on the bottom line)",
               title=f"{title}: importance of each access point")
        ax.set_ylim(floor / 2, imp.max() * 3)
    fig.tight_layout()
    save(fig, "rf_importance")
    json.dump(imp_summary, open("results/importance_summary.json", "w"), indent=1)
    print("  " + json.dumps(imp_summary))

    # ------------------------------------------------------------------ 7. comparison table
    rows = [("Building accuracy (test)", f"{100 * C['test']['acc_building']:.1f}%"),
            ("Floor accuracy (test)", f"{100 * C['test']['acc_floor']:.1f}%"),
            ("Building+floor CV error", f"{100 * C['cv_err']:.2f}%"),
            ("Position: mean test error", f"{G['test']['mean']:.1f} m"),
            ("Position: median test error", f"{G['test']['median']:.1f} m"),
            ("Position: 90th percentile", f"{G['test']['p90']:.1f} m"),
            ("Position: CV mean error", f"{G['cv_err']:.1f} m")]
    if m1:
        L = m1[0]
        s = L["classification"]["l2"]
        bw = L["regression_buildingwise"]["lasso"]
        m1vals = [f"{100 * s['test']['min']['acc_building']:.1f}%", f"{100 * s['test']['min']['acc_floor']:.1f}%",
                  f"{100 * s['cv_err'][s['i_min']]:.2f}%", f"{bw['test']['mean']:.1f} m",
                  f"{bw['test']['median']:.1f} m", f"{bw['test']['p90']:.1f} m", f"{bw['cv_dist']:.1f} m"]
        lines = ["| | Method 1 (softmax L2 / building-wise lasso) | Method 2 (random forest) |", "|---|---|---|"]
        lines += [f"| {r[0]} | {v} | {r[1]} |" for r, v in zip(rows, m1vals)]
    else:
        lines = ["| | Random forest |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    open("results/comparison_table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def find_data_dir():
    for d in ("data", os.path.join("..", "ujiloc", "data")):
        if os.path.exists(os.path.join(d, "trainingData.csv")):
            return d
    raise FileNotFoundError("trainingData.csv not found in ./data or ../ujiloc/data")


if __name__ == "__main__":
    main()
