"""
make_nn_figures.py -- figures for Method 3 (run after run_nn.py and run_combine.py).

Run:  python make_nn_figures.py
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt

from data import load_datasets
from plotstyle import BLUE, ORANGE, AQUA, BUILDING_COLORS, INK, INK2, SEQ, save
from nn_pipeline import find_data_dir

M2 = os.path.join("..", "ujiloc_rf", "results")
M1 = os.path.join("..", "ujiloc", "results")


def main():
    R = json.load(open("results/nn_results.json"))
    A = np.load("results/nn_arrays.npz")
    have_comb = os.path.exists("results/combined_arrays.npz")
    C = np.load("results/combined_arrays.npz") if have_comb else None
    CR = json.load(open("results/combined_results.json")) if have_comb else None
    names = json.load(open(os.path.join(M2, "forest_results.json")))["classes"] if os.path.exists(M2) else \
        [f"C{k}" for k in range(13)]

    # ------------------------------------------------------------------ 1. pretraining
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    ax = axes[0]
    ep = np.arange(1, A["ae_train"].size + 1)
    ax.plot(ep, A["ae_train"], color=BLUE, label="Training scans, 20% of detected APs switched off")
    ax.plot(ep, A["ae_val"], color=ORANGE, label="Early-stopping scans, clean")
    best = int(np.argmin(A["ae_val"])) + 1
    ax.axvline(best, color=INK2, lw=0.8, ls=":")
    ax.set(yscale="log", xlabel="Epoch", ylabel="Mean squared reconstruction error",
           title="Denoising autoencoder: pretraining")
    ax.text(best, np.sqrt(A["ae_val"].min() * A["ae_train"].max()), f"kept: epoch {best} ", fontsize=8,
            color=INK2, va="center", ha="right")
    ax.legend(loc="upper right", fontsize=7.5)
    ax = axes[1]
    cp = R["code_vs_pca"]
    show = A["pca_k"] <= 256                             # all 465 components reconstruct exactly
    ax.plot(A["pca_k"][show], A["pca_err_test"][show], color=BLUE, label="PCA, test scans")
    ax.plot(A["pca_k"][show], A["pca_err_es"][show], color=BLUE, ls="--", label="PCA, early-stopping scans")
    ax.plot([64], [cp["ae_err_test"]], "o", color=ORANGE, ms=7, label="Autoencoder (64), test scans")
    ax.plot([64], [cp["ae_err_es"]], "s", color=ORANGE, ms=6, mfc="white", label="Autoencoder (64), early-stopping scans")
    ax.axvline(64, color=INK2, lw=0.8, ls=":")
    ax.set(xscale="log", yscale="log", xlabel="Size of the code (number of PCA components)",
           ylabel="Mean squared reconstruction error", title="Autoencoder code vs PCA")
    k_match = cp.get("pca_components_to_match_ae_test")
    if k_match:
        ax.annotate(f"PCA matches the autoencoder\nwith {k_match} components", (k_match, cp["ae_err_test"]),
                    textcoords="offset points", xytext=(-8, -38), ha="right", fontsize=8, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "nn_pretraining")

    # ------------------------------------------------------------------ 2. learning curves (seed 0)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for ax, key, scale, ylabel, title in ((axes[0], "val_class_err", 100, "Building-floor error (%)", "Classification"),
                                          (axes[1], "val_dist", 1, "Mean position error (m)", "Position")):
        for variant, color, label in (("pretrained", ORANGE, "Pretrained (autoencoder)"),
                                      ("random", BLUE, "Random initialisation")):
            h = A[f"hist_{variant}_{key}"] * scale
            ax.plot(np.arange(1, h.size + 1), h, color=color, label=label)
            b = int(np.argmin(A[f"hist_{variant}_val_loss"]))
            ax.plot([b + 1], [h[b]], "o", ms=8, mfc="none", mec=color, mew=1.4)
        lo, hi = np.percentile(np.r_[A[f"hist_pretrained_{key}"], A[f"hist_random_{key}"]] * scale, [0, 90])
        ax.set(xlabel="Epoch", ylabel=ylabel, title=f"{title}: error on the early-stopping scans",
               ylim=(0, hi * 1.6))
        ax.legend(loc="upper right", fontsize=7.5)
    fig.text(0.5, 0.005, "Circles: epoch kept by early stopping (lowest validation loss)", ha="center",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "nn_learning_curves")

    # ------------------------------------------------------------------ 3. pretrained vs random
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    for ax, key, scale, ylabel in ((axes[0], "class_err", 100, "Building-floor error (%)"),
                                   (axes[1], "dist_mean", 1, "Mean position error (m)")):
        for i, (variant, color) in enumerate((("pretrained", ORANGE), ("random", BLUE))):
            cv = R["cv"][variant]
            ax.errorbar([i - 0.12], [cv[key] * scale], [cv[key + "_se"] * scale], fmt="s", color=color, ms=6, capsize=3)
            folds = [r[key] * scale for r in cv["folds"]]
            ax.plot(np.full(len(folds), i - 0.12), folds, ".", color=color, alpha=0.45, ms=5)
            test = [r[key] * scale for r in R["final"][variant]]
            ax.plot(np.full(len(test), i + 0.12), test, "o", color=color, mfc="white", ms=6)
            ens = R[f"ensemble_{variant}"][key] * scale
            ax.plot([i + 0.12], [ens], "D", color=color, ms=6)
        ax.set_xticks([0, 1], ["Pretrained", "Random init."])
        ax.set_xlim(-0.6, 1.6)
        top = max(max(r[key] for r in R["final"][v]) for v in ("pretrained", "random")) * scale
        ax.set(ylabel=ylabel, ylim=(0, top * 1.15))
        ax.grid(axis="x", visible=False)
    fig.suptitle("Pretrained vs randomly initialised network: grouped CV (left of each pair) and test file (right)",
                 fontsize=10, fontweight="bold", x=0.01, ha="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="s", color=INK, ls="", label="CV mean ± 1 SE"),
               Line2D([], [], marker=".", color=INK, ls="", alpha=0.5, label="CV folds"),
               Line2D([], [], marker="o", color=INK, mfc="white", ls="", label="Test, single networks (3 seeds)"),
               Line2D([], [], marker="D", color=INK, ls="", label="Test, average of the 3 networks")]
    fig.legend(handles=handles, loc="lower center", ncols=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    save(fig, "nn_pretrained_vs_random")

    # ------------------------------------------------------------------ 4. confusion matrix
    cm = A["confusion"]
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
    m3 = R["method3"]
    ax.set_title(f"Neural network on the test set: building {100 * m3['acc_building']:.1f}%, "
                 f"floor {100 * m3['acc_floor']:.1f}%", fontsize=9)
    ax.grid(False)
    for k in (3.5, 7.5):
        ax.axhline(k, color=INK2, lw=0.8)
        ax.axvline(k, color=INK2, lw=0.8)
    save(fig, "nn_confusion_matrix")

    # ------------------------------------------------------------------ 5. error CDF of all methods
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    series = []
    if os.path.exists(M1):
        series.append(("Method 1: building-wise lasso", np.load(os.path.join(M1, "linear_arrays.npz"))["bw_lasso_err"], INK2, ":"))
    if os.path.exists(M2):
        series.append(("Method 2: random forest", np.load(os.path.join(M2, "forest_arrays.npz"))["reg_err"], BLUE, "-"))
    series.append(("Method 3: neural network", A["err"], ORANGE, "-"))
    if have_comb:
        series.append(("Forest + network", C["err"], AQUA, "--"))
    for label, e, color, ls in series:
        e = np.sort(e)
        ax.plot(e, np.arange(1, e.size + 1) / e.size, ls, color=color,
                label=f"{label} (mean {e.mean():.1f} m, median {np.median(e):.1f} m)")
    ax.set(xlim=(0, 60), ylim=(0, 1), xlabel="Position error on the test set (m)", ylabel="Share of test scans",
           title="Cumulative distribution of the test position error")
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "nn_error_cdf")

    # ------------------------------------------------------------------ 6. prediction map
    train, _ = load_datasets(find_data_dir(), verbose=False)
    panels = []
    if os.path.exists(M2):
        F = np.load(os.path.join(M2, "forest_arrays.npz"))
        panels.append(("Random forest", F["reg_pred"], float(F["reg_err"].mean())))
    panels.append(("Neural network", A["pos_pretrained"], float(A["err"].mean())))
    if len(panels) == 1 and have_comb:
        panels.append(("Forest + network", C["pos"], float(C["err"].mean())))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 3.7), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, P, err) in zip(axes, panels):
        ax.scatter(train.lon, train.lat, s=3, color="#c9c8c3", linewidths=0, label="Training reference points")
        for b in range(3):
            mask = A["building_te"] == b
            ax.scatter(P[mask, 0], P[mask, 1], s=6, color=BUILDING_COLORS[b], linewidths=0,
                       label=f"Prediction, true building {b}")
        ax.set_title(f"{title}: test predictions (mean error {err:.1f} m)", fontsize=9)
        ax.set_xlabel("Longitude (m)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Latitude (m)")
    axes[0].ticklabel_format(style="plain", useOffset=False)
    axes[0].legend(loc="lower left", markerscale=2.2, handletextpad=0.2, fontsize=7)
    fig.tight_layout()
    save(fig, "nn_prediction_map")

    # ------------------------------------------------------------------ 7. label efficiency (optional)
    if os.path.exists("results/label_efficiency.json"):
        LE = json.load(open("results/label_efficiency.json"))
        fr = LE["fractions"]
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
        for ax, key, scale, ylabel in ((axes[0], "class_err", 100, "Building-floor error on the test file (%)"),
                                       (axes[1], "dist_mean", 1, "Mean position error on the test file (m)")):
            for variant, color, label in (("pretrained", ORANGE, "Pretrained on all training fingerprints"),
                                          ("random", BLUE, "Random initialisation")):
                pts = [[r[key] * scale for r in LE["rows"] if r["variant"] == variant and r["fraction"] == f] for f in fr]
                ax.plot(fr, [np.mean(p) for p in pts], "-o", color=color, ms=4, label=label)
                for f, p in zip(fr, pts):
                    ax.plot([f] * len(p), p, ".", color=color, alpha=0.4, ms=5)
            ax.set(xscale="log", xlabel="Share of training reference points with labels", ylabel=ylabel, ylim=(0, None))
            ax.set_xticks(fr, [f"{100 * f:g}%" for f in fr])
            ax.minorticks_off()
            ax.legend(loc="upper right", fontsize=7.5)
        axes[0].set_title("When does pretraining help? (lines: mean of 2 seeds)")
        fig.tight_layout()
        save(fig, "nn_label_efficiency")


if __name__ == "__main__":
    main()
