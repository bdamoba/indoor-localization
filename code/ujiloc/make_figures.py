"""
make_figures.py -- figures for Method 1 from the files written by run_linear.py.

Run:  python make_figures.py
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from data import load_datasets
from plotstyle import BLUE, ORANGE, AQUA, BUILDING_COLORS, INK, INK2, GRID, SEQ, save

R = json.load(open("results/linear_results.json"))
A = np.load("results/linear_arrays.npz")
names = R["classes"]


def mark(ax, x, y, which):
    """Mark a selected lam: hollow circle = CV minimum, hollow square = one-standard-error rule."""
    style = {"min": ("o", 10, "CV minimum"), "1se": ("s", 9, "1-SE rule")}[which]
    ax.plot([x], [y], style[0], ms=style[1], mfc="none", mec=INK, mew=1.2, zorder=5, label=style[2])


# ------------------------------------------------------------------ 1. regression: CV curves
g = R["regression_global"]
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.1))
for ax, kind, color in ((axes[0], "ridge", BLUE), (axes[1], "lasso", ORANGE)):
    r = g[kind]
    lam, d = np.array(r["lams"]), np.array(r["cv_dist"])
    ax.plot(lam, d, "-o", color=color, ms=3.5)
    mark(ax, lam[r["i_min"]], d[r["i_min"]], "min")
    if kind == "lasso":
        mark(ax, lam[r["i_1se"]], d[r["i_1se"]], "1se")
    ax.legend(loc="upper left")
    ax.set(xscale="log", xlabel=r"Penalty strength $\lambda$", ylabel="CV mean position error (m)",
           title=f"{kind.capitalize()}: grouped 5-fold CV error")
r = g["lasso"]
axes[2].plot(r["lams"], r["aps_used_path"], "-o", color=ORANGE, ms=3.5)
axes[2].set(xscale="log", xlabel=r"Penalty strength $\lambda$", ylabel="Access points with non-zero weight",
            title="Lasso: access points kept", ylim=(0, 480))
fig.tight_layout()
save(fig, "linear_regression_cv")

# ------------------------------------------------------------------ 2. classification: CV curves
c = R["classification"]
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.1))
for ax, pen in ((axes[0], "l2"), (axes[1], "l1")):
    r = c[pen]
    lam = np.array(r["lams"])
    err, se = 100 * np.array(r["cv_err"]), 100 * np.array(r["cv_err_se"])
    ax.plot(lam, err, "-o", color=BLUE, ms=3.5, label="Building + floor (bars: ±1 SE over folds)")
    ax.vlines(lam, err - se, err + se, color=BLUE, lw=1.0)
    ax.plot(lam, 100 * np.array(r["cv_err_building"]), "-o", color=ORANGE, ms=3.5, label="Building only")
    mark(ax, lam[r["i_min"]], err[r["i_min"]], "min")
    mark(ax, lam[r["i_1se"]], err[r["i_1se"]], "1se")
    ax.set(xscale="log", xlabel=r"Penalty strength $\lambda$", ylabel="CV misclassification (%)",
           title=f"Softmax with {pen.upper()} penalty: CV error", ylim=(0, None))
    ax.legend(loc="upper left")
r = c["l1"]
axes[2].plot(r["lams"], r["aps_used_path"], "-o", color=BLUE, ms=3.5)
axes[2].set(xscale="log", xlabel=r"Penalty strength $\lambda$", ylabel="Access points with non-zero weight",
            title="L1 softmax: access points kept", ylim=(0, 480))
fig.tight_layout()
save(fig, "linear_classification_cv")

# ------------------------------------------------------------------ 3. test error CDF
fig, ax = plt.subplots(figsize=(5.6, 3.5))
series = (("Global ridge", A["global_ridge_min_err"], BLUE, "-"),
          ("Building-wise ridge", A["bw_ridge_err"], ORANGE, "-"),
          ("Building-wise lasso", A["bw_lasso_err"], AQUA, "--"))
for label, e, color, ls in series:
    e = np.sort(e)
    ax.plot(e, np.arange(1, e.size + 1) / e.size, ls, color=color,
            label=f"{label} (mean {e.mean():.1f} m, median {np.median(e):.1f} m)")
ax.set(xlim=(0, 150), ylim=(0, 1), xlabel="Position error on the test set (m)", ylabel="Share of test scans",
       title="Cumulative distribution of the test position error")
ax.legend(loc="lower right")
save(fig, "linear_error_cdf")

# ------------------------------------------------------------------ 4. where the predictions land
train, test = load_datasets(verbose=False)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharex=True, sharey=True)
for ax, key, title in ((axes[0], "global_ridge_min_pred", "Global ridge"), (axes[1], "bw_ridge_pred", "Building-wise ridge")):
    ax.scatter(train.lon, train.lat, s=3, color="#c9c8c3", linewidths=0, label="Training reference points")
    for b in range(3):
        m = A["building_te"] == b
        ax.scatter(A[key][m, 0], A[key][m, 1], s=6, color=BUILDING_COLORS[b], linewidths=0,
                   label=f"Prediction, true building {b}")
    e = np.sqrt(((A[key] - A["P_te"]) ** 2).sum(1))
    ax.set_title(f"{title}: test predictions (mean error {e.mean():.1f} m)", fontsize=9)
    ax.set_xlabel("Longitude (m)")
    ax.set_aspect("equal")
axes[0].set_ylabel("Latitude (m)")
axes[0].ticklabel_format(style="plain", useOffset=False)
axes[0].legend(loc="lower left", markerscale=2.2, handletextpad=0.2, fontsize=7)
fig.tight_layout()
save(fig, "linear_prediction_map")

# ------------------------------------------------------------------ 5. confusion matrix
C = A["softmax_l2_min_confusion"]
fig, ax = plt.subplots(figsize=(5.8, 5.0))
share = C / C.sum(1, keepdims=True)
ax.imshow(share, cmap=SEQ, vmin=0, vmax=1)
for i in range(C.shape[0]):
    for j in range(C.shape[1]):
        if C[i, j]:
            ax.text(j, i, C[i, j], ha="center", va="center", fontsize=7.5,
                    color="white" if share[i, j] > 0.55 else INK)
ax.set_xticks(range(len(names)), names, rotation=90)
ax.set_yticks(range(len(names)), names)
ax.set(xlabel="Predicted class", ylabel="True class")
t = c["l2"]["test"]["min"]
ax.set_title(f"Softmax (L2) on the test set: building {100 * t['acc_building']:.1f}%, floor {100 * t['acc_floor']:.1f}%")
ax.grid(False)
for k in (3.5, 7.5):                                           # building boundaries
    ax.axhline(k, color=INK2, lw=0.8)
    ax.axvline(k, color=INK2, lw=0.8)
save(fig, "linear_confusion_matrix")

# ------------------------------------------------------------------ 6. plain vs grouped CV
v = R["cv_comparison"]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.plot(v["lams"], v["plain_cv_dist"], "-o", color=BLUE, ms=3.5, label="Plain 5-fold CV (scans shuffled)")
ax.plot(v["lams"], v["grouped_cv_dist"], "-o", color=ORANGE, ms=3.5, label="Grouped 5-fold CV (whole reference points held out)")
t = g["ridge"]["test"]["min"]
ax.axhline(t["mean"], color=INK2, lw=1.0, ls=":")
ax.text(v["lams"][0], t["mean"] - 1.0, f"Test error of the selected model ({t['mean']:.1f} m)", va="top", fontsize=8, color=INK2)
ax.set(xscale="log", xlabel=r"Penalty strength $\lambda$", ylabel="Mean position error (m)", ylim=(0, 58),
       title="Global ridge: two ways of cross-validating")
ax.legend(loc="lower left")
save(fig, "linear_cv_plain_vs_grouped")

# ------------------------------------------------------------------ 7. which access points survive the L1 penalty
count = A["train_detect_count"]
seen = count > 0
reg, cls = A["global_lasso_1se_used"], A["softmax_l1_1se_used"]
edges, bin_names = [1, 10, 100, 1000, 10 ** 6], ["1-9", "10-99", "100-999", "1000+"]
fig, ax = plt.subplots(figsize=(5.6, 3.1))
x, w = np.arange(4), 0.38
summary = {"aps_seen_in_training": int(seen.sum()), "kept_by_lasso_regression": int(reg.sum()),
           "kept_by_l1_softmax": int(cls.sum()), "kept_by_both": int((reg & cls).sum()),
           "kept_by_neither": int((seen & ~reg & ~cls).sum()), "bins": {}}
for i in range(4):
    m = seen & (count >= edges[i]) & (count < edges[i + 1])
    summary["bins"][bin_names[i]] = {"aps": int(m.sum()), "kept_regression": int(reg[m].sum()), "kept_softmax": int(cls[m].sum())}
    for off, kept, color in ((-w / 2 - 0.01, reg, ORANGE), (w / 2 + 0.01, cls, BLUE)):
        share = kept[m].mean()
        ax.bar(i + off, share, w, color=color)
        ax.text(i + off, share + 0.02, f"{kept[m].sum()}/{m.sum()}", ha="center", fontsize=7.5, color=INK2)
handles = [Patch(color=ORANGE, label=f"Lasso regression (keeps {reg.sum()} APs)"),
           Patch(color=BLUE, label=f"L1 softmax (keeps {cls.sum()} APs)")]
ax.set_xticks(x, bin_names)
ax.set(xlabel="Training scans in which the access point is detected", ylabel="Share of access points kept",
       ylim=(0, 1.25), title="Access points kept by the L1 penalty (1-SE models)")
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.grid(axis="x", visible=False)
ax.legend(handles=handles, loc="upper left", ncols=2)
save(fig, "linear_ap_selection")
json.dump(summary, open("results/ap_selection.json", "w"), indent=1)
print(json.dumps(summary))
