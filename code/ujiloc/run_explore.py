"""
run_explore.py -- data description: prints the numbers quoted in the report
and writes the exploratory figures.

Run:  python run_explore.py
"""
import json
import numpy as np
import matplotlib.pyplot as plt

from data import load_datasets, LabelMap
from plotstyle import BLUE, ORANGE, BUILDING_COLORS, INK2, save

print("cleaning log")
train, test = load_datasets()
labels = LabelMap(train.building, train.floor)
stats = {}

for d in (train, test):
    det = d.S > 0
    per_scan = det.sum(1)
    stats[d.name] = {
        "n": d.n,
        "aps_detected_at_least_once": int(det.any(0).sum()),
        "fraction_of_entries_detected": float(det.mean()),
        "aps_per_scan_mean": float(per_scan.mean()), "aps_per_scan_median": float(np.median(per_scan)),
        "aps_per_scan_min": int(per_scan.min()), "aps_per_scan_max": int(per_scan.max()),
        "rssi_min_dbm": float(d.S[det].min() - 105), "rssi_max_dbm": float(d.S[det].max() - 105),
        "rssi_mean_dbm": float(d.S[det].mean() - 105),
        "n_users": int(np.unique(d.user).size), "n_phones": int(np.unique(d.phone).size),
        "per_building": np.bincount(d.building, minlength=3).tolist(),
        "per_floor": np.bincount(d.floor, minlength=5).tolist(),
    }
tr_det, te_det = (train.S > 0), (test.S > 0)
seen_tr, seen_te = tr_det.any(0), te_det.any(0)
stats["aps"] = {
    "in_train_only": int((seen_tr & ~seen_te).sum()), "in_test_only": int((~seen_tr & seen_te).sum()),
    "in_both": int((seen_tr & seen_te).sum()),
    "share_of_test_detections_on_aps_unseen_in_training": float(te_det[:, ~seen_tr].sum() / te_det.sum()),
    "aps_detected_in_fewer_than_20_training_scans": int((tr_det.sum(0)[seen_tr] < 20).sum()),
}
stats["reference_points_train"] = int(train.place_id().max() + 1)
stats["scans_per_reference_point_mean"] = train.n / stats["reference_points_train"]
stats["test_phones_not_in_training"] = [int(p) for p in np.setdiff1d(test.phone, train.phone)]
strong = (train.S > 75)                                   # stronger than -30 dBm: physically implausible
stats["train_readings_stronger_than_-30dBm"] = {
    "readings": int(strong.sum()), "scans": int(strong.any(1).sum()),
    "scans_from_user_6": int((strong.any(1) & (train.user == 6)).sum())}
print(json.dumps(stats, indent=1))
with open("results/data_stats.json", "w") as fh:
    json.dump(stats, fh, indent=1)

# ---------------------------------------------------------------- figure 1: campus map
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharex=True, sharey=True)
for ax, d, title in ((axes[0], train, f"Training file: {train.n:,} scans at {stats['reference_points_train']} reference points"),
                     (axes[1], test, f"Test file: {test.n:,} scans, new user and phones")):
    for b in range(3):
        m = d.building == b
        ax.scatter(d.lon[m], d.lat[m], s=5, color=BUILDING_COLORS[b], linewidths=0, label=f"Building {b} ({m.sum():,})")
    ax.set_title(title)
    ax.set_xlabel("Longitude (m)")
    ax.set_aspect("equal")
    ax.legend(loc="lower left", markerscale=2.5, handletextpad=0.2)
axes[0].set_ylabel("Latitude (m)")
axes[0].ticklabel_format(style="plain", useOffset=False)
save(fig, "eda_campus_map")

# ---------------------------------------------------------------- figure 2: sparsity and signal strength
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
bins = np.arange(0, 53) - 0.5
for d, c in ((train, BLUE), (test, ORANGE)):
    axes[0].hist((d.S > 0).sum(1), bins=bins, density=True, histtype="step", color=c, lw=1.6, label=d.name.capitalize())
    axes[1].hist(d.S[d.S > 0] - 105, bins=np.arange(-105, 2, 3), density=True, histtype="step", color=c, lw=1.6,
                 label=d.name.capitalize())
axes[0].set(title="Access points detected per scan", xlabel="Number of detected APs (out of 520)", ylabel="Share of scans")
axes[1].set(title="Signal strength when detected", xlabel="RSSI (dBm)", ylabel="Density")
axes[0].legend()
axes[1].legend()
count = np.sort(tr_det.sum(0)[seen_tr])[::-1]
axes[2].plot(np.arange(1, count.size + 1), count, color=BLUE)
axes[2].set(title="How often each AP is seen (training)", xlabel="Access points, most to least frequent",
            ylabel="Scans in which the AP is detected", yscale="log")
fig.tight_layout()
save(fig, "eda_sparsity")

# ---------------------------------------------------------------- figure 3: class balance
fig, ax = plt.subplots(figsize=(7.5, 2.8))
ytr, yte = labels.encode(train.building, train.floor), labels.encode(test.building, test.floor)
x, w = np.arange(labels.K), 0.38
ax.bar(x - w / 2 - 0.01, np.bincount(ytr, minlength=labels.K) / train.n, w, color=BLUE, label="Training")
ax.bar(x + w / 2 + 0.01, np.bincount(yte, minlength=labels.K) / test.n, w, color=ORANGE, label="Test")
ax.set_xticks(x, labels.names)
ax.set(title="Share of scans in each building-floor class", ylabel="Share of scans")
ax.grid(axis="x", visible=False)
ax.legend()
save(fig, "eda_class_balance")
