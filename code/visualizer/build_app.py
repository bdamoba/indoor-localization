"""
build_app.py -- collect the results of the three methods and build the 3D visualizer.

Reads   ../ujiloc/data/*.csv                     the test scans and the surveyed points
        ../ujiloc/results/linear_arrays.npz      Method 1 predictions
        ../ujiloc_rf/results/forest_arrays.npz   Method 2 predictions
        ../ujiloc_nn/results/nn_arrays.npz       Method 3 predictions
        ../ujiloc_nn/results/combined_arrays.npz forest + network
        weights/networks.npz, weights/check.json from train_final_networks.py
        campus.json                              building footprints (OpenStreetMap)
        template.html, lib/three.min.js          the app itself
Writes  Indoor_Localization_3D.html              one file, works offline in any browser

Run from this folder:  python3 build_app.py      (a few seconds; NumPy only)
"""
import base64
import datetime
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ujiloc_nn"))
from data import load_datasets  # noqa: E402

GAP = 20 * 60           # a pause longer than this (seconds) starts a new session


def res(*p):
    return np.load(os.path.join(ROOT, *p))


def madrid(t):
    try:
        from zoneinfo import ZoneInfo
        return datetime.datetime.fromtimestamp(int(t), ZoneInfo("Europe/Madrid"))
    except Exception:                                     # no time-zone database on this machine
        return datetime.datetime.fromtimestamp(int(t), datetime.timezone(datetime.timedelta(hours=2)))


def main():
    campus = json.load(open(os.path.join(HERE, "campus.json")))
    T = campus["transform"]

    def local(P):
        """Dataset coordinates (Web Mercator metres) -> plate coordinates (x right, z towards the viewer)."""
        x, y = (P[:, 0] - T["X0"]) / T["mpp"] - 0.5, (T["Y1"] - P[:, 1]) / T["mpp"] - 0.5
        u, v = T["cos"] * x + T["sin"] * y, -T["sin"] * x + T["cos"] * y
        return np.c_[(u - T["cu"]) * T["mpp"], (v - T["cv"]) * T["mpp"]]

    train, test = load_datasets(os.path.join(ROOT, "ujiloc", "data"), verbose=False)
    L, F = res("ujiloc", "results", "linear_arrays.npz"), res("ujiloc_rf", "results", "forest_arrays.npz")
    N, C = res("ujiloc_nn", "results", "nn_arrays.npz"), res("ujiloc_nn", "results", "combined_arrays.npz")
    W = res("visualizer", "weights", "networks.npz")
    check = json.load(open(os.path.join(HERE, "weights", "check.json")))
    y = N["y_te"]
    for A in (L, F):
        assert np.array_equal(A["y_te"], y) and np.array_equal(A["P_te"], N["P_te"]), "results do not match"
    assert np.array_equal(test.coords, N["P_te"]), "test file does not match the results"
    pairs, keep = W["class_pairs"], W["ap_keep"]
    r2 = lambda A: np.round(A, 2).tolist()

    # ---- predictions of every method
    methods = {
        "lin": (L["softmax_l2_min_pred"], L["bw_lasso_pred"], None),
        "rf": (F["cls_pred"], F["reg_pred"], F["cls_proba"].max(1)),
        "nn": (N["proba_pretrained"].argmax(1), N["pos_pretrained"], N["proba_pretrained"].max(1)),
        "mix": (C["proba"].argmax(1), C["pos"], C["proba"].max(1)),
    }
    pred, summary = {}, {}
    for k, (cls, pos, p) in methods.items():
        e = np.sqrt(((pos - N["P_te"]) ** 2).sum(1))
        pred[k] = {"cls": cls.tolist(), "xz": r2(local(pos)), "p": None if p is None else np.round(p, 3).tolist()}
        summary[k] = {"floor": float((pairs[cls, 1] == N["floor_te"]).mean()), "mean": float(e.mean()),
                      "median": float(np.median(e)), "p90": float(np.percentile(e, 90))}
        print(f"  {k:4s} floor {100 * summary[k]['floor']:.1f}%  mean {summary[k]['mean']:.2f} m  "
              f"median {summary[k]['median']:.2f} m")

    # ---- scans: detected access points that the models know (index into the 465 inputs, strength code 1..105)
    S = test.S[:, keep]
    ap = [np.flatnonzero(s).tolist() for s in S]
    st = [s[s > 0].astype(int).tolist() for s in S]
    unknown = (test.S > 0).sum(1) - (S > 0).sum(1)

    # ---- sessions: scans of one phone in time order, split at long pauses
    sessions = []
    for ph in np.unique(test.phone):
        i = np.flatnonzero(test.phone == ph)
        i = i[np.argsort(test.time[i], kind="stable")]
        for part in np.split(i, np.flatnonzero(np.diff(test.time[i]) > GAP) + 1):
            if len(part) >= 8:
                t = madrid(test.time[part[0]])
                sessions.append({"phone": int(ph), "when": f"{t.day} {t:%b %Y, %H:%M}", "t": int(test.time[part[0]]),
                                 "idx": part.tolist()})
    sessions.sort(key=lambda s: s["t"])

    # ---- where each access point probably is: middle of the places that hear it strongest
    Str, xz_tr, pos_ap = train.S[:, keep], local(train.coords), []
    for j in range(len(keep)):
        rows = np.flatnonzero(Str[:, j])
        top = rows[np.argsort(-Str[rows, j], kind="stable")[:max(5, len(rows) // 10)]]
        bf, n = np.unique(np.c_[train.building[top], train.floor[top]], axis=0, return_counts=True)
        b, f = bf[n.argmax()]
        m = top[(train.building[top] == b) & (train.floor[top] == f)]
        share = np.bincount(train.building[rows], minlength=3).max() / len(rows)
        if share < 0.8:                                   # heard all over the campus (moved, or a mobile hotspot)
            pos_ap.append([0, 0, -1, -1])
            continue
        pos_ap.append([*np.round(np.median(xz_tr[m], axis=0), 1).tolist(), int(b), int(f)])

    ref = np.unique(np.c_[np.round(xz_tr, 1), train.building, train.floor], axis=0)

    # ---- network weights as 16-bit floats, one after the other
    blob, nets = [], []
    for s in range(3):
        n = {"cols": W[f"s{s}_cols"].tolist(), "mean": np.round(W[f"s{s}_mean"], 5).tolist(),
             "pm": W[f"s{s}_p_mean"].tolist(), "ps": float(W[f"s{s}_p_scale"]), "layers": []}
        for name in ("trunk0", "trunk1", "trunk2", "cls0", "cls1", "reg0", "reg1"):
            w, b = W[f"s{s}_{name}_W"], W[f"s{s}_{name}_b"]
            n["layers"].append([name, *w.shape])
            blob += [w.astype("<f2").ravel(), b.astype("<f2").ravel()]
        nets.append(n)

    data = {
        "campus": campus, "pairs": pairs.tolist(), "ref": ref.tolist(), "apNum": (keep + 1).tolist(), "apPos": pos_ap,
        "scan": {"xz": r2(local(test.coords)), "cls": y.tolist(), "phone": test.phone.tolist(), "ap": ap, "st": st,
                 "unknown": unknown.tolist(), "when": [f"{madrid(t).day} {madrid(t):%b %Y, %H:%M}" for t in test.time]},
        "pred": pred, "summary": summary, "sessions": sessions, "check": check, "nets": nets,
        "weights": base64.b64encode(np.concatenate(blob).tobytes()).decode(),
    }
    js = json.dumps(data, separators=(",", ":"))
    page = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
    three = open(os.path.join(HERE, "lib", "three.min.js"), encoding="utf-8").read()
    assert "</script" not in three.lower() and "</script" not in js.lower()
    offline = page.replace("<!--DATA-->", f'<script id="data" type="application/json">{js}</script>') \
                  .replace("<!--THREE-->", f"<script>{three}</script>")
    out = os.path.join(HERE, "Indoor_Localization_3D.html")
    open(out, "w", encoding="utf-8").write(offline)
    print(f"  {len(sessions)} sessions, {sum(len(s['idx']) for s in sessions)} scans in sessions")
    print(f"wrote {os.path.basename(out)} ({os.path.getsize(out) / 1e6:.1f} MB)")
    if "--web" in sys.argv:                               # hosted copy: library from a CDN, data in its own file
        d = os.path.join(HERE, "web")
        os.makedirs(d, exist_ok=True)
        cdn = '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>'
        open(os.path.join(d, "index.html"), "w", encoding="utf-8").write(
            page.replace("<!--DATA-->", "").replace("<!--THREE-->", cdn))
        open(os.path.join(d, "data.json"), "w", encoding="utf-8").write(js)


if __name__ == "__main__":
    main()
