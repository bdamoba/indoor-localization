"""
nn_pipeline.py -- shared steps of the Method 3 experiments (used by tune_nn.py and run_nn.py).

Inputs  : the same 19,227 training / 1,111 test scans and the same 465 access
          points as Methods 1 and 2 (data.py is the same file).
Scaling : fitted on the training part only, like Method 1:
            "global": x_j = (S_j - mean_j) / 105   (every AP on the same scale, values in about [-1, 1])
            "zscore": x_j = (S_j - mean_j) / std_j (per-AP standardisation, as in Method 1)
Targets : building-floor class (13 classes, as before) and position.  Both
          coordinates are centred and divided by ONE common scale, so the
          squared error of the network is proportional to squared metres.
Early stopping: every training set is split once more by reference point;
          15% of its points form an early-stopping set, never the data the
          model is evaluated on.
"""
import os
import numpy as np

from data import load_datasets, LabelMap, Scaler
from neural_net import MultiTaskNet, Autoencoder, pretrain_autoencoder, train_multitask

ES_FRACTION = 0.15            # share of reference points used for early stopping

# Chosen with tune_nn.py on a grouped validation split of the training file (see README):
# dropout hurts the position badly, so the network is regularised by weight decay,
# early stopping and input masking instead.
DEFAULTS = dict(scaling="global", dropout=0.0, lam=1e-4, w_reg=10.0, mask_rate=0.1, pretrain=True,
                lr=1e-3, batch=256, epochs=150, patience=15, lr_patience=5, head_hidden=64,
                ae_mask_rate=0.2, ae_lam=1e-5, ae_epochs=60, ae_patience=10)


def find_data_dir():
    for d in ("data", os.path.join("..", "ujiloc", "data")):
        if os.path.exists(os.path.join(d, "trainingData.csv")) and os.path.exists(os.path.join(d, "validationData.csv")):
            return d
    raise FileNotFoundError("put trainingData.csv and validationData.csv in ./data "
                            "(or keep this folder next to Method 1's 'ujiloc' folder)")


class Prepared:
    """Raw (recoded) inputs, detection masks and labels of both files."""

    def __init__(self, verbose=False):
        train, test = load_datasets(find_data_dir(), verbose=verbose)
        keep = (train.S > 0).any(axis=0)                     # the same 465 APs as Methods 1 and 2
        self.S, self.S_te = train.S[:, keep], test.S[:, keep]
        self.D, self.D_te = self.S > 0, self.S_te > 0
        self.labels = LabelMap(train.building, train.floor)
        self.y = self.labels.encode(train.building, train.floor)
        self.y_te = self.labels.encode(test.building, test.floor)
        self.P, self.P_te = train.coords, test.coords
        self.place = train.place_id()
        self.building_te, self.floor_te = test.building, test.floor
        self.train, self.test, self.keep = train, test, keep
        self.K, self.p = self.labels.K, int(keep.sum())


class Inputs:
    """Scaling and coordinate standardisation fitted on the rows `fit_idx`."""

    def __init__(self, prep, fit_idx, scaling):
        self.scaler = Scaler(scaling).fit(prep.S[fit_idx])
        self.cols = self.scaler.keep                         # APs never seen in fit_idx are dropped
        self.z0 = self.scaler.transform(np.zeros((1, prep.S.shape[1])))[0].astype(np.float32)
        self.p_mean = prep.P[fit_idx].mean(axis=0)
        self.p_scale = float(np.sqrt(prep.P[fit_idx].var(axis=0).mean()))

    def x(self, S):
        return self.scaler.transform(S).astype(np.float32)

    def d(self, D):
        return D[:, self.cols]

    def t(self, P):
        return ((P - self.p_mean) / self.p_scale).astype(np.float32)

    def positions(self, T):
        return T * self.p_scale + self.p_mean


def group_holdout(groups, frac, seed):
    """Boolean mask selecting about `frac` of the groups (reference points) at random."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    chosen = rng.choice(uniq, size=int(round(frac * uniq.size)), replace=False)
    return np.isin(groups, chosen)


def fit_network(prep, train_idx, cfg, seed, ae_cache=None, verbose=False):
    """Train one network on the rows train_idx (early stopping on 15% of their reference
    points).  Returns (net, inputs, history, ae_history).  If cfg['pretrain'], a denoising
    autoencoder is first trained on the same rows (cached in ae_cache if given)."""
    cfg = {**DEFAULTS, **cfg}
    es = group_holdout(prep.place[train_idx], ES_FRACTION, seed=1000 + seed)
    fit_rows, es_rows = train_idx[~es], train_idx[es]
    inp = Inputs(prep, fit_rows, cfg["scaling"])
    X, D = inp.x(prep.S[fit_rows]), inp.d(prep.D[fit_rows])
    Xv = inp.x(prep.S[es_rows])
    ae, ae_hist = None, None
    if cfg["pretrain"]:
        key = (cfg["scaling"], len(train_idx), int(train_idx[:50].sum()), seed)
        if ae_cache is not None and key in ae_cache:
            ae, ae_hist = ae_cache[key]
        else:
            ae = Autoencoder(X.shape[1], seed=seed)
            ae_hist = pretrain_autoencoder(ae, X, D, Xv, inp.z0, epochs=cfg["ae_epochs"], batch=cfg["batch"],
                                           lr=cfg["lr"], lam=cfg["ae_lam"], mask_rate=cfg["ae_mask_rate"],
                                           patience=cfg["ae_patience"], seed=seed, verbose=verbose)
            if ae_cache is not None:
                ae_cache[key] = (ae, ae_hist)
    net = MultiTaskNet(X.shape[1], prep.K, head_hidden=cfg["head_hidden"], dropout=cfg["dropout"], seed=seed)
    if ae is not None:
        net.load_encoder(ae)
    hist = train_multitask(net, X, prep.y[fit_rows], inp.t(prep.P[fit_rows]), D,
                           Xv, prep.y[es_rows], inp.t(prep.P[es_rows]), inp.z0, inp.p_scale,
                           epochs=cfg["epochs"], batch=cfg["batch"], lr=cfg["lr"], lam=cfg["lam"],
                           w_reg=cfg["w_reg"], mask_rate=cfg["mask_rate"], patience=cfg["patience"],
                           lr_patience=cfg["lr_patience"], seed=seed, verbose=verbose)
    return net, inp, hist, ae, ae_hist


def predict(net, inp, S):
    """Class probabilities and positions (metres) for raw inputs S."""
    P, T = net.predict(inp.x(S))
    return P, inp.positions(T)


def scores(prep, P, pos, y, coords):
    """Joint class error, building error, floor error and position errors."""
    k = P.argmax(axis=1)
    b_hat, f_hat = prep.labels.decode(k)
    b, f = prep.labels.decode(y)
    e = np.sqrt(((pos - coords) ** 2).sum(axis=1))
    return {"class_err": float((k != y).mean()), "building_err": float((b_hat != b).mean()),
            "floor_err": float((f_hat != f).mean()), "dist_mean": float(e.mean()),
            "dist_median": float(np.median(e)), "dist_p90": float(np.percentile(e, 90))}
