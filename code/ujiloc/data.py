"""
data.py -- loading and the shared preprocessing pipeline for UJIIndoorLoc.

Only NumPy is used. Every method in the project (linear models, random
forest, neural network) starts from the objects built here, so that all of
them see exactly the same cleaned data.

Pipeline (in order)
-------------------
1. Load the CSV (520 RSSI columns + 9 label / metadata columns).
2. Remove exact duplicate records (training file only).
3. Remove scans in which no access point (AP) was detected (training only).
4. Recode the RSSI values:
       not detected (+100)  ->  0
       detected r dBm       ->  r + 105      (so -104 dBm -> 1, 0 dBm -> 105)
   This is the "+100 is replaced by a value below the detection limit"
   step of the proposal: +100 becomes -105 dBm, and the whole axis is then
   shifted by +105 so that "not detected" is exactly zero and a larger
   number always means a stronger signal.
5. Feature scaling (class Scaler) -- fitted on training data only:
       "zscore": per-AP standardisation  (x - mean_j) / std_j
       "global": divide everything by 105 (range [0, 1]) and centre per AP
   APs that are never detected in the data the scaler is fitted on have
   zero variance and are dropped.
"""
import os
import numpy as np

NOT_DETECTED = 100       # code used in the raw files
RSSI_FLOOR = -105        # value that replaces the code (1 dB below the minimum, -104)
N_WAPS = 520

# column positions of the non-RSSI fields in the raw CSV
COL = {"lon": 520, "lat": 521, "floor": 522, "building": 523, "space": 524,
       "relpos": 525, "user": 526, "phone": 527, "time": 528}


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def load_csv(path, cache=True):
    """Read a UJIIndoorLoc CSV file into a float64 array (n, 529)."""
    npy = os.path.splitext(path)[0] + ".npy"
    if cache and os.path.exists(npy):
        return np.load(npy)
    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    assert raw.shape[1] == N_WAPS + 9, "unexpected number of columns"
    if cache:
        np.save(npy, raw)
    return raw


def recode_rssi(rssi):
    """+100 -> 0 ; r dBm -> r - RSSI_FLOOR  (1 ... 105)."""
    s = rssi - RSSI_FLOOR
    s[rssi == NOT_DETECTED] = 0.0
    return s


class Dataset:
    """Container holding one cleaned split (training or test)."""

    def __init__(self, raw, name):
        self.name = name
        self.S = recode_rssi(raw[:, :N_WAPS].copy())       # (n, 520) signal strength, 0 = not detected
        self.lon = raw[:, COL["lon"]]
        self.lat = raw[:, COL["lat"]]
        self.floor = raw[:, COL["floor"]].astype(int)
        self.building = raw[:, COL["building"]].astype(int)
        self.user = raw[:, COL["user"]].astype(int)
        self.phone = raw[:, COL["phone"]].astype(int)
        self.time = raw[:, COL["time"]].astype(np.int64)

    @property
    def n(self):
        return self.S.shape[0]

    @property
    def coords(self):
        """(n, 2) array [longitude, latitude] in metres."""
        return np.column_stack([self.lon, self.lat])

    def place_id(self):
        """Integer id of the reference point (same lon, lat, floor, building).

        Several scans are taken at every reference point, so scans sharing a
        place_id are near-copies of each other.  Used for grouped CV."""
        key = np.column_stack([self.lon, self.lat, self.floor, self.building])
        _, inv = np.unique(key, axis=0, return_inverse=True)
        return inv.ravel()


def load_datasets(data_dir="data", verbose=True):
    """Return (train, test) Dataset objects after cleaning steps 1-4."""
    raw_tr = load_csv(os.path.join(data_dir, "trainingData.csv"))
    raw_te = load_csv(os.path.join(data_dir, "validationData.csv"))
    log = {"train_raw": raw_tr.shape[0], "test_raw": raw_te.shape[0]}

    # step 2: exact duplicate rows (all 529 fields identical) -> keep one copy
    _, first = np.unique(raw_tr, axis=0, return_index=True)
    raw_tr = raw_tr[np.sort(first)]
    log["train_duplicates_removed"] = log["train_raw"] - raw_tr.shape[0]

    # step 3: scans without a single detected AP carry no information
    empty = (raw_tr[:, :N_WAPS] == NOT_DETECTED).all(axis=1)
    raw_tr = raw_tr[~empty]
    log["train_empty_removed"] = int(empty.sum())
    log["test_empty"] = int((raw_te[:, :N_WAPS] == NOT_DETECTED).all(axis=1).sum())

    train, test = Dataset(raw_tr, "train"), Dataset(raw_te, "test")
    log["train_final"], log["test_final"] = train.n, test.n
    if verbose:
        for k, v in log.items():
            print(f"  {k:28s} {v}")
    return train, test


# ----------------------------------------------------------------------------
# class labels: one joint label per (building, floor) pair
# ----------------------------------------------------------------------------
class LabelMap:
    """Maps (building, floor) pairs to class indices 0..K-1 and back.

    The campus has 13 valid pairs (buildings 0 and 1 have floors 0-3,
    building 2 has floors 0-4).  A single softmax over these 13 classes can
    never output an impossible pair such as (building 0, floor 4)."""

    def __init__(self, building, floor):
        pairs = np.unique(np.column_stack([building, floor]), axis=0)
        self.pairs = pairs                               # (K, 2)
        self.K = pairs.shape[0]
        self._lookup = {(b, f): k for k, (b, f) in enumerate(pairs)}
        self.names = [f"B{b}F{f}" for b, f in pairs]

    def encode(self, building, floor):
        return np.array([self._lookup[(b, f)] for b, f in zip(building, floor)])

    def decode(self, k):
        return self.pairs[k, 0], self.pairs[k, 1]        # building, floor


def one_hot(y, K):
    Y = np.zeros((y.shape[0], K))
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y


# ----------------------------------------------------------------------------
# input representations
# ----------------------------------------------------------------------------
def features(S, kind="rssi"):
    """Build the input matrix from the recoded signal strengths S.

    "rssi"   : signal strength only (0 = not detected)            -> p columns
    "binary" : detected / not detected indicator only             -> p columns
    "both"   : signal strength and the detection indicator        -> 2p columns
               (lets a linear model give "not detected" its own weight
               instead of treating it as "1 dB weaker than the weakest")
    The indicator is multiplied by 105 so both blocks share the same range.
    """
    if kind == "rssi":
        return S
    D = -RSSI_FLOOR * (S > 0)
    if kind == "binary":
        return D.astype(float)
    if kind == "both":
        return np.hstack([S, D])
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# feature scaling
# ----------------------------------------------------------------------------
class Scaler:
    """Feature scaling fitted on training data only.

    mode = "zscore": x_j <- (x_j - mean_j) / std_j          (per access point)
    mode = "global": x_j <- (x_j - mean_j) / 105            (same scale for all APs)

    Columns with zero variance in the fitting data (APs never detected
    there) are removed, which implements "access points never detected in
    training are removed".  Inside cross-validation the scaler is refitted
    on the training part of every fold, so the held-out fold never
    influences the means, the standard deviations or the kept columns.
    """

    def __init__(self, mode="zscore"):
        assert mode in ("zscore", "global")
        self.mode = mode

    def fit(self, S):
        self.keep = S.std(axis=0) > 0
        self.mean = S[:, self.keep].mean(axis=0)
        if self.mode == "zscore":
            self.scale = S[:, self.keep].std(axis=0)
        else:
            self.scale = np.full(self.keep.sum(), float(-RSSI_FLOOR))
        return self

    def transform(self, S):
        return (S[:, self.keep] - self.mean) / self.scale

    def fit_transform(self, S):
        return self.fit(S).transform(S)
