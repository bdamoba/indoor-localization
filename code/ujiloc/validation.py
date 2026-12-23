"""
validation.py -- cross-validation splits and evaluation metrics (NumPy only).
"""
import numpy as np


# ----------------------------------------------------------------------------
# cross-validation splits
# ----------------------------------------------------------------------------
def kfold_indices(n, k, seed=0):
    """Plain k-fold: every sample is assigned to a fold at random.
    Returns an integer array fold[i] in {0..k-1}."""
    rng = np.random.default_rng(seed)
    fold = np.arange(n) % k
    rng.shuffle(fold)
    return fold


def group_kfold_indices(groups, k, seed=0):
    """Grouped k-fold: all samples with the same group id share a fold.

    In UJIIndoorLoc about 20 scans are recorded at every reference point.
    With plain k-fold, scans from the same point land in both the training
    and the held-out part, so the held-out error measures "recognise a place
    I have already seen" instead of "localise at a new place".  Here whole
    reference points are held out together.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    group_fold = np.arange(uniq.size) % k
    rng.shuffle(group_fold)
    lookup = dict(zip(uniq, group_fold))
    return np.array([lookup[g] for g in groups])


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def position_errors(P_true, P_pred):
    """Euclidean distance (metres) between true and predicted positions."""
    return np.sqrt(((P_true - P_pred) ** 2).sum(axis=1))


def error_summary(err):
    return {"mean": float(err.mean()), "median": float(np.median(err)),
            "p75": float(np.percentile(err, 75)), "p90": float(np.percentile(err, 90)),
            "rmse": float(np.sqrt((err ** 2).mean()))}


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true, y_pred, K):
    """C[i, j] = number of samples of true class i predicted as class j."""
    C = np.zeros((K, K), dtype=int)
    np.add.at(C, (y_true, y_pred), 1)
    return C
