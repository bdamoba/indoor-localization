"""
random_forest.py -- decision trees and random forests written from scratch in NumPy.

    DecisionTree   one CART tree (classification: Gini, regression: squared error)
    RandomForest   bootstrap aggregation of trees with a random feature subset
                   at every split, out-of-bag (OOB) error and feature importance

Inputs must be small non-negative integers (0 ... N_VALUES-1).  The recoded
RSSI of this project fits: 0 = not detected, 1 ... 105 = -104 ... 0 dBm.
This lets every split search use a histogram instead of sorting, and the
result is still the EXACT best split (no binning approximation), because
every threshold between two integer values is tried.

------------------------------------------------------------------------------
Split search at one node, for one candidate feature j
------------------------------------------------------------------------------
Every threshold t sends a sample left if x_j <= t and right otherwise.

Classification (Gini).  With class counts L_k (left), R_k (right),
n_L = sum_k L_k, n_R = sum_k R_k, the weighted Gini impurity of the children is

    n_L G_L + n_R G_R = n_L - sum_k L_k^2 / n_L  +  n_R - sum_k R_k^2 / n_R ,

so the best split MAXIMISES   S = sum_k L_k^2 / n_L + sum_k R_k^2 / n_R .

Regression (squared error, both outputs together).  With targets centred at
the node mean and SL_d, SR_d the sums of output d on each side, the children's
total squared error is  const - S  with

    S = sum_d SL_d^2 / n_L + sum_d SR_d^2 / n_R ,

so again the best split maximises S.  Using the sum over longitude AND latitude
means the tree directly reduces the squared Euclidean position error.

For all thresholds at once: build the histogram of (value, class) or
(value, target sum) for the feature, take cumulative sums over the values
-> left statistics for every threshold, right = total - left.

The decrease in impurity of the chosen split, S_best - S_parent, is added to
the importance of the feature (mean decrease in impurity, "MDI").

------------------------------------------------------------------------------
Random feature subsets (the "random" in random forest)
------------------------------------------------------------------------------
At every node, max_features features are drawn at random (without
replacement) from those not already known to be constant in the node.
Features found constant in the node are excluded for all of its descendants
(a constant feature stays constant in every subset).  If all drawn features
are constant, more are drawn until one varies or none are left.  This
follows the usual CART / scikit-learn convention.

------------------------------------------------------------------------------
Bootstrap and out-of-bag error
------------------------------------------------------------------------------
bootstrap="sample": every tree is trained on n scans drawn with replacement.
bootstrap="group" : every tree is trained on the reference points drawn with
                    replacement (all scans of a drawn point are included, as
                    many times as the point was drawn).
A scan is "out of bag" (OOB) for a tree if it was not used to train it.
Averaging only the trees for which a scan is OOB gives a held-out prediction
for every scan without a separate validation set.  With the group bootstrap,
the OOB scans of a tree come from reference points the tree has never seen,
so the OOB error plays the same role as the grouped cross-validation of
Method 1.
"""
import os
import numpy as np

N_VALUES = 106                      # feature values must lie in 0 ... 105


# ============================================================================
# One tree
# ============================================================================
class DecisionTree:
    """A fitted CART tree stored as flat arrays.

    node i is a leaf if feature[i] == -1; otherwise samples with
    x[feature[i]] <= threshold[i] go to left[i], the others to right[i].
    value[i] is the class-probability vector (classification) or the mean
    target vector (regression) of the training samples in node i.
    """

    def __init__(self, feature, threshold, left, right, value, n_node, importance):
        self.feature, self.threshold = feature, threshold
        self.left, self.right = left, right
        self.value, self.n_node = value, n_node
        self.importance = importance              # MDI per feature, not normalised

    @property
    def n_nodes(self):
        return self.feature.size

    @property
    def n_leaves(self):
        return int((self.feature < 0).sum())

    def depth(self):
        d = np.zeros(self.n_nodes, dtype=int)
        for i in range(self.n_nodes):            # children always have larger ids
            if self.feature[i] >= 0:
                d[self.left[i]] = d[self.right[i]] = d[i] + 1
        return int(d.max())

    def apply(self, X):
        """Index of the leaf reached by every row of X (vectorised over rows)."""
        node = np.zeros(X.shape[0], dtype=np.int64)
        rows = np.arange(X.shape[0])
        while rows.size:
            nd = node[rows]
            f = self.feature[nd]
            inner = f >= 0
            rows, nd, f = rows[inner], nd[inner], f[inner]
            if rows.size == 0:
                break
            go_left = X[rows, f] <= self.threshold[nd]
            node[rows] = np.where(go_left, self.left[nd], self.right[nd])
        return node

    def predict_value(self, X):
        return self.value[self.apply(X)]


def _search(X, ids, feats, y_node, task, K, min_leaf):
    """Best split of the samples `ids` over the candidate features `feats`.

    Returns (score, feature, threshold, nonconstant_mask).  score is -inf
    when no split leaves at least min_leaf samples on both sides."""
    n, m, V = ids.size, feats.size, N_VALUES
    xs = X[np.ix_(ids, feats)].astype(np.int64)                 # (n, m)
    codes = xs + (np.arange(m) * V)[None, :]                    # (feature, value) -> one integer

    if task == "classification":
        cnt = np.bincount((codes * K + y_node[:, None]).ravel(), minlength=m * V * K).reshape(m, V, K)
        hist = cnt.sum(axis=2)                                  # (m, V) samples per value
        left = np.cumsum(cnt, axis=1)                           # class counts with x <= t
        total = left[0, -1]                                     # (K,) node class counts
        right = total - left
        sq_l, sq_r = (left ** 2).sum(axis=2), (right ** 2).sum(axis=2)
    else:
        flat = codes.ravel()
        hist = np.bincount(flat, minlength=m * V).reshape(m, V)
        sq_l = np.zeros((m, V))
        sq_r = np.zeros((m, V))
        for d in range(y_node.shape[1]):                        # y_node is centred
            s = np.bincount(flat, weights=np.repeat(y_node[:, d], m), minlength=m * V).reshape(m, V)
            sl = np.cumsum(s, axis=1)
            sr = sl[:, -1:] - sl
            sq_l += sl ** 2
            sq_r += sr ** 2

    n_l = np.cumsum(hist, axis=1)
    n_r = n - n_l
    nonconstant = (hist > 0).sum(axis=1) > 1
    valid = (n_l >= min_leaf) & (n_r >= min_leaf)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(valid, sq_l / n_l + sq_r / n_r, -np.inf)
    best = int(np.argmax(score))
    j, v = divmod(best, V)
    if not np.isfinite(score[j, v]):
        return -np.inf, -1, 0.0, nonconstant
    # threshold halfway between the largest value sent left and the smallest sent right
    u = v + 1 + int(np.flatnonzero(hist[j, v + 1:])[0])
    return float(score[j, v]), int(feats[j]), 0.5 * (v + u), nonconstant


def build_tree(X, y, ids, task, n_out, max_features, min_leaf, max_depth, rng):
    """Grow one tree on the rows `ids` of X (repeated rows = bootstrap copies).

    X: (N, p) uint8;  y: (N,) int classes or (N, d) float targets;
    n_out: number of classes K (classification) or d (regression)."""
    p = X.shape[1]
    feature, threshold, left, right, value, n_node = [], [], [], [], [], []
    importance = np.zeros(p)

    def new_node():
        for lst, v in ((feature, -1), (threshold, 0.0), (left, -1), (right, -1), (value, None), (n_node, 0)):
            lst.append(v)
        return len(feature) - 1

    stack = [(new_node(), ids, np.arange(p), 0)]
    while stack:
        nid, ids, active, depth = stack.pop()
        n = ids.size
        n_node[nid] = n
        y_node = y[ids]
        if task == "classification":
            counts = np.bincount(y_node, minlength=n_out)
            value[nid] = counts / n
            pure = np.count_nonzero(counts) == 1
            parent = float((counts.astype(float) ** 2).sum() / n)
        else:
            mean = y_node.mean(axis=0)
            value[nid] = mean
            y_node = y_node - mean                              # centre: S_parent = 0
            pure = not np.any(y_node)
            parent = 0.0
        if pure or n < 2 * min_leaf or (max_depth is not None and depth >= max_depth) or active.size == 0:
            continue

        order = rng.permutation(active)
        known_constant = []
        best = (-np.inf, -1, 0.0)
        for start in range(0, order.size, max_features):
            feats = order[start:start + max_features]
            score, f, thr, nonconstant = _search(X, ids, feats, y_node, task, n_out, min_leaf)
            known_constant.extend(feats[~nonconstant].tolist())
            if score > best[0]:
                best = (score, f, thr)
            if nonconstant.any():                               # at least one usable feature drawn
                break
        score, f, thr = best
        if f < 0:
            continue

        go_left = X[ids, f] <= thr
        importance[f] += score - parent
        feature[nid], threshold[nid] = f, thr
        child_active = np.setdiff1d(active, known_constant, assume_unique=True) if known_constant else active
        left[nid], right[nid] = new_node(), new_node()
        stack.append((right[nid], ids[~go_left], child_active, depth + 1))
        stack.append((left[nid], ids[go_left], child_active, depth + 1))

    return DecisionTree(np.array(feature, dtype=np.int64), np.array(threshold),
                        np.array(left, dtype=np.int64), np.array(right, dtype=np.int64),
                        np.vstack(value), np.array(n_node), importance)


# ============================================================================
# Forest
# ============================================================================
_W = {}                                                         # per-process data for parallel fitting


def _init_worker(X, y, groups, cfg):
    _W.update(X=X, y=y, groups=groups, cfg=cfg)


def _fit_one(seed_seq):
    """Draw a bootstrap sample, grow one tree, predict its out-of-bag rows."""
    X, y, groups, c = _W["X"], _W["y"], _W["groups"], _W["cfg"]
    rng = np.random.default_rng(seed_seq)
    n = X.shape[0]
    if c["bootstrap"] == "group":
        n_groups = int(groups.max()) + 1
        times = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[groups]
    elif c["bootstrap"] == "sample":
        times = np.bincount(rng.integers(0, n, n), minlength=n)
    else:                                                       # no bootstrap: every row once
        times = np.ones(n, dtype=np.int64)
    ids = np.repeat(np.arange(n), times)
    tree = build_tree(X, y, ids, c["task"], c["n_out"], c["max_features"], c["min_leaf"],
                      c["max_depth"], rng)
    oob = np.flatnonzero(times == 0)
    return tree, oob, tree.predict_value(X[oob])


class RandomForest:
    """Random forest for classification or (multi-output) regression.

    task             "classification" or "regression"
    n_trees          number of trees
    max_features     features tried per split: int, float fraction of p,
                     "sqrt" (sqrt p) or "third" (p / 3)
    min_samples_leaf minimum number of training samples in a leaf
    max_depth        None = grow until leaves are pure or too small
    bootstrap        "group" (reference points), "sample" (scans) or None
    seed             master seed; tree t always gets the same random stream,
                     so results do not depend on n_jobs
    n_jobs           parallel worker processes (1 = serial, -1 = all cores)
    """

    def __init__(self, task, n_trees=100, max_features="sqrt", min_samples_leaf=1, max_depth=None,
                 bootstrap="group", seed=0, n_jobs=1):
        assert task in ("classification", "regression")
        self.task, self.n_trees, self.max_features = task, n_trees, max_features
        self.min_samples_leaf, self.max_depth = min_samples_leaf, max_depth
        self.bootstrap, self.seed, self.n_jobs = bootstrap, seed, n_jobs

    def _resolve_m(self, p):
        m = self.max_features
        if m == "sqrt":
            m = np.sqrt(p)
        elif m == "third":
            m = p / 3
        elif isinstance(m, float):
            m = m * p
        return int(min(p, max(1, round(m))))

    def fit(self, X, y, groups=None, n_classes=None):
        X = check_features(X)
        if self.task == "classification":
            y = np.asarray(y, dtype=np.int64)
            n_out = int(y.max()) + 1 if n_classes is None else n_classes
        else:
            y = np.asarray(y, dtype=float).reshape(X.shape[0], -1)
            n_out = y.shape[1]
        if self.bootstrap == "group":
            assert groups is not None, "bootstrap='group' needs group ids"
            _, groups = np.unique(groups, return_inverse=True)
            groups = groups.ravel()
        self.n_features, self.n_out = X.shape[1], n_out
        self.m = self._resolve_m(X.shape[1])
        cfg = dict(task=self.task, n_out=n_out, max_features=self.m, min_leaf=self.min_samples_leaf,
                   max_depth=self.max_depth, bootstrap=self.bootstrap)
        seeds = np.random.SeedSequence(self.seed).spawn(self.n_trees)

        n_jobs = os.cpu_count() if self.n_jobs == -1 else self.n_jobs
        if n_jobs is None or n_jobs <= 1:
            _init_worker(X, y, groups, cfg)
            results = map(_fit_one, seeds)
            self._consume(results, X.shape[0], y)
        else:
            # "spawn" is the default on macOS and Windows; using it everywhere
            # makes the behaviour identical on every machine.  Scripts that
            # use n_jobs > 1 must therefore run their code under
            #     if __name__ == "__main__":
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_worker, initargs=(X, y, groups, cfg),
                                     mp_context=multiprocessing.get_context("spawn")) as ex:
                self._consume(ex.map(_fit_one, seeds, chunksize=1), X.shape[0], y)
        _W.clear()
        return self

    def _consume(self, results, n, y):
        """Collect trees in order and accumulate the out-of-bag predictions.
        oob_curve[t] = OOB error using the first t+1 trees (on the scans that
        have been out of bag at least once by then)."""
        self.trees = []
        oob_sum = np.zeros((n, self.n_out))
        oob_cnt = np.zeros(n, dtype=np.int64)
        curve = []
        for tree, oob, pred in results:
            self.trees.append(tree)
            oob_sum[oob] += pred
            oob_cnt[oob] += 1
            seen = oob_cnt > 0
            curve.append(self._error(oob_sum[seen] / oob_cnt[seen, None], y[seen]))
        self.oob_count = oob_cnt
        seen = oob_cnt > 0
        self.oob_value = np.full((n, self.n_out), np.nan)
        self.oob_value[seen] = oob_sum[seen] / oob_cnt[seen, None]
        self.oob_curve = np.array(curve)
        self.oob_error = curve[-1] if curve else np.nan

    def _error(self, value, y):
        """Misclassification rate, or mean Euclidean distance (regression)."""
        if self.task == "classification":
            return float((np.argmax(value, axis=1) != y).mean())
        return float(np.sqrt(((value - y) ** 2).sum(axis=1)).mean())

    def oob_prediction(self):
        """Out-of-bag class (classification) or position (regression); scans
        that were never out of bag get -1 / NaN."""
        if self.task == "classification":
            out = np.full(self.oob_value.shape[0], -1)
            seen = self.oob_count > 0
            out[seen] = np.argmax(self.oob_value[seen], axis=1)
            return out
        return self.oob_value

    # ---- prediction ----------------------------------------------------------
    def predict_value(self, X):
        X = check_features(X)
        return np.mean([t.predict_value(X) for t in self.trees], axis=0)

    def predict_proba(self, X):
        return self.predict_value(X)

    def predict(self, X):
        v = self.predict_value(X)
        return np.argmax(v, axis=1) if self.task == "classification" else v

    # ---- importance ----------------------------------------------------------
    @property
    def feature_importances(self):
        """Mean decrease in impurity, normalised to sum to 1 in every tree,
        then averaged over trees."""
        imp = np.array([t.importance / t.importance.sum() if t.importance.sum() > 0 else t.importance
                        for t in self.trees])
        return imp.mean(axis=0)

    def summary(self):
        return {"trees": len(self.trees), "max_features": self.m,
                "mean_leaves": float(np.mean([t.n_leaves for t in self.trees])),
                "mean_depth": float(np.mean([t.depth() for t in self.trees]))}


def check_features(X):
    """Inputs must be integers 0 ... N_VALUES-1; stored as uint8."""
    X = np.asarray(X)
    if X.dtype != np.uint8:
        if X.min() < 0 or X.max() >= N_VALUES or not np.all(X == np.round(X)):
            raise ValueError(f"features must be integers in 0..{N_VALUES - 1}")
        X = X.astype(np.uint8)
    return np.ascontiguousarray(X)
