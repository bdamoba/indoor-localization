"""
check_forest.py -- correctness checks for random_forest.py (synthetic data, ~1 minute).

Run:  python check_forest.py

1. Split search: the histogram search finds the same best impurity as a
   brute-force search over every feature and every threshold, computed
   directly from the definitions of Gini impurity and squared error.
2. A single tree using all features and no bootstrap fits the training
   data perfectly (training error 0) when no two identical inputs have
   different targets.
3. Out-of-bag bookkeeping: with the group bootstrap, the OOB rows of every
   tree are exactly the rows of groups the tree never saw, and the stored OOB
   prediction equals the average over those trees, recomputed by hand.
4. Running trees in parallel gives exactly the same forest as running them
   one after another (results do not depend on the number of cores).
5. Feature importances are non-negative and sum to 1.
6. (Optional) The root split agrees with scikit-learn's DecisionTree.
   scikit-learn is used ONLY here as an independent reference.
"""
import numpy as np
from random_forest import RandomForest, build_tree, _search, _fit_one, _init_worker, N_VALUES

ok = True


def report(name, passed, detail=""):
    global ok
    ok &= bool(passed)
    print(f"  [{'PASS' if passed else 'FAIL'}] {name:62s} {detail}")


def make_data(n, p, K=3, seed=0):
    """Integer features 0..30 with some 'not detected' zeros; classes and
    2-D targets that depend on a few features."""
    r = np.random.default_rng(seed)
    X = r.integers(0, 31, size=(n, p))
    X[r.random((n, p)) < 0.5] = 0
    z = X[:, 0] - X[:, 1] + 0.5 * X[:, 2] + r.normal(0, 3, n)
    y_cls = np.digitize(z, np.quantile(z, np.linspace(0, 1, K + 1)[1:-1]))
    Y = np.column_stack([X[:, 0] * 2.0 + X[:, 3], -X[:, 1] + 0.3 * X[:, 4] ** 1.5]) + r.normal(0, 1, (n, 2))
    return X.astype(np.uint8), y_cls, Y


def brute_force(X, y, task, min_leaf):
    """Smallest weighted impurity over all features and thresholds."""
    best = np.inf
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        for a, b in zip(vals[:-1], vals[1:]):
            L = X[:, j] <= (a + b) / 2
            if L.sum() < min_leaf or (~L).sum() < min_leaf:
                continue
            if task == "classification":
                imp = sum(s.sum() * (1 - ((np.bincount(y[s], minlength=3) / s.sum()) ** 2).sum()) for s in (L, ~L))
            else:
                imp = sum(((y[s] - y[s].mean(0)) ** 2).sum() for s in (L, ~L))
            best = min(best, imp)
    return best


def main():
    global ok
    print("1. split search vs brute force")
    worst = 0.0
    for trial in range(20):
        X, yc, Y = make_data(80, 6, seed=trial)
        ids = np.arange(80)
        for task, y in (("classification", yc), ("regression", Y)):
            min_leaf = 1 + trial % 4
            if task == "classification":
                counts = np.bincount(y, minlength=3)
                parent_term = (counts ** 2).sum() / 80
                score, f, thr, _ = _search(X, ids, np.arange(6), y, task, 3, min_leaf)
                mine = 80 - score                       # weighted Gini of children = n - S
                L = X[:, f] <= thr
                direct = sum(s.sum() * (1 - ((np.bincount(y[s], minlength=3) / s.sum()) ** 2).sum()) for s in (L, ~L))
            else:
                yc_ = y - y.mean(0)
                score, f, thr, _ = _search(X, ids, np.arange(6), yc_, task, 2, min_leaf)
                mine = (yc_ ** 2).sum() - score         # children SSE = total SSE - S
                L = X[:, f] <= thr
                direct = sum(((y[s] - y[s].mean(0)) ** 2).sum() for s in (L, ~L))
            bf = brute_force(X, y, task, min_leaf)
            worst = max(worst, abs(mine - bf) / max(1, bf), abs(direct - bf) / max(1, bf))
    report("best impurity equals brute force (20 data sets x 2 tasks)", worst < 1e-9, f"max rel. diff {worst:.1e}")
    
    print("2. a full tree fits its training data")
    X, yc, Y = make_data(300, 8, seed=7)
    _, first = np.unique(X, axis=0, return_index=True)
    X, yc, Y = X[first], yc[first], Y[first]                    # unique inputs only
    t = build_tree(X, yc, np.arange(len(X)), "classification", 3, 8, 1, None, np.random.default_rng(0))
    report("classification tree: training accuracy 100%", (np.argmax(t.predict_value(X), 1) == yc).all(),
           f"{t.n_leaves} leaves, depth {t.depth()}")
    t = build_tree(X, Y, np.arange(len(X)), "regression", 2, 8, 1, None, np.random.default_rng(0))
    report("regression tree: training error 0", np.abs(t.predict_value(X) - Y).max() < 1e-9,
           f"{t.n_leaves} leaves, depth {t.depth()}")
    t5 = build_tree(X, Y, np.arange(len(X)), "regression", 2, 8, 5, None, np.random.default_rng(0))
    report("min_samples_leaf = 5 respected", t5.n_node[t5.feature < 0].min() >= 5,
           f"smallest leaf {t5.n_node[t5.feature < 0].min()}")
    
    print("3. group bootstrap and out-of-bag bookkeeping")
    X, yc, Y = make_data(400, 10, seed=3)
    groups = np.repeat(np.arange(40), 10)                       # 40 'reference points' x 10 scans
    f = RandomForest("regression", n_trees=15, max_features=4, bootstrap="group", seed=5).fit(X, Y, groups)
    seeds = np.random.SeedSequence(5).spawn(15)
    manual_sum, manual_cnt, leak = np.zeros((400, 2)), np.zeros(400), 0
    for s, tree in zip(seeds, f.trees):
        r = np.random.default_rng(s)
        times = np.bincount(r.integers(0, 40, 40), minlength=40)[groups]   # same draw as _fit_one
        oob = times == 0
        leak += len(set(groups[oob]) & set(groups[~oob]))       # a group both in and out of the bag?
        manual_sum[oob] += tree.predict_value(X[oob])
        manual_cnt[oob] += 1
    seen = manual_cnt > 0
    report("no reference point is both in-bag and out-of-bag", leak == 0)
    report("OOB counts match a manual recomputation", (manual_cnt == f.oob_count).all())
    report("OOB predictions match a manual recomputation",
           np.allclose(manual_sum[seen] / manual_cnt[seen, None], f.oob_value[seen]))
    
    print("4. parallel == serial")
    a = RandomForest("classification", n_trees=8, max_features=3, bootstrap="group", seed=2, n_jobs=1).fit(X, yc, groups)
    b = RandomForest("classification", n_trees=8, max_features=3, bootstrap="group", seed=2, n_jobs=2).fit(X, yc, groups)
    report("identical probabilities and OOB curve with 1 and 2 processes",
           np.array_equal(a.predict_proba(X), b.predict_proba(X)) and np.array_equal(a.oob_curve, b.oob_curve))
    
    print("5. feature importance")
    imp = a.feature_importances
    report("importances >= 0 and sum to 1", (imp >= 0).all() and abs(imp.sum() - 1) < 1e-9,
           f"largest: feature {imp.argmax()}")
    
    print("6. root split vs scikit-learn (reference only)")
    try:
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        agree = 0
        for trial in range(10):
            X, yc, Y = make_data(200, 6, seed=100 + trial)
            mine = build_tree(X, yc, np.arange(200), "classification", 3, 6, 1, 1, np.random.default_rng(0))
            sk = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, yc).tree_
            agree += mine.feature[0] == sk.feature[0] and abs(mine.threshold[0] - sk.threshold[0]) < 1e-9
            mine = build_tree(X, Y, np.arange(200), "regression", 2, 6, 1, 1, np.random.default_rng(0))
            sk = DecisionTreeRegressor(max_depth=1, random_state=0).fit(X, Y).tree_
            agree += mine.feature[0] == sk.feature[0] and abs(mine.threshold[0] - sk.threshold[0]) < 1e-9
        report("same root feature and threshold (10 data sets x 2 tasks)", agree == 20, f"{agree}/20")
    except ImportError:
        print("  scikit-learn not installed -- skipped")
    
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
