"""
check_models.py -- correctness checks for linear_models.py.

Run:  python check_models.py

1. Softmax gradient: analytic gradient vs central finite differences.
2. Ridge: solution satisfies the normal equations (X^T X + lam I) beta = X^T y.
3. Lasso: solution satisfies the optimality (KKT) conditions
       |2 x_j^T r| <= lam           if beta_j = 0
        2 x_j^T r  = lam sign(beta_j) otherwise,          r = y - X beta
4. L1 softmax: same kind of optimality conditions on the weights.
5. (Optional) agreement with scikit-learn on the same objective.
   scikit-learn is used ONLY here as an independent reference; nothing in
   the project code imports it.
"""
import numpy as np
from linear_models import RidgeRegression, LassoRegression, SoftmaxRegression

rng = np.random.default_rng(0)
n, p, K = 400, 30, 4
X = rng.normal(size=(n, p)) * rng.uniform(0.2, 3.0, size=p)
X[:, 5] = X[:, 4] + 0.01 * rng.normal(size=n)               # two nearly collinear columns
B_true = rng.normal(size=(p, 2)) * (rng.random((p, 1)) < 0.3)
Y = X @ B_true + 0.5 * rng.normal(size=(n, 2)) + np.array([3.0, -7.0])
y_cls = np.argmax(X @ rng.normal(size=(p, K)) + rng.gumbel(size=(n, K)), axis=1)
Y1h = np.eye(K)[y_cls]
ok = True


def report(name, value, limit):
    global ok
    passed = value < limit
    ok &= passed
    print(f"  [{'PASS' if passed else 'FAIL'}] {name:55s} {value:.2e}  (limit {limit:.0e})")


print("1. softmax gradient vs finite differences")
m = SoftmaxRegression(lam=0.0)
W, b = 0.3 * rng.normal(size=(p, K)), 0.3 * rng.normal(size=K)
_, gW, gb = m.nll_and_grad(X, Y1h, W, b)
eps, worst = 1e-6, 0.0
for _ in range(60):
    j, k = rng.integers(p), rng.integers(K)
    Wp, Wm = W.copy(), W.copy()
    Wp[j, k] += eps
    Wm[j, k] -= eps
    num = (m.nll_and_grad(X, Y1h, Wp, b)[0] - m.nll_and_grad(X, Y1h, Wm, b)[0]) / (2 * eps)
    worst = max(worst, abs(num - gW[j, k]) / max(1.0, abs(num)))
for k in range(K):
    bp, bm = b.copy(), b.copy()
    bp[k] += eps
    bm[k] -= eps
    num = (m.nll_and_grad(X, Y1h, W, bp)[0] - m.nll_and_grad(X, Y1h, W, bm)[0]) / (2 * eps)
    worst = max(worst, abs(num - gb[k]) / max(1.0, abs(num)))
report("max relative error (60 weights + all biases)", worst, 1e-6)

print("2. ridge normal equations")
lam = 5.0
r = RidgeRegression(lam).fit(X, Y)
Xc, Yc = X - X.mean(0), Y - Y.mean(0)
report("|| (X'X + lam I) beta - X'y ||_inf", np.abs((Xc.T @ Xc + lam * np.eye(p)) @ r.coef - Xc.T @ Yc).max(), 1e-8)

print("3. lasso optimality (KKT) conditions")
lam = 60.0
l = LassoRegression(lam, tol=1e-10, max_sweeps=20000).fit(X, Y)
g = 2 * Xc.T @ (Yc - Xc @ l.coef)                            # = -dRSS/dbeta
zero = l.coef == 0
report("zero coefficients:   max(|2 x_j'r| - lam, 0)", max(0.0, (np.abs(g[zero]) - lam).max()), 1e-6)
report("active coefficients: |2 x_j'r - lam sign(beta_j)|", np.abs(g[~zero] - lam * np.sign(l.coef[~zero])).max(), 1e-6)
print(f"       ({zero.sum()} of {zero.size} coefficients are exactly zero, {l.n_sweeps} sweeps)")

print("4. L1 softmax optimality conditions")
lam = 3.0
s = SoftmaxRegression(lam, "l1", tol=1e-10, max_iter=100000).fit(X, y_cls, K)
_, gW, gb = s.nll_and_grad(X, Y1h, s.W, s.b)
zero = s.W == 0
report("zero weights:   max(|dNLL/dw| - lam, 0)", max(0.0, (np.abs(gW[zero]) - lam).max()), 1e-5)
report("active weights: |dNLL/dw + lam sign(w)|", np.abs(gW[~zero] + lam * np.sign(s.W[~zero])).max(), 1e-5)
report("biases:         |dNLL/db|", np.abs(gb).max(), 1e-5)
print(f"       ({zero.sum()} of {zero.size} weights are exactly zero, {s.n_iter} iterations)")

print("5. agreement with scikit-learn (reference only)")
try:
    from sklearn.linear_model import Ridge, Lasso, LogisticRegression
    sk = Ridge(alpha=5.0).fit(X, Y)
    report("ridge   max |coef - sklearn|", np.abs(RidgeRegression(5.0).fit(X, Y).coef - sk.coef_.T).max(), 1e-8)
    # sklearn Lasso minimises RSS/(2n) + alpha*||b||_1  ->  alpha = lam / (2n)
    sk = Lasso(alpha=60.0 / (2 * n), tol=1e-12, max_iter=100000).fit(X, Y[:, 0])
    report("lasso   max |coef - sklearn|", np.abs(l.coef[:, 0] - sk.coef_).max(), 1e-6)
    # sklearn L2 logistic minimises NLL + ||W||^2 / (2C)   ->  C = 1 / (2 lam)
    lam = 2.0
    mine = SoftmaxRegression(lam, "l2", tol=1e-10, max_iter=100000).fit(X, y_cls, K)
    sk = LogisticRegression(C=1 / (2 * lam), tol=1e-10, max_iter=50000).fit(X, y_cls)
    report("softmax-L2 max |prob - sklearn|", np.abs(mine.predict_proba(X) - sk.predict_proba(X)).max(), 1e-5)
except ImportError:
    print("  scikit-learn not installed -- skipped")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
