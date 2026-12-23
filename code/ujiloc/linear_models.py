"""
linear_models.py -- regularized linear models written from scratch in NumPy.

Regression (longitude, latitude)            objective (course notation, ch. 5)
    RidgeRegression    closed form          RSS(beta) + lam * ||beta||_2^2
    LassoRegression    coordinate descent   RSS(beta) + lam * ||beta||_1

Classification (building-floor class)
    SoftmaxRegression  accelerated proximal gradient (FISTA)
                                            NLL(W, b) + lam * ||W||_2^2   (penalty="l2")
                                            NLL(W, b) + lam * ||W||_1     (penalty="l1")

Conventions
    X : (n, p) inputs, Y : (n, m) real targets or y : (n,) class indices.
    The intercept is never penalised.  For regression it is handled by
    centring X and Y (as in the lecture notes); for softmax it is a
    separate bias vector b.
"""
import numpy as np


def soft_threshold(z, t):
    """S(z, t) = sign(z) * max(|z| - t, 0)   (the lasso shrinkage operator)."""
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


# ============================================================================
# Regression
# ============================================================================
class _LinearRegressor:
    """Shared fit/predict logic: centre the data, call self._solve(G, C)."""

    def fit(self, X, Y, warm_start=None):
        Y = Y.reshape(len(Y), -1)
        self.x_mean, self.y_mean = X.mean(axis=0), Y.mean(axis=0)
        Xc, Yc = X - self.x_mean, Y - self.y_mean
        G = Xc.T @ Xc                     # (p, p) Gram matrix  X^T X
        C = Xc.T @ Yc                     # (p, m)              X^T Y
        self.fit_gram(G, C, warm_start)
        return self

    def fit_gram(self, G, C, warm_start=None):
        """Fit directly from G = X^T X and C = X^T Y of centred data.
        Lets cross-validation reuse G and C for every value of lam."""
        self.coef = self._solve(G, C, warm_start)          # (p, m)
        return self

    def predict(self, X):
        return (X - self.x_mean) @ self.coef + self.y_mean


class RidgeRegression(_LinearRegressor):
    """beta = (X^T X + lam I)^(-1) X^T y  on centred data."""

    def __init__(self, lam):
        self.lam = lam

    def _solve(self, G, C, warm_start=None):
        return np.linalg.solve(G + self.lam * np.eye(G.shape[0]), C)


class LassoRegression(_LinearRegressor):
    """Lasso by cyclic coordinate descent.

    Minimising RSS + lam*||beta||_1 over the single coordinate beta_j with
    all others fixed has the closed-form solution

        beta_j = S(rho_j, lam / 2) / (x_j^T x_j),
        rho_j  = x_j^T (y - X beta + x_j beta_j)
               = C_j - (G beta)_j + G_jj beta_j .

    Only G = X^T X and C = X^T y are needed, so one sweep over all p
    coordinates costs O(p^2), independent of n.  Q = G beta is kept up to
    date after every coordinate change.  All m outputs are updated together
    (they do not interact; this is only vectorisation).
    """

    def __init__(self, lam, tol=1e-6, max_sweeps=5000):
        self.lam, self.tol, self.max_sweeps = lam, tol, max_sweeps

    def _solve(self, G, C, warm_start=None):
        p, m = C.shape
        B = np.zeros((p, m)) if warm_start is None else warm_start.copy()
        Q = G @ B
        diag = np.diag(G).copy()
        active = np.flatnonzero(diag > 0)            # constant columns stay at 0
        half = self.lam / 2.0
        for sweep in range(self.max_sweeps):
            max_change = 0.0
            for j in active:
                rho = C[j] - Q[j] + diag[j] * B[j]
                new = soft_threshold(rho, half) / diag[j]
                delta = new - B[j]
                if delta.any():
                    Q += np.outer(G[:, j], delta)
                    B[j] = new
                    max_change = max(max_change, np.abs(delta).max())
            if max_change < self.tol:
                break
        self.n_sweeps = sweep + 1
        return B


# ============================================================================
# Classification
# ============================================================================
def softmax(Z):
    """Row-wise softmax, numerically stable (subtract the row maximum)."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def log_softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))


class SoftmaxRegression:
    """Multinomial logistic regression with an L2 or L1 penalty.

    Model      P(y = k | x) = exp(x^T w_k + b_k) / sum_l exp(x^T w_l + b_l)
    Objective  F(W, b) = - sum_i log P(y_i | x_i) + lam * pen(W)

    Gradient of the negative log-likelihood (P = predicted probabilities,
    Y = one-hot labels):
        dNLL/dW = X^T (P - Y),      dNLL/db = sum_i (P_i - Y_i)

    Optimiser: accelerated proximal gradient (FISTA) with a fixed step 1/L.
      * The NLL has a Lipschitz-continuous gradient with constant
        L <= 0.5 * lambda_max([1 X]^T [1 X]), so no step-size tuning is needed.
      * penalty="l2": the penalty is smooth and is added to the gradient.
      * penalty="l1": after each gradient step the weights go through the
        soft-threshold operator, which produces exact zeros.
      * Momentum is reset whenever it points uphill (adaptive restart).
      * Stopping rule: the "gradient mapping" G = (theta_m - theta_new) / step
        equals the gradient for the L2 problem and is zero exactly at the
        minimiser for the L1 problem.  Stop when max|G| / n < tol, i.e. when
        the average per-sample gradient is negligible.
    """

    def __init__(self, lam, penalty="l2", tol=1e-4, max_iter=3000):
        assert penalty in ("l2", "l1")
        self.lam, self.penalty, self.tol, self.max_iter = lam, penalty, tol, max_iter

    # ---- objective and gradient (used by the optimiser and by the tests) ----
    def nll_and_grad(self, X, Y, W, b):
        """Negative log-likelihood (sum over samples) and its gradient."""
        Z = X @ W + b
        nll = -(Y * log_softmax(Z)).sum()
        R = softmax(Z) - Y                              # (n, K) residuals
        return nll, X.T @ R, R.sum(axis=0)

    def penalty_value(self, W):
        return self.lam * ((W ** 2).sum() if self.penalty == "l2" else np.abs(W).sum())

    def objective(self, X, Y, W, b):
        return self.nll_and_grad(X, Y, W, b)[0] + self.penalty_value(W)

    # ---- training -----------------------------------------------------------
    def fit(self, X, y, K=None, warm_start=None, L=None):
        n, p = X.shape
        K = int(y.max()) + 1 if K is None else K
        Y = np.zeros((n, K))
        Y[np.arange(n), y] = 1.0

        if L is None:
            L = self.lipschitz(X)
        if self.penalty == "l2":
            L = L + 2.0 * self.lam
        step = 1.0 / L

        if warm_start is None:
            W, b = np.zeros((p, K)), np.zeros(K)
        else:
            W, b = warm_start[0].copy(), warm_start[1].copy()
        Wm, bm, t = W.copy(), b.copy(), 1.0            # momentum point
        for it in range(self.max_iter):
            _, gW, gb = self.nll_and_grad(X, Y, Wm, bm)
            if self.penalty == "l2":
                W_new = Wm - step * (gW + 2.0 * self.lam * Wm)
            else:
                W_new = soft_threshold(Wm - step * gW, step * self.lam)
            b_new = bm - step * gb

            dW, db = W_new - W, b_new - b
            # adaptive restart: momentum direction opposes the last step
            if ((Wm - W_new) * dW).sum() + ((bm - b_new) * db).sum() > 0:
                t = 1.0
            t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_new
            Wm_old, bm_old = Wm, bm
            Wm, bm = W_new + beta * dW, b_new + beta * db
            W, b, t = W_new, b_new, t_new

            grad_map = max(np.abs(Wm_old - W_new).max(), np.abs(bm_old - b_new).max()) / step
            if grad_map / n < self.tol:
                break
        self.W, self.b, self.n_iter = W, b, it + 1
        self.converged = grad_map / n < self.tol
        return self

    @staticmethod
    def lipschitz(X):
        """0.5 * largest eigenvalue of [1 X]^T [1 X]."""
        Xa = np.column_stack([np.ones(X.shape[0]), X])
        return 0.5 * np.linalg.eigvalsh(Xa.T @ Xa)[-1]

    # ---- prediction ---------------------------------------------------------
    def predict_proba(self, X):
        return softmax(X @ self.W + self.b)

    def predict(self, X):
        return np.argmax(X @ self.W + self.b, axis=1)
