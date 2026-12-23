"""
neural_net.py -- neural networks written from scratch in NumPy (Method 3).

    Dense, ReLU, Dropout, Sequential   building blocks with forward and backward passes
    MultiTaskNet                       shared trunk + two heads: 13-class softmax (building-floor)
                                       and 2 linear outputs (longitude, latitude)
    Autoencoder                        encoder (same shape as the trunk) + mirrored decoder
    Adam                               the Adam optimiser
    pretrain_autoencoder, train_multitask
                                       mini-batch training with early stopping
    PCA                                principal component analysis (baseline for the code)

------------------------------------------------------------------------------
Backpropagation
------------------------------------------------------------------------------
Every layer stores what it needs in forward() and returns dLoss/dInput in
backward(grad_output).  For a dense layer  z = x W + b  with batch input x:

    dL/dW = x^T (dL/dz),      dL/db = sum over the batch of dL/dz,      dL/dx = (dL/dz) W^T

ReLU passes the gradient where its input was positive and blocks it elsewhere.
Dropout (training only) multiplies by the same random 0/(1/(1-p)) mask in both
passes, so the expected activation is unchanged and nothing is rescaled at test time.

------------------------------------------------------------------------------
Losses (mean over the B samples of a mini-batch)
------------------------------------------------------------------------------
Classification  CE  = -(1/B) sum_i log softmax(z_i)[y_i]          dCE/dz  = (P - Y) / B
Regression      MSE = (1/B) sum_i ||t_hat_i - t_i||^2             dMSE/dt = 2 (t_hat - t) / B
                (targets are standardised coordinates, both summed: squared Euclidean error)
Multi-task      L = CE + w_reg * MSE + (lam/2) * sum of squared weights (biases not penalised)
Autoencoder     L = (1/(B p)) sum_i ||x_hat_i - x_i||^2 + (lam/2) * sum of squared weights

------------------------------------------------------------------------------
Denoising (input masking)
------------------------------------------------------------------------------
During training each DETECTED access point of an input scan is switched to
"not detected" with probability mask_rate (its value becomes the scaled code
of 0).  The autoencoder must reconstruct the clean scan; the supervised network
must still predict the right label.  This imitates scans in which some access
points are missed, which is exactly what changes between phones and visits.
"""
import time
import numpy as np

DTYPE = np.float32


# ============================================================================
# Layers
# ============================================================================
class Dense:
    def __init__(self, n_in, n_out, rng, gain=2.0, dtype=DTYPE):
        # He initialisation (gain 2) for layers followed by ReLU, gain 1 for linear outputs
        self.W = (rng.standard_normal((n_in, n_out)) * np.sqrt(gain / n_in)).astype(dtype)
        self.b = np.zeros(n_out, dtype=dtype)
        self.dW, self.db = np.zeros_like(self.W), np.zeros_like(self.b)

    def forward(self, x, train=False):
        self.x = x
        return x @ self.W + self.b

    def backward(self, g):
        self.dW[...] = self.x.T @ g
        self.db[...] = g.sum(axis=0)
        return g @ self.W.T

    def params(self):
        return [(self.W, self.dW, True), (self.b, self.db, False)]   # (value, gradient, penalised?)


class ReLU:
    def forward(self, x, train=False):
        self.mask = x > 0
        return x * self.mask

    def backward(self, g):
        return g * self.mask

    def params(self):
        return []


class Dropout:
    """Inverted dropout.  With fixed=True the last mask is reused (gradient checks)."""

    def __init__(self, p, rng):
        self.p, self.rng, self.fixed, self.mask = p, rng, False, None

    def forward(self, x, train=False):
        if not train or self.p == 0:
            self.mask = None
            return x
        if not (self.fixed and self.mask is not None):
            self.mask = (self.rng.random(x.shape) >= self.p).astype(x.dtype) / (1.0 - self.p)
        return x * self.mask

    def backward(self, g):
        return g if self.mask is None else g * self.mask

    def params(self):
        return []


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x, train=False):
        for layer in self.layers:
            x = layer.forward(x, train)
        return x

    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def dense_layers(self):
        return [layer for layer in self.layers if isinstance(layer, Dense)]


# ============================================================================
# Losses
# ============================================================================
def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(z):
    return np.exp(log_softmax(z))


def l2_penalty(params, lam):
    return 0.5 * lam * sum(float((v.astype(np.float64) ** 2).sum()) for v, _, pen in params if pen)


def add_l2_gradient(params, lam):
    if lam:
        for v, g, pen in params:
            if pen:
                g += lam * v


# ============================================================================
# Networks
# ============================================================================
def make_stack(sizes, rng, dropout=0.0, final_relu=True, dtype=DTYPE):
    """Dense+ReLU(+Dropout) blocks: sizes = [n_in, h1, h2, ...]."""
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = i == len(sizes) - 2
        layers.append(Dense(a, b, rng, gain=2.0 if (final_relu or not last) else 1.0, dtype=dtype))
        if final_relu or not last:
            layers.append(ReLU())
            if dropout > 0:
                layers.append(Dropout(dropout, rng))
    return Sequential(layers)


class MultiTaskNet:
    """Trunk  n_in -> 256 -> 128 -> 64  (ReLU, dropout), then two heads:
         classification head  64 -> head_hidden -> n_classes   (softmax)
         regression head      64 -> head_hidden -> 2           (linear, standardised coordinates)
    """

    def __init__(self, n_in, n_classes, n_out=2, trunk=(256, 128, 64), head_hidden=64, dropout=0.2,
                 seed=0, dtype=DTYPE):
        self.rng = np.random.default_rng(seed)
        self.dtype = dtype
        self.trunk = make_stack([n_in, *trunk], self.rng, dropout, final_relu=True, dtype=dtype)
        self.cls_head = make_stack([trunk[-1], head_hidden, n_classes], self.rng, 0.0, final_relu=False, dtype=dtype)
        self.reg_head = make_stack([trunk[-1], head_hidden, n_out], self.rng, 0.0, final_relu=False, dtype=dtype)
        self.parts = [self.trunk, self.cls_head, self.reg_head]

    def params(self):
        return [p for part in self.parts for p in part.params()]

    def forward(self, X, train=False):
        h = self.trunk.forward(X, train)
        return self.cls_head.forward(h, train), self.reg_head.forward(h, train)

    def loss_and_grad(self, X, y, T, w_reg, lam, train=True):
        """Multi-task loss on one batch and gradients of all parameters (stored in .dW/.db)."""
        B = X.shape[0]
        z, t_hat = self.forward(X, train)
        logp = log_softmax(z)
        ce = -logp[np.arange(B), y].mean()
        diff = t_hat - T
        mse = (diff ** 2).sum(axis=1).mean()
        gz = np.exp(logp)
        gz[np.arange(B), y] -= 1.0
        gz /= B
        gt = (2.0 * w_reg / B) * diff
        g_h = self.cls_head.backward(gz.astype(self.dtype)) + self.reg_head.backward(gt.astype(self.dtype))
        self.trunk.backward(g_h)
        add_l2_gradient(self.params(), lam)
        return float(ce), float(mse), float(ce + w_reg * mse + l2_penalty(self.params(), lam))

    def load_encoder(self, ae):
        """Copy the pretrained encoder weights into the trunk (shapes must match)."""
        for dst, src in zip(self.trunk.dense_layers(), ae.encoder.dense_layers()):
            dst.W[...] = src.W
            dst.b[...] = src.b

    def predict(self, X, batch=4096):
        P, T = [], []
        for s in range(0, X.shape[0], batch):
            z, t = self.forward(X[s:s + batch], train=False)
            P.append(softmax(z.astype(np.float64)))
            T.append(t.astype(np.float64))
        return np.vstack(P), np.vstack(T)

    def get_state(self):
        return [v.copy() for v, _, _ in self.params()]

    def set_state(self, state):
        for (v, _, _), s in zip(self.params(), state):
            v[...] = s


class Autoencoder:
    """Encoder n_in -> 256 -> 128 -> 64 (ReLU), decoder 64 -> 128 -> 256 -> n_in (last layer linear).
    activation="linear" removes all ReLUs (used to check the link with PCA)."""

    def __init__(self, n_in, sizes=(256, 128, 64), seed=0, activation="relu", dtype=DTYPE):
        rng = np.random.default_rng(seed)
        self.dtype = dtype
        if activation == "relu":
            self.encoder = make_stack([n_in, *sizes], rng, 0.0, final_relu=True, dtype=dtype)
            self.decoder = make_stack([sizes[-1], *sizes[-2::-1], n_in], rng, 0.0, final_relu=False, dtype=dtype)
        else:
            self.encoder = Sequential([Dense(a, b, rng, 1.0, dtype) for a, b in zip([n_in, *sizes[:-1]], sizes)])
            dec = [sizes[-1], *sizes[-2::-1], n_in]
            self.decoder = Sequential([Dense(a, b, rng, 1.0, dtype) for a, b in zip(dec[:-1], dec[1:])])

    def params(self):
        return self.encoder.params() + self.decoder.params()

    def loss_and_grad(self, X_in, X_target, lam):
        B, p = X_target.shape
        h = self.encoder.forward(X_in, True)
        X_hat = self.decoder.forward(h, True)
        diff = X_hat - X_target
        mse = float((diff.astype(np.float64) ** 2).mean())
        g = (2.0 / (B * p)) * diff
        self.encoder.backward(self.decoder.backward(g.astype(self.dtype)))
        add_l2_gradient(self.params(), lam)
        return mse, mse + l2_penalty(self.params(), lam)

    def encode(self, X, batch=4096):
        return np.vstack([self.encoder.forward(X[s:s + batch]) for s in range(0, X.shape[0], batch)])

    def reconstruct(self, X, batch=4096):
        return np.vstack([self.decoder.forward(self.encoder.forward(X[s:s + batch]))
                          for s in range(0, X.shape[0], batch)])

    def reconstruction_error(self, X):
        return float(((self.reconstruct(X).astype(np.float64) - X) ** 2).mean())

    def get_state(self):
        return [v.copy() for v, _, _ in self.params()]

    def set_state(self, state):
        for (v, _, _), s in zip(self.params(), state):
            v[...] = s


# ============================================================================
# Optimiser
# ============================================================================
class Adam:
    """m <- b1 m + (1-b1) g,  v <- b2 v + (1-b2) g^2,
       theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)   with bias-corrected m_hat, v_hat."""

    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(v) for v, _, _ in params]
        self.v = [np.zeros_like(v) for v, _, _ in params]
        self.t = 0

    def step(self):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for (val, grad, _), m, v in zip(self.params, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * grad
            v *= self.b2
            v += (1 - self.b2) * grad * grad
            val -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


# ============================================================================
# Input masking
# ============================================================================
def mask_inputs(X, D, rate, z0, rng):
    """Switch each detected access point (D == True) to 'not detected' (value z0) with prob. rate."""
    if rate <= 0:
        return X
    drop = D & (rng.random(D.shape) < rate)
    return np.where(drop, z0, X).astype(X.dtype)


# ============================================================================
# Training loops
# ============================================================================
def pretrain_autoencoder(ae, X, D, X_val, z0, epochs=60, batch=256, lr=1e-3, lam=1e-5, mask_rate=0.2,
                         patience=10, seed=0, verbose=False):
    """Denoising autoencoder: masked input, clean target.  Early stopping on the clean
    reconstruction error of X_val.  Returns the history; the best weights are kept."""
    rng = np.random.default_rng(seed)
    opt = Adam(ae.params(), lr)
    hist = {"train": [], "val": [], "time": 0.0}
    best, best_state, wait, t0 = np.inf, ae.get_state(), 0, time.perf_counter()
    for ep in range(epochs):
        order = rng.permutation(X.shape[0])
        tot = 0.0
        for s in range(0, X.shape[0], batch):
            idx = order[s:s + batch]
            Xin = mask_inputs(X[idx], D[idx], mask_rate, z0, rng)
            mse, _ = ae.loss_and_grad(Xin, X[idx], lam)
            opt.step()
            tot += mse * idx.size
        hist["train"].append(tot / X.shape[0])
        hist["val"].append(ae.reconstruction_error(X_val))
        if verbose:
            print(f"    AE epoch {ep + 1:3d}: train {hist['train'][-1]:.5f}  val {hist['val'][-1]:.5f}", flush=True)
        if hist["val"][-1] < best - 1e-7:
            best, best_state, wait = hist["val"][-1], ae.get_state(), 0
        else:
            wait += 1
            if wait >= patience:
                break
    ae.set_state(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val"])) + 1
    hist["time"] = time.perf_counter() - t0
    return hist


def train_multitask(net, X, y, T, D, X_val, y_val, T_val, z0, coord_scale, epochs=150, batch=256, lr=1e-3,
                    lam=1e-4, w_reg=1.0, mask_rate=0.0, patience=15, lr_patience=5, lr_factor=0.3, min_lr=1e-5,
                    seed=0, verbose=False):
    """Mini-batch Adam with early stopping on the validation loss (CE + w_reg * MSE).
    The learning rate is multiplied by lr_factor when the validation loss has not
    improved for lr_patience epochs (never below min_lr); training stops after
    `patience` epochs without improvement.  coord_scale converts standardised
    coordinates back to metres for the history.  The weights of the best
    validation epoch are kept."""
    rng = np.random.default_rng(seed)
    opt = Adam(net.params(), lr)
    hist = {k: [] for k in ("train_loss", "val_loss", "val_class_err", "val_dist", "lr")}
    best, best_state, wait, since_drop, t0 = np.inf, net.get_state(), 0, 0, time.perf_counter()
    for ep in range(epochs):
        order = rng.permutation(X.shape[0])
        tot = 0.0
        for s in range(0, X.shape[0], batch):
            idx = order[s:s + batch]
            Xin = mask_inputs(X[idx], D[idx], mask_rate, z0, rng)
            _, _, loss = net.loss_and_grad(Xin, y[idx], T[idx], w_reg, lam)
            opt.step()
            tot += loss * idx.size
        P, T_hat = net.predict(X_val)
        ce = -np.log(np.maximum(P[np.arange(len(y_val)), y_val], 1e-12)).mean()
        mse = ((T_hat - T_val) ** 2).sum(1).mean()
        val_loss = ce + w_reg * mse
        hist["train_loss"].append(tot / X.shape[0])
        hist["val_loss"].append(float(val_loss))
        hist["val_class_err"].append(float((P.argmax(1) != y_val).mean()))
        hist["val_dist"].append(float(np.sqrt((((T_hat - T_val) * coord_scale) ** 2).sum(1)).mean()))
        hist["lr"].append(opt.lr)
        if verbose:
            print(f"    epoch {ep + 1:3d}: train {hist['train_loss'][-1]:.4f}  val {val_loss:.4f}  "
                  f"class err {hist['val_class_err'][-1]:.4f}  dist {hist['val_dist'][-1]:.2f} m  lr {opt.lr:.1e}",
                  flush=True)
        if val_loss < best - 1e-6:
            best, best_state, wait, since_drop = val_loss, net.get_state(), 0, 0
        else:
            wait += 1
            since_drop += 1
            if wait >= patience:
                break
            if since_drop >= lr_patience and opt.lr > min_lr:
                opt.lr = max(min_lr, opt.lr * lr_factor)
                since_drop = 0
    net.set_state(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val_loss"])) + 1
    hist["epochs_run"] = len(hist["val_loss"])
    hist["time"] = time.perf_counter() - t0
    return hist


# ============================================================================
# PCA (baseline for the 64-dimensional code)
# ============================================================================
class PCA:
    """Principal components of the training inputs from the SVD of the centred data matrix."""

    def __init__(self, k):
        self.k = k

    def fit(self, X):
        self.mean = X.mean(axis=0)
        _, s, Vt = np.linalg.svd((X - self.mean).astype(np.float64), full_matrices=False)
        self._all_components = Vt                        # every component, for error-vs-k curves
        self.components = Vt[:self.k]                    # (k, p)
        var = s ** 2
        self.explained_ratio_all = var / var.sum()       # for every possible k
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T

    def reconstruction_error(self, X, k=None):
        V = self.components if k is None else self._all_components[:k]
        Z = (X - self.mean) @ V.T
        return float((((Z @ V) + self.mean - X) ** 2).mean())
