"""
check_nn.py -- correctness checks for neural_net.py (synthetic data, under a minute).

Run:  python check_nn.py

1. Backpropagation of the multi-task network (both heads, dropout, L2 penalty)
   agrees with central finite differences of the loss, in float64.
2. The same for the autoencoder's reconstruction loss.
3. Adam drives a convex quadratic to its analytic minimiser A^-1 b.
   (Random biases are used in 1-2 so that no ReLU sits exactly on its kink,
   where a finite difference is not a derivative.)
4. A LINEAR autoencoder trained by gradient descent learns the same subspace
   as PCA (principal angles ~ 0).  This is the classic link between
   autoencoders and PCA, and it checks the autoencoder end to end.
5. The network can fit a tiny training set perfectly (no penalty, no dropout).
6. Input masking switches off about mask_rate of the detected access points
   and never touches undetected ones; dropout keeps the mean activation.
7. Copying the pretrained encoder into the network's trunk reproduces the
   encoder's output exactly.
"""
import numpy as np
from neural_net import (MultiTaskNet, Autoencoder, Adam, Dropout, mask_inputs, PCA)

ok = True


def report(name, passed, detail=""):
    global ok
    ok &= bool(passed)
    print(f"  [{'PASS' if passed else 'FAIL'}] {name:62s} {detail}")


def grad_check(model, loss_fn, n_checks, rng, eps=1e-5):
    """Max relative difference between analytic and numerical gradients over random entries."""
    loss_fn()                                            # fills the analytic gradients
    analytic = [g.copy() for _, g, _ in model.params()]
    worst = 0.0
    params = model.params()
    for _ in range(n_checks):
        i = rng.integers(len(params))
        v = params[i][0]
        j = tuple(rng.integers(s) for s in v.shape)
        old = v[j]
        v[j] = old + eps
        lp = loss_fn()
        v[j] = old - eps
        lm = loss_fn()
        v[j] = old
        num = (lp - lm) / (2 * eps)
        worst = max(worst, abs(num - analytic[i][j]) / max(1e-6, abs(num) + abs(analytic[i][j])))
    loss_fn()
    return worst


def main():
    rng = np.random.default_rng(0)

    print("1. multi-task network: backpropagation vs finite differences")
    n, p, K = 32, 12, 4
    X = rng.standard_normal((n, p))
    y = rng.integers(0, K, n)
    T = rng.standard_normal((n, 2))
    net = MultiTaskNet(p, K, trunk=(9, 7, 5), head_hidden=6, dropout=0.3, seed=1, dtype=np.float64)
    for part in net.parts:
        for layer in part.layers:
            if isinstance(layer, Dropout):
                layer.fixed = True                      # same dropout mask in every forward pass
    # Biases start at 0, so a unit whose inputs are all dropped sits exactly on the
    # ReLU kink, where the finite difference is not the derivative.  Small random
    # biases move every unit off the kink.
    for v, _, penalised in net.params():
        if not penalised:
            v += 0.1 * rng.standard_normal(v.shape)
    loss = lambda: net.loss_and_grad(X, y, T, w_reg=0.7, lam=0.05, train=True)[2]   # noqa: E731
    worst = grad_check(net, loss, 300, rng)
    report("max relative error, 300 random weights and biases", worst < 1e-6, f"{worst:.1e}")

    print("2. autoencoder: backpropagation vs finite differences")
    ae = Autoencoder(p, sizes=(9, 7, 5), seed=2, dtype=np.float64)
    for v, _, penalised in ae.params():
        if not penalised:
            v += 0.1 * rng.standard_normal(v.shape)
    Xin = X * (rng.random(X.shape) > 0.3)
    loss = lambda: ae.loss_and_grad(Xin, X, lam=0.05)[1]                              # noqa: E731
    worst = grad_check(ae, loss, 300, rng)
    report("max relative error, 300 random weights and biases", worst < 1e-6, f"{worst:.1e}")

    print("3. Adam on a convex quadratic  f = 0.5 x'Ax - b'x")
    M = rng.standard_normal((6, 6))
    A, b = M @ M.T + 6 * np.eye(6), rng.standard_normal(6)
    x, g = np.zeros(6), np.zeros(6)
    opt = Adam([(x, g, False)], lr=0.05)
    for lr in (0.05, 0.005, 0.0005):                    # constant-step Adam only hovers near the
        opt.lr = lr                                     # minimiser; smaller steps let it settle
        for _ in range(3000):
            g[...] = A @ x - b
            opt.step()
    err = np.abs(x - np.linalg.solve(A, b)).max()
    report("reaches A^-1 b (step size 0.05, then 0.005, then 0.0005)", err < 1e-9, f"max error {err:.1e}")

    print("4. linear autoencoder learns the PCA subspace")
    scales = np.array([5.0, 4.0, 3.0, 0.4, 0.35, 0.3, 0.3, 0.25, 0.2, 0.2])
    Q, _ = np.linalg.qr(rng.standard_normal((10, 10)))
    Xl = (rng.standard_normal((800, 10)) * scales) @ Q.T
    lin = Autoencoder(10, sizes=(6, 3), activation="linear", seed=3, dtype=np.float64)
    opt = Adam(lin.params(), lr=0.01)
    for _ in range(6000):
        lin.loss_and_grad(Xl, Xl, lam=0.0)
        opt.step()
    D = [layer.W for layer in lin.decoder.layers]
    span_ae, _ = np.linalg.qr((D[0] @ D[1]).T)           # decoder image of the 3-d code
    span_pca = PCA(3).fit(Xl).components.T
    cos = np.linalg.svd(span_ae.T @ span_pca, compute_uv=False)
    angle = np.degrees(np.arccos(np.clip(cos.min(), -1, 1)))
    report("largest principal angle to the PCA subspace", angle < 1.0, f"{angle:.3f} degrees")
    ratio = lin.reconstruction_error(Xl) / PCA(3).fit(Xl).reconstruction_error(Xl)
    report("reconstruction error equals PCA's", abs(ratio - 1) < 1e-3, f"ratio {ratio:.5f}")

    print("5. the network can fit a tiny training set")
    Xs, ys, Ts = rng.standard_normal((40, 12)), rng.integers(0, 4, 40), rng.standard_normal((40, 2))
    tiny = MultiTaskNet(12, 4, trunk=(32, 32, 16), head_hidden=16, dropout=0.0, seed=4, dtype=np.float64)
    opt = Adam(tiny.params(), lr=0.01)
    for _ in range(2000):
        tiny.loss_and_grad(Xs, ys, Ts, 1.0, 0.0)
        opt.step()
    P, Th = tiny.predict(Xs)
    report("training accuracy 100%, squared error < 1e-3",
           (P.argmax(1) == ys).all() and ((Th - Ts) ** 2).mean() < 1e-3,
           f"acc {(P.argmax(1) == ys).mean():.2f}, mse {((Th - Ts) ** 2).mean():.1e}")
    report("predicted probabilities sum to 1", np.allclose(P.sum(1), 1))

    print("6. input masking and dropout")
    S = rng.integers(0, 3, (2000, 50))
    Dm = S > 0
    z0 = -np.arange(50, dtype=float)
    Xm = np.where(Dm, S, z0)
    out = mask_inputs(Xm, Dm, 0.25, z0, np.random.default_rng(5))
    switched = (out != Xm)
    rate = switched[Dm].mean()
    report("about 25% of detected APs switched off, undetected untouched",
           abs(rate - 0.25) < 0.01 and not switched[~Dm].any() and np.all(out[switched] == np.broadcast_to(z0, out.shape)[switched]),
           f"rate {rate:.3f}")
    drop = Dropout(0.4, np.random.default_rng(6))
    ones = np.ones((4000, 100))
    m = drop.forward(ones, train=True).mean()
    report("dropout keeps the mean activation (inverted dropout)", abs(m - 1) < 0.01, f"mean {m:.3f}")
    report("dropout does nothing at test time", np.array_equal(drop.forward(ones, train=False), ones))

    print("7. pretrained encoder copied into the trunk")
    ae = Autoencoder(12, sizes=(9, 7, 5), seed=7)
    net = MultiTaskNet(12, 4, trunk=(9, 7, 5), head_hidden=6, dropout=0.2, seed=8)
    net.load_encoder(ae)
    Xf = rng.standard_normal((50, 12)).astype(np.float32)
    report("trunk output equals encoder output", np.array_equal(net.trunk.forward(Xf), ae.encode(Xf)))

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
