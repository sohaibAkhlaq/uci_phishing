import numpy as np
import pytest

from src.mlp_numpy import MLP_NumPy

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([0, 1, 1, 0])


@pytest.mark.parametrize("layers", [[3, 4, 1], [3, 5, 4, 1], [3, 1]])
def test_gradient_check_every_parameter(layers):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(6, 3))
    y = np.array([0, 1, 1, 0, 1, 0])
    net = MLP_NumPy(layers, seed=42)
    dW, db = net.backward(X, y)
    h = 1e-5
    for params, grads in ((net.W, dW), (net.b, db)):
        for p, g in zip(params, grads):
            for idx in np.ndindex(p.shape):
                original = p[idx]
                p[idx] = original + h
                plus = net.loss(X, y)
                p[idx] = original - h
                minus = net.loss(X, y)
                p[idx] = original
                numeric = (plus - minus) / (2 * h)
                rel = abs(numeric - g[idx]) / max(abs(numeric) + abs(g[idx]), 1e-12)
                assert rel < 1e-5, f"layer shape {p.shape} index {idx}: {rel:.2e}"


def test_momentum_update_rule():
    net = MLP_NumPy([2, 1], seed=0)
    w0 = net.W[0].copy()
    dW, _ = net.backward(XOR_X, XOR_Y)
    g1 = dW[0].copy()
    net.step(0.1, momentum=0.9)
    assert np.allclose(net.W[0], w0 - 0.1 * g1)
    w1 = net.W[0].copy()
    dW, _ = net.backward(XOR_X, XOR_Y)
    g2 = dW[0].copy()
    net.step(0.1, momentum=0.9)
    assert np.allclose(net.W[0], w1 + 0.9 * (-0.1 * g1) - 0.1 * g2)


def test_mlp_solves_xor():
    net = MLP_NumPy([2, 4, 1], seed=42)
    history = net.fit(XOR_X, XOR_Y, lr=0.5, epochs=5000, momentum=0.9)
    assert np.array_equal(net.predict(XOR_X), XOR_Y)
    assert history["loss"][-1] < history["loss"][0]


def test_single_layer_fails_xor():
    net = MLP_NumPy([2, 1], seed=42)
    net.fit(XOR_X, XOR_Y, lr=0.5, epochs=5000, momentum=0.9)
    assert (net.predict(XOR_X) == XOR_Y).mean() < 1.0


def test_stable_loss_for_extreme_logits():
    net = MLP_NumPy([1, 1])
    net.set_weights([[[1000.0]]], [[0.0]])
    assert net.loss([[1.0]], [0]) == pytest.approx(1000.0)
