import numpy as np
import pytest

from src.perceptron import ACTIVATIONS, Perceptron

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
AND = np.array([0, 0, 0, 1])
OR = np.array([0, 1, 1, 1])
XOR = np.array([0, 1, 1, 0])


@pytest.mark.parametrize("y", [AND, OR], ids=["AND", "OR"])
@pytest.mark.parametrize("lr", [0.01, 0.1, 0.5, 1.0])
def test_linearly_separable_converges(y, lr):
    model = Perceptron().fit(X, y, lr=lr, epochs=100)
    assert model.converged_epoch is not None
    assert np.array_equal(model.predict(X), y)


def test_xor_never_converges():
    model = Perceptron().fit(X, XOR, lr=0.1, epochs=1000)
    assert model.converged_epoch is None
    assert len(model.errors_per_epoch) == 1000
    assert min(model.errors_per_epoch) >= 1
    assert model.error_rate(X, XOR) >= 0.25


def test_single_update_rule():
    # zero weights give yhat = step(0) = 1, target 0: w -= lr * x, b -= lr
    model = Perceptron().fit(np.array([[2.0, -1.0]]), [0], lr=0.5, epochs=1)
    assert np.allclose(model.w, [-1.0, 0.5])
    assert model.b == -0.5


@pytest.mark.parametrize("name", ["sigmoid", "linear", "step"])
def test_activation_derivatives(name):
    f, df = ACTIVATIONS[name]
    z = np.array([-2.0, -0.3, 0.4, 1.7])  # away from the step discontinuity
    h = 1e-6
    assert np.allclose(df(z), (f(z + h) - f(z - h)) / (2 * h), atol=1e-8)
