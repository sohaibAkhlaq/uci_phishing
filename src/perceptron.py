"""Single-unit models written with NumPy only: activations, Perceptron, delta rule."""
import numpy as np


def step(z):
    return (np.asarray(z) >= 0).astype(float)


def step_derivative(z):
    """Zero everywhere it is defined, so gradient descent cannot use it."""
    return np.zeros_like(np.asarray(z, dtype=float))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def linear(z):
    return np.asarray(z, dtype=float)


def linear_derivative(z):
    return np.ones_like(np.asarray(z, dtype=float))


ACTIVATIONS = {
    "step": (step, step_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative),
    "linear": (linear, linear_derivative),
}


class Perceptron:
    """Step-activation perceptron trained with the classical online rule.

    init="zeros" or "random" (uniform in [-0.5, 0.5], seeded). With zero
    initialisation the learning rate only rescales w and b.
    """

    def __init__(self, init="zeros", seed=42, shuffle=False):
        if init not in ("zeros", "random"):
            raise ValueError("init must be 'zeros' or 'random'")
        self.init, self.seed, self.shuffle = init, seed, shuffle
        self.w, self.b = None, 0.0
        self.errors_per_epoch = []
        self.converged_epoch = None

    def fit(self, X, y, lr=0.1, epochs=100):
        """Train until an epoch makes no mistake or `epochs` is reached.

        errors_per_epoch[i] counts the mistakes (updates) made during epoch i+1.
        converged_epoch is the first error-free epoch (1-based) or None.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        if self.init == "zeros":
            self.w, self.b = np.zeros(d), 0.0
        else:
            self.w, self.b = rng.uniform(-0.5, 0.5, d), float(rng.uniform(-0.5, 0.5))
        self.errors_per_epoch, self.converged_epoch = [], None

        for epoch in range(1, epochs + 1):
            order = rng.permutation(n) if self.shuffle else range(n)
            errors = 0
            for i in order:
                yhat = 1.0 if X[i] @ self.w + self.b >= 0 else 0.0
                delta = y[i] - yhat
                if delta != 0:
                    self.w += lr * delta * X[i]
                    self.b += lr * delta
                    errors += 1
            self.errors_per_epoch.append(errors)
            if errors == 0:
                self.converged_epoch = epoch
                break
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.w + self.b

    def predict(self, X):
        return step(self.decision_function(X)).astype(int)

    def error_rate(self, X, y):
        return float(np.mean(self.predict(X) != np.asarray(y).ravel()))


class DeltaUnit:
    """One unit with a differentiable activation, batch gradient descent on MSE.

    Update: w -= lr * mean((a - y) * f'(z) * x).
    """

    def __init__(self, activation="sigmoid"):
        self.f, self.df = ACTIVATIONS[activation]
        self.w, self.b = None, 0.0
        self.loss_history = []

    def fit(self, X, y, lr=0.1, epochs=1000):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        self.loss_history = []
        for _ in range(epochs):
            z = X @ self.w + self.b
            a = self.f(z)
            self.loss_history.append(float(0.5 * np.mean((a - y) ** 2)))
            delta = (a - y) * self.df(z)
            self.w -= lr * X.T @ delta / len(y)
            self.b -= lr * float(delta.mean())
        return self

    def output(self, X):
        return self.f(np.asarray(X, dtype=float) @ self.w + self.b)

    def predict(self, X):
        return (self.output(X) >= 0.5).astype(int)
