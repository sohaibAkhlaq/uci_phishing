"""Multi-layer perceptron written with NumPy only.

Sigmoid hidden and output units, binary cross-entropy, backpropagation by the
chain rule, momentum and optional RMSProp / step decay. A layer list without a
hidden layer, e.g. [2, 1], gives a single-layer model.

Shapes: X is (n, d_in); W[l] is (d_l, d_{l+1}); b[l] is (d_{l+1},).
"""
import numpy as np

from src.perceptron import sigmoid


class MLP_NumPy:
    def __init__(self, layers, seed=42, optimizer="sgd", rho=0.9, eps=1e-8):
        if len(layers) < 2 or layers[-1] != 1:
            raise ValueError("layers must look like [d_in, ..., 1]")
        if optimizer not in ("sgd", "rmsprop"):
            raise ValueError("optimizer must be 'sgd' or 'rmsprop'")
        self.layers = list(layers)
        self.optimizer, self.rho, self.eps = optimizer, rho, eps
        self.rng = np.random.default_rng(seed)
        # Xavier/Glorot uniform initialisation, suited to sigmoid units.
        self.W = [self.rng.uniform(-1, 1, (i, o)) * np.sqrt(6.0 / (i + o))
                  for i, o in zip(layers[:-1], layers[1:])]
        self.b = [np.zeros(o) for o in layers[1:]]
        self.reset_state()

    def reset_state(self):
        """Clear momentum velocities and RMSProp running averages."""
        self.vW = [np.zeros_like(w) for w in self.W]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.sW = [np.zeros_like(w) for w in self.W]
        self.sb = [np.zeros_like(b) for b in self.b]

    def set_weights(self, W, b):
        """Load fixed weights (used for the hand check)."""
        W = [np.array(w, dtype=float) for w in W]
        b = [np.array(v, dtype=float) for v in b]
        if [w.shape for w in W] != [w.shape for w in self.W] or \
           [v.shape for v in b] != [v.shape for v in self.b]:
            raise ValueError("weight shapes do not match the layer sizes")
        self.W, self.b = W, b
        self.reset_state()

    def forward(self, X):
        """Return the output probabilities (n, 1) and cache every activation."""
        a = np.asarray(X, dtype=float)
        self.activations = [a]
        self.pre_activations = []
        for W, b in zip(self.W, self.b):
            z = a @ W + b
            a = sigmoid(z)
            self.pre_activations.append(z)
            self.activations.append(a)
        return a

    def loss(self, X, y):
        """Mean binary cross-entropy, computed from the logit for stability.

        BCE = max(z, 0) - z*y + log(1 + exp(-|z|)).
        """
        self.forward(X)
        z = self.pre_activations[-1]
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))

    def backward(self, X, y):
        """Return (dW, db): gradients of the mean loss for every layer."""
        self.forward(X)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n = len(y)
        dW = [None] * len(self.W)
        db = [None] * len(self.b)
        # Output layer: dL/dz = (a - y)/n  (sigmoid and BCE derivatives cancel).
        delta = (self.activations[-1] - y) / n
        for layer in range(len(self.W) - 1, -1, -1):
            dW[layer] = self.activations[layer].T @ delta
            db[layer] = delta.sum(axis=0)
            if layer > 0:
                a = self.activations[layer]
                # chain rule through the weights, then the sigmoid a(1 - a)
                delta = (delta @ self.W[layer].T) * a * (1.0 - a)
        self.grads = (dW, db)
        return dW, db

    def step(self, lr, momentum=0.0):
        """Update parameters from the last backward() call.

        sgd:      v = momentum*v - lr*grad;                      w += v
        rmsprop:  s = rho*s + (1-rho)*grad^2
                  v = momentum*v - lr*grad/(sqrt(s) + eps);      w += v
        """
        dW, db = self.grads
        for params, grads, vel, sq in ((self.W, dW, self.vW, self.sW),
                                       (self.b, db, self.vb, self.sb)):
            for i, g in enumerate(grads):
                if self.optimizer == "rmsprop":
                    sq[i] = self.rho * sq[i] + (1 - self.rho) * g ** 2
                    g = g / (np.sqrt(sq[i]) + self.eps)
                vel[i] = momentum * vel[i] - lr * g
                params[i] += vel[i]

    def fit(self, X, y, lr=0.5, epochs=1000, momentum=0.0, batch_size=None,
            X_val=None, y_val=None, lr_schedule=None):
        """Train and return a history dict.

        batch_size=None means full-batch gradient descent. lr_schedule, if
        given, maps (base_lr, epoch_index) to the rate used in that epoch.
        history['loss'][i] is the training loss after epoch i+1.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n = len(y)
        size = n if batch_size is None else batch_size
        history = {"loss": [], "val_loss": [], "lr": []}
        for epoch in range(epochs):
            rate = lr if lr_schedule is None else lr_schedule(lr, epoch)
            order = np.arange(n) if size >= n else self.rng.permutation(n)
            for start in range(0, n, size):
                idx = order[start:start + size]
                self.backward(X[idx], y[idx])
                self.step(rate, momentum)
            history["lr"].append(rate)
            history["loss"].append(self.loss(X, y))
            if X_val is not None:
                history["val_loss"].append(self.loss(X_val, y_val))
        return history

    def predict_proba(self, X):
        return self.forward(X).ravel()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
