import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 7
np.random.seed(RANDOM_SEED)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def sigmoid_grad(a):
    return a * (1 - a)


def tanh_fn(x):
    return np.tanh(x)


def tanh_grad(a):
    return 1 - a**2


def relu(x):
    return np.maximum(0, x)


def relu_grad(x):
    return (x > 0).astype(float)


def leaky_relu(x, alpha=0.01):
    return np.where(x >= 0, x, alpha * x)


def leaky_relu_grad(x, alpha=0.01):
    return np.where(x >= 0, 1.0, alpha)


class MLP:
    def __init__(self, input_dim, hidden_dims, activation_name, alpha=0.01, learning_rate=0.05, seed=7):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.activation_name = activation_name
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        self.alphas = []
        self._init_params()

    def _init_params(self):
        dims = [self.input_dim] + self.hidden_dims + [1]
        for i in range(len(dims) - 1):
            limit = np.sqrt(6.0 / (dims[i] + dims[i + 1]))
            W = self.rng.uniform(-limit, limit, size=(dims[i], dims[i + 1]))
            b = np.zeros((1, dims[i + 1]))
            self.weights.append(W)
            self.biases.append(b)
            if self.activation_name == "prelu" and i < len(dims) - 2:
                self.alphas.append(np.full((1, dims[i + 1]), 0.01))

    def _activate(self, z):
        if self.activation_name == "sigmoid":
            return sigmoid(z)
        if self.activation_name == "tanh":
            return tanh_fn(z)
        if self.activation_name == "relu":
            return relu(z)
        if self.activation_name == "leaky_relu":
            return leaky_relu(z, self.alpha)
        if self.activation_name == "prelu":
            return np.where(z >= 0, z, self.alphas[len(self.alphas) - 1] * z)
        raise ValueError("unknown activation")

    def _activation_derivative(self, z, a):
        if self.activation_name == "sigmoid":
            return sigmoid_grad(a)
        if self.activation_name == "tanh":
            return tanh_grad(a)
        if self.activation_name == "relu":
            return relu_grad(z)
        if self.activation_name == "leaky_relu":
            return leaky_relu_grad(z, self.alpha)
        if self.activation_name == "prelu":
            return np.where(z >= 0, 1.0, self.alphas[len(self.alphas) - 1])
        raise ValueError("unknown activation")

    def _activate_layer(self, z, layer_idx):
        if self.activation_name == "prelu":
            return np.where(z >= 0, z, self.alphas[layer_idx] * z)
        if self.activation_name == "leaky_relu":
            return leaky_relu(z, self.alpha)
        if self.activation_name == "relu":
            return relu(z)
        if self.activation_name == "tanh":
            return tanh_fn(z)
        if self.activation_name == "sigmoid":
            return sigmoid(z)
        raise ValueError("unknown activation")

    def _activation_derivative_layer(self, z, a, layer_idx):
        if self.activation_name == "prelu":
            return np.where(z >= 0, 1.0, self.alphas[layer_idx])
        if self.activation_name == "leaky_relu":
            return leaky_relu_grad(z, self.alpha)
        if self.activation_name == "relu":
            return relu_grad(z)
        if self.activation_name == "tanh":
            return tanh_grad(a)
        if self.activation_name == "sigmoid":
            return sigmoid_grad(a)
        raise ValueError("unknown activation")

    def _forward(self, X):
        cache = {"A": [X]}
        A = X
        preacts = []
        for layer_idx in range(len(self.weights) - 1):
            Z = A @ self.weights[layer_idx] + self.biases[layer_idx]
            preacts.append(Z)
            A = self._activate_layer(Z, layer_idx)
            cache["A"].append(A)
        # output layer
        Z_out = A @ self.weights[-1] + self.biases[-1]
        preacts.append(Z_out)
        pred = sigmoid(Z_out)
        cache["Z"] = preacts
        cache["pred"] = pred
        return pred, cache

    def _backward(self, X, y, cache):
        m = X.shape[0]
        pred = cache["pred"]
        grads_w = []
        grads_b = []
        grads_alpha = []
        delta = (pred - y.reshape(-1, 1)) / m

        grad_w_out = cache["A"][-1].T @ delta
        grad_b_out = np.sum(delta, axis=0, keepdims=True)
        grads_w.append(grad_w_out)
        grads_b.append(grad_b_out)
        grads_alpha.append(None)

        delta_next = delta @ self.weights[-1].T
        for layer_idx in reversed(range(len(self.weights) - 1)):
            A_prev = cache["A"][layer_idx]
            Z_curr = cache["Z"][layer_idx]
            A_curr = cache["A"][layer_idx + 1]
            if self.activation_name == "prelu":
                deriv = self._activation_derivative_layer(Z_curr, A_curr, layer_idx)
                delta_curr = delta_next * deriv
            else:
                deriv = self._activation_derivative_layer(Z_curr, A_curr, layer_idx)
                delta_curr = delta_next * deriv

            grad_w = A_prev.T @ delta_curr
            grad_b = np.sum(delta_curr, axis=0, keepdims=True)
            grads_w.append(grad_w)
            grads_b.append(grad_b)
            if self.activation_name == "prelu":
                grad_alpha = np.sum((-Z_curr[Z_curr < 0]) * delta_curr[Z_curr < 0], axis=0, keepdims=True)
                grads_alpha.append(grad_alpha)
            else:
                grads_alpha.append(None)
            delta_next = delta_curr @ self.weights[layer_idx].T

        grads_w = list(reversed(grads_w))
        grads_b = list(reversed(grads_b))
        grads_alpha = list(reversed(grads_alpha))
        return grads_w, grads_b, grads_alpha

    def update(self, grads_w, grads_b, grads_alpha):
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * grads_w[i]
            self.biases[i] -= self.learning_rate * grads_b[i]
            if self.activation_name == "prelu" and i < len(self.alphas):
                self.alphas[i] -= self.learning_rate * grads_alpha[i]

    def train(self, X, y, epochs=400):
        history = []
        for epoch in range(epochs):
            pred, cache = self._forward(X)
            loss = -np.mean(y * np.log(np.clip(pred, 1e-8, 1 - 1e-8)) + (1 - y) * np.log(np.clip(1 - pred, 1e-8, 1 - 1e-8)))
            grads_w, grads_b, grads_alpha = self._backward(X, y, cache)
            self.update(grads_w, grads_b, grads_alpha)
            history.append(loss)
        return history

    def predict_proba(self, X):
        pred, _ = self._forward(X)
        return pred

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int).ravel()

    def gradient_norms(self, X, y):
        pred, cache = self._forward(X)
        grads_w, grads_b, grads_alpha = self._backward(X, y, cache)
        norms = []
        for grad in grads_w[:-1]:
            norms.append(np.linalg.norm(grad))
        return norms


def prepare_data():
    X, y = make_moons(400, noise=0.2, random_state=RANDOM_SEED)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=RANDOM_SEED)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test


def run_activation_comparison():
    X_train, X_test, y_train, y_test = prepare_data()
    activations = ["sigmoid", "tanh", "relu"]
    label_map = {"sigmoid": "Sigmoid", "tanh": "Tanh", "relu": "ReLU"}
    gradient_norms = {}
    accuracies = {}
    losses = {}

    for name in activations:
        lr = 0.01 if name in {"sigmoid", "tanh"} else 0.03
        model = MLP(input_dim=2, hidden_dims=[16, 16, 16], activation_name=name, learning_rate=lr, seed=RANDOM_SEED)
        history = model.train(X_train, y_train, epochs=800)
        pred = model.predict(X_test)
        acc = (pred == y_test).mean()
        gradient_norms[name] = model.gradient_norms(X_train, y_train)
        accuracies[name] = acc
        losses[name] = history

    plt.figure(figsize=(7, 4.5))
    for name in activations:
        plt.plot(range(1, len(gradient_norms[name]) + 1), gradient_norms[name], label=label_map[name], marker="o", markersize=3)
    plt.xlabel("Hidden layer")
    plt.ylabel("Gradient norm")
    plt.title("Gradient flow across hidden layers")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "gradient_flow_comparison.png"), dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for name in activations:
        plt.plot(losses[name], label=label_map[name], linewidth=1.6)
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("Training loss for sigmoid, tanh, and ReLU")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "activation_loss_comparison.png"), dpi=180)
    plt.close()

    return accuracies, gradient_norms, losses


def run_relu_variant_comparison():
    X_train, X_test, y_train, y_test = prepare_data()
    variants = ["relu", "leaky_relu", "prelu"]
    histories = {}
    accuracies = {}

    for name in variants:
        model = MLP(input_dim=2, hidden_dims=[16, 16, 16], activation_name=name, learning_rate=0.02, seed=RANDOM_SEED)
        history = model.train(X_train, y_train, epochs=700)
        pred = model.predict(X_test)
        acc = (pred == y_test).mean()
        histories[name] = history
        accuracies[name] = acc

    plt.figure(figsize=(7, 4.5))
    for name in variants:
        plt.plot(histories[name], label=name.replace("_", " ").title(), linewidth=1.6)
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("ReLU variants training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "relu_variant_comparison.png"), dpi=180)
    plt.close()

    return accuracies, histories


def run_depth_comparison():
    X_train, X_test, y_train, y_test = prepare_data()
    depth_configs = [
        ("Shallow", [8]),
        ("Medium", [16, 16]),
        ("Deep", [16, 16, 16]),
    ]
    accuracies = {}
    losses = {}

    for name, hidden_dims in depth_configs:
        model = MLP(input_dim=2, hidden_dims=hidden_dims, activation_name="relu", learning_rate=0.03, seed=RANDOM_SEED)
        history = model.train(X_train, y_train, epochs=600)
        pred = model.predict(X_test)
        acc = (pred == y_test).mean()
        accuracies[name] = acc
        losses[name] = history

    plt.figure(figsize=(7, 4.5))
    for name, hidden_dims in depth_configs:
        plt.plot(losses[name], label=name, linewidth=1.6)
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("Effect of depth on training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "depth_comparison.png"), dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    depths = [1, 2, 3]
    acc_vals = [accuracies[name] for name, _ in depth_configs]
    plt.plot(depths, acc_vals, marker="o", linewidth=2.0, color="tab:green")
    plt.xticks(depths, [name for name, _ in depth_configs])
    plt.xlabel("Network depth")
    plt.ylabel("Test accuracy")
    plt.title("Test accuracy vs depth")
    plt.ylim(0.7, 1.0)
    plt.tight_layout()
    plt.savefig(os.path.join("outputs", "depth_accuracy.png"), dpi=180)
    plt.close()

    return accuracies, losses


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    accuracies1, gradient_norms, losses = run_activation_comparison()
    accuracies2, histories = run_relu_variant_comparison()
    depth_accuracies, depth_losses = run_depth_comparison()

    print("Activation comparison accuracies:")
    for name, acc in accuracies1.items():
        print(f"- {name}: {acc:.3f}")

    print("\nReLU variant accuracies:")
    for name, acc in accuracies2.items():
        print(f"- {name}: {acc:.3f}")

    print("\nDepth comparison accuracies:")
    for name, acc in depth_accuracies.items():
        print(f"- {name}: {acc:.3f}")

    print("\nGradient norms by layer:")
    for name, norms in gradient_norms.items():
        print(f"- {name}: {norms}")

    print("\nPlots saved to outputs/ directory.")
