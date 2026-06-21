import math
import random

# -------------------------
# Activation
# -------------------------
def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def sigmoid_prime(a):
    return a * (1 - a)

# -------------------------
# Loss (MSE)
# -------------------------
def mse(a, y):
    return (a - y) ** 2

def mse_grad(a, y):
    return 2 * (a - y)

# -------------------------
# Normalize function
# -------------------------
def normalize(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val + 1e-8)

# -------------------------
# Load CSV WITHOUT pandas
# -------------------------
def load_data(path):
    data = []
    with open(path, "r") as f:
        next(f)  # skip header

        for line in f:
            row = line.strip().split(",")

            glucose = float(row[1])
            bmi = float(row[5])
            label = int(row[-1])

            data.append([glucose, bmi, label])

    return data

# -------------------------
# Single Neuron
# -------------------------
class Perceptron:
    def __init__(self, n_inputs, seed=42):
        random.seed(seed)
        self.w = [random.uniform(-1, 1) for _ in range(n_inputs)]
        self.b = random.uniform(-1, 1)

    def forward(self, x):
        z = sum(wi * xi for wi, xi in zip(self.w, x)) + self.b
        a = sigmoid(z)
        return a

    def train(self, X, y, lr=0.1):
        loss_history = []

        for epoch in range(2000):
            total_loss = 0

            for xi, yi in zip(X, y):
                a = self.forward(xi)

                loss = mse(a, yi)
                total_loss += loss

                # backprop
                dL_da = mse_grad(a, yi)
                da_dz = sigmoid_prime(a)
                delta = dL_da * da_dz

                # update weights
                for i in range(len(self.w)):
                    self.w[i] -= lr * delta * xi[i]

                self.b -= lr * delta

            avg_loss = total_loss / len(X)
            loss_history.append(avg_loss)

            if epoch % 200 == 0:
                print(f"Epoch {epoch} | Loss = {avg_loss:.4f}")

        return loss_history

    def predict(self, x):
        return 1 if self.forward(x) >= 0.5 else 0

# -------------------------
# Accuracy
# -------------------------
def accuracy(model, X, y):
    correct = 0

    for xi, yi in zip(X, y):
        pred = model.predict(xi)
        if pred == yi:
            correct += 1

    return correct / len(X)

# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":

    data = load_data("diabetes.csv")

    # extract features
    glucose_vals = [row[0] for row in data]
    bmi_vals = [row[1] for row in data]

    g_min, g_max = min(glucose_vals), max(glucose_vals)
    b_min, b_max = min(bmi_vals), max(bmi_vals)

    X = []
    y = []

    for g, b, label in data:
        X.append([
            normalize(g, g_min, g_max),
            normalize(b, b_min, b_max)
        ])
        y.append(label)

    model = Perceptron(n_inputs=2)

    loss_history = model.train(X, y, lr=0.3)

    acc = accuracy(model, X, y)

    print("\nFinal Weights:", model.w)
    print("Final Bias:", model.b)
    print("Accuracy:", acc)