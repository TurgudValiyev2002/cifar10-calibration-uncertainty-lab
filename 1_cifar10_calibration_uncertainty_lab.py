from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.append(str(ROOT.parent))
from experiment_utils import SEED, load_cifar10


class SmallCifarCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(48 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    rows, total = [], 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (conf >= lo) & (conf < hi if i < bins - 1 else conf <= hi)
        if mask.sum() == 0:
            rows.append({"bin_low": lo, "bin_high": hi, "count": 0, "accuracy": None, "confidence": None, "gap": None})
            continue
        acc = correct[mask].mean()
        c = conf[mask].mean()
        gap = abs(acc - c)
        total += gap * mask.mean()
        rows.append({"bin_low": lo, "bin_high": hi, "count": int(mask.sum()), "accuracy": acc, "confidence": c, "gap": gap})
    return total, pd.DataFrame(rows)


def best_temperature(val_logits: np.ndarray, y_val: np.ndarray, label: str) -> float:
    temps = np.linspace(0.5, 5.0, 19)
    rows = []
    for t in temps:
        rows.append({"model_family": label, "temperature": t, "validation_nll": log_loss(y_val, softmax(val_logits, t))})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{label}_temperature_search.csv", index=False)
    return float(df.sort_values("validation_nll").iloc[0]["temperature"])


def evaluate_calibration(label: str, test_logits: np.ndarray, y_test: np.ndarray, best_t: float):
    rows = []
    for name, t in [("uncalibrated", 1.0), ("temperature_scaled", best_t)]:
        probs = softmax(test_logits, t)
        score, bins = ece(probs, y_test)
        bins.to_csv(RESULTS / f"{label}_{name}_reliability_bins.csv", index=False)
        rows.append({
            "model_family": label,
            "method": name,
            "temperature": t,
            "accuracy": accuracy_score(y_test, probs.argmax(axis=1)),
            "nll": log_loss(y_test, probs),
            "ece": score,
            "mean_confidence": probs.max(axis=1).mean(),
        })
    return rows


def pca_logistic_logits(x_train_img, y_train, x_test_img, y_test):
    x = x_train_img.reshape(len(x_train_img), -1).astype(np.float32) / 255.0
    x_test = x_test_img.reshape(len(x_test_img), -1).astype(np.float32) / 255.0
    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    x_test = scaler.transform(x_test)
    pca = PCA(n_components=128, random_state=SEED)
    x = pca.fit_transform(x)
    x_test = pca.transform(x_test)
    x_train, x_val, y_train_split, y_val = train_test_split(x, y_train, test_size=0.20, stratify=y_train, random_state=SEED)
    model = LogisticRegression(max_iter=600, random_state=SEED, solver="lbfgs")
    model.fit(x_train, y_train_split)
    return model.decision_function(x_val), y_val, model.decision_function(x_test)


def make_cnn_arrays(x_train_img, x_test_img):
    x_train = x_train_img.astype(np.float32) / 255.0
    x_test = x_test_img.astype(np.float32) / 255.0
    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
    return ((x_train - mean) / std).transpose(0, 3, 1, 2), ((x_test - mean) / std).transpose(0, 3, 1, 2)


def cnn_logits(x_train_img, y_train, x_test_img, y_test):
    torch.manual_seed(SEED)
    x_train_all, x_test = make_cnn_arrays(x_train_img, x_test_img)
    train_idx, val_idx = train_test_split(np.arange(len(y_train)), test_size=0.20, stratify=y_train, random_state=SEED)
    train_loader = DataLoader(
        TensorDataset(torch.tensor(x_train_all[train_idx], dtype=torch.float32), torch.tensor(y_train[train_idx], dtype=torch.long)),
        batch_size=128,
        shuffle=True,
    )
    model = SmallCifarCNN()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, 7):
        labels, preds, losses = [], [], []
        for xb, yb in train_loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            losses.append(loss.item() * len(xb))
            labels.extend(yb.numpy())
            preds.extend(logits.argmax(1).detach().numpy())
        history.append({"epoch": epoch, "loss": sum(losses) / len(train_idx), "train_accuracy": accuracy_score(labels, preds)})
    pd.DataFrame(history).to_csv(RESULTS / "cnn_training_history.csv", index=False)
    model.eval()
    with torch.no_grad():
        val_logits = model(torch.tensor(x_train_all[val_idx], dtype=torch.float32)).numpy()
        test_logits = model(torch.tensor(x_test, dtype=torch.float32)).numpy()
    return val_logits, y_train[val_idx], test_logits


def plot_reliability(metrics: pd.DataFrame) -> None:
    plt.figure(figsize=(6, 6))
    for _, row in metrics.iterrows():
        bins = pd.read_csv(RESULTS / f"{row['model_family']}_{row['method']}_reliability_bins.csv").dropna()
        plt.plot(bins["confidence"], bins["accuracy"], marker="o", label=f"{row['model_family']} {row['method']}")
    plt.plot([0, 1], [0, 1], "k--", label="perfect")
    plt.xlabel("Mean confidence")
    plt.ylabel("Accuracy")
    plt.title("CIFAR-10 reliability diagrams")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / "reliability_diagram.png", dpi=180)
    plt.close()


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    x_train_img, y_train, x_test_img, y_test = load_cifar10(train_per_class=500, test_per_class=120)
    rows = []
    for family, fn in [("pca_logistic", pca_logistic_logits), ("cnn", cnn_logits)]:
        val_logits, y_val, test_logits = fn(x_train_img, y_train, x_test_img, y_test)
        t = best_temperature(val_logits, y_val, family)
        rows.extend(evaluate_calibration(family, test_logits, y_test, t))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "calibration_metrics.csv", index=False)
    plot_reliability(metrics)

    plt.figure(figsize=(7, 4))
    labels = metrics["model_family"] + "_" + metrics["method"]
    plt.bar(labels, metrics["ece"], color="#4c78a8")
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("ECE")
    plt.title("Expected calibration error comparison")
    plt.tight_layout()
    plt.savefig(RESULTS / "ece_comparison.png", dpi=180)
    plt.close()
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
