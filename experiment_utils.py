from __future__ import annotations

import gzip
import pickle
import struct
import tarfile
import urllib.request
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OLD_LAB_CANDIDATES = [
    ROOT.parent / "june-2026-ai-research-lab",
    ROOT.parent.parent / "june-2026-ai-research-lab",
]
OLD_LAB = next((path for path in OLD_LAB_CANDIDATES if path.exists()), OLD_LAB_CANDIDATES[0])
SEED = 42
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist"
FASHION_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CORA_URL = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"
FACEBOOK_URL = "https://snap.stanford.edu/data/facebook_combined.txt.gz"


def read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count, rows, cols = struct.unpack(">IIII", handle.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected IDX image magic number {magic}")
        data = np.frombuffer(handle.read(), dtype=np.uint8).reshape(count, rows, cols)
    return data.astype(np.float32) / 255.0


def read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected IDX label magic number {magic}")
        labels = np.frombuffer(handle.read(), dtype=np.uint8)
    if len(labels) != count:
        raise ValueError("IDX label count mismatch")
    return labels.astype(np.int64)


def idx_dataset_paths(kind: str) -> Path:
    if kind == "mnist":
        candidates = [
            OLD_LAB / "04-mnist-federated-learning-simulation" / "data",
            OLD_LAB / "21-pytorch-mlp-mnist-training-loop" / "data",
        ]
    elif kind == "fashionmnist":
        candidates = [OLD_LAB / "18-federated-averaging-from-scratch-fashionmnist" / "data"]
    else:
        raise ValueError(kind)
    for path in candidates:
        if (path / "train-images-idx3-ubyte.gz").exists():
            return path
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    base_url = MNIST_URL if kind == "mnist" else FASHION_URL
    for filename in FILES.values():
        target = data / filename
        if not target.exists():
            urllib.request.urlretrieve(f"{base_url}/{filename}", target)
    return data


def load_idx_dataset(kind: str, train_limit: int | None = None, test_limit: int | None = None):
    data = idx_dataset_paths(kind)
    x_train = read_idx_images(data / "train-images-idx3-ubyte.gz")
    y_train = read_idx_labels(data / "train-labels-idx1-ubyte.gz")
    x_test = read_idx_images(data / "t10k-images-idx3-ubyte.gz")
    y_test = read_idx_labels(data / "t10k-labels-idx1-ubyte.gz")
    if train_limit:
        x_train, y_train = stratified_limit(x_train, y_train, train_limit)
    if test_limit:
        x_test, y_test = stratified_limit(x_test, y_test, test_limit)
    return x_train, y_train, x_test, y_test


def stratified_limit(x: np.ndarray, y: np.ndarray, limit: int):
    rng = np.random.default_rng(SEED)
    per_class = max(1, limit // len(np.unique(y)))
    indices = []
    for label in sorted(np.unique(y)):
        label_idx = np.where(y == label)[0]
        take = min(per_class, len(label_idx))
        indices.extend(rng.choice(label_idx, size=take, replace=False))
    indices = np.array(indices)
    rng.shuffle(indices)
    return x[indices], y[indices]


def load_cifar10(train_per_class: int = 500, test_per_class: int = 100):
    cached = OLD_LAB / "15-cifar10-cnn-image-classification-baseline" / "data"
    data = cached if (cached / "cifar-10-python.tar.gz").exists() else ROOT / "data"
    data.mkdir(exist_ok=True)
    extracted = data / "cifar-10-batches-py"
    archive = data / "cifar-10-python.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(CIFAR_URL, archive)

    def load_batch(name: str):
        path = extracted / name
        try:
            with path.open("rb") as handle:
                batch = pickle.load(handle, encoding="latin1")
        except (FileNotFoundError, PermissionError):
            with tarfile.open(archive, "r:gz") as tar:
                member = tar.extractfile(f"cifar-10-batches-py/{name}")
                if member is None:
                    raise FileNotFoundError(name)
                batch = pickle.load(member, encoding="latin1")
        x = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        y = np.array(batch["labels"], dtype=np.int64)
        return x, y

    xs, ys = [], []
    for batch_id in range(1, 6):
        x, y = load_batch(f"data_batch_{batch_id}")
        xs.append(x)
        ys.append(y)
    x_train_all = np.concatenate(xs)
    y_train_all = np.concatenate(ys)
    x_test_all, y_test_all = load_batch("test_batch")
    x_train, y_train = stratified_limit(x_train_all, y_train_all, train_per_class * 10)
    x_test, y_test = stratified_limit(x_test_all, y_test_all, test_per_class * 10)
    return x_train, y_train, x_test, y_test


def load_cora_graph():
    cached = OLD_LAB / "17-cora-node-classification-gcn-lab" / "data"
    data = cached if (cached / "cora.tgz").exists() else ROOT / "data"
    data.mkdir(exist_ok=True)
    extracted = data / "cora"
    archive = data / "cora.tgz"
    if not archive.exists():
        urllib.request.urlretrieve(CORA_URL, archive)
    if not extracted.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(data, filter="data")
    content = pd.read_csv(extracted / "cora.content", sep="\t", header=None)
    paper_ids = content.iloc[:, 0].astype(str).tolist()
    id_to_idx = {pid: idx for idx, pid in enumerate(paper_ids)}
    labels = content.iloc[:, -1].astype("category").cat.codes.to_numpy()
    cites = pd.read_csv(extracted / "cora.cites", sep="\t", header=None, names=["cited", "citing"], dtype=str)
    g = nx.Graph()
    g.add_nodes_from(range(len(paper_ids)))
    for cited, citing in cites.itertuples(index=False):
        if cited in id_to_idx and citing in id_to_idx:
            g.add_edge(id_to_idx[cited], id_to_idx[citing])
    return g, labels


def load_facebook_graph():
    cached = OLD_LAB / "10-facebook-social-network-community-detection" / "data" / "facebook_combined.txt.gz"
    path = cached if cached.exists() else ROOT / "data" / "facebook_combined.txt.gz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(FACEBOOK_URL, path)
    g = nx.Graph()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            a, b = line.strip().split()
            g.add_edge(int(a), int(b))
    return g


def sample_link_prediction_pairs(g: nx.Graph, n_positive: int = 3000):
    rng = np.random.default_rng(SEED)
    edges = np.array(list(g.edges()))
    rng.shuffle(edges)
    positives = [tuple(map(int, edge)) for edge in edges[: min(n_positive, len(edges))]]
    positive_set = {tuple(sorted(edge)) for edge in g.edges()}
    nodes = np.array(list(g.nodes()))
    negatives = []
    while len(negatives) < len(positives):
        u, v = rng.choice(nodes, size=2, replace=False)
        edge = tuple(sorted((int(u), int(v))))
        if edge not in positive_set:
            negatives.append((int(u), int(v)))
            positive_set.add(edge)
    pairs = positives + negatives
    y = np.array([1] * len(positives) + [0] * len(negatives))
    return pairs, y


def link_features(g: nx.Graph, pairs: list[tuple[int, int]]) -> np.ndarray:
    degree = dict(g.degree())
    clustering = nx.clustering(g)
    rows = []
    for u, v in pairs:
        nu = set(g.neighbors(u))
        nv = set(g.neighbors(v))
        common = len(nu & nv)
        union = len(nu | nv)
        jaccard = common / union if union else 0.0
        adamic = 0.0
        for w in nu & nv:
            deg = degree[w]
            if deg > 1:
                adamic += 1.0 / np.log(deg)
        preferential = degree[u] * degree[v]
        rows.append([common, jaccard, adamic, preferential, abs(degree[u] - degree[v]), (clustering[u] + clustering[v]) / 2])
    return np.array(rows, dtype=np.float32)
