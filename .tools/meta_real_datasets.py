import gzip
import importlib.util
import os
import pickle
import shutil
import tarfile
import urllib.request
from typing import Any, Dict, Tuple

import numpy as np


_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

_IDX_DATASETS = {
    "mnist": {
        "prefix": "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz",
    },
    "fashion_mnist": {
        "prefix": "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz",
    },
}

_CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

_SCALE_ROWS = {
    "tiny": 384,
    "small": 1536,
    "medium": 4096,
    "large": 8192,
    "hpc": 12000,
}

_SCALE_EPOCHS = {
    "tiny": 4,
    "small": 6,
    "medium": 8,
    "large": 10,
    "hpc": 12,
}


def cache_root() -> str:
    root = os.environ.get("OMNIOPT_DATASET_CACHE")
    if root:
        return root
    return os.path.join(os.path.expanduser("~"), ".cache", "omniopt_datasets")


def _download(url: str, path: str) -> None:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": "OmniOpt-meta-problem/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, open(temporary, "wb") as stream:
        shutil.copyfileobj(response, stream)
    os.replace(temporary, path)


def _read_idx_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        header = stream.read(16)
        if len(header) != 16:
            raise ValueError(f"{path} is not a valid IDX image file")
        magic = int.from_bytes(header[0:4], "big")
        if magic != 2051:
            raise ValueError(f"{path} has unexpected IDX magic {magic}")
        count = int.from_bytes(header[4:8], "big")
        rows = int.from_bytes(header[8:12], "big")
        columns = int.from_bytes(header[12:16], "big")
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(count, rows, columns)


def _read_idx_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError(f"{path} is not a valid IDX label file")
        magic = int.from_bytes(header[0:4], "big")
        if magic != 2049:
            raise ValueError(f"{path} has unexpected IDX label magic {magic}")
        count = int.from_bytes(header[4:8], "big")
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(count).astype(np.int64)


def _load_idx_dataset(dataset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if dataset in _CACHE:
        return _CACHE[dataset]
    specification = _IDX_DATASETS[dataset]
    root = cache_root()
    npz_path = os.path.join(root, dataset + ".npz")
    if os.path.exists(npz_path):
        with np.load(npz_path) as archive:
            _CACHE[dataset] = (
                archive["x_train"],
                archive["y_train"],
                archive["x_test"],
                archive["y_test"],
            )
        return _CACHE[dataset]
    raw_dir = os.path.join(root, dataset + "_raw")
    paths = {}
    for key in ("train_images", "train_labels", "test_images", "test_labels"):
        path = os.path.join(raw_dir, specification[key])
        _download(specification["prefix"] + specification[key], path)
        paths[key] = path
    values = (
        _read_idx_images(paths["train_images"]),
        _read_idx_labels(paths["train_labels"]),
        _read_idx_images(paths["test_images"]),
        _read_idx_labels(paths["test_labels"]),
    )
    os.makedirs(root, exist_ok=True)
    np.savez_compressed(
        npz_path,
        x_train=values[0],
        y_train=values[1],
        x_test=values[2],
        y_test=values[3],
    )
    _CACHE[dataset] = values
    return values


def _load_cifar10() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "cifar10" in _CACHE:
        return _CACHE["cifar10"]
    root = cache_root()
    npz_path = os.path.join(root, "cifar10.npz")
    if os.path.exists(npz_path):
        with np.load(npz_path) as archive:
            _CACHE["cifar10"] = (
                archive["x_train"],
                archive["y_train"],
                archive["x_test"],
                archive["y_test"],
            )
        return _CACHE["cifar10"]
    tar_path = os.path.join(root, "cifar-10-python.tar.gz")
    _download(_CIFAR_URL, tar_path)

    def read_batch(name: str) -> Tuple[np.ndarray, np.ndarray]:
        with tarfile.open(tar_path, "r:gz") as archive:
            member = archive.extractfile("cifar-10-batches-py/" + name)
            if member is None:
                raise ValueError(f"missing CIFAR-10 member {name}")
            payload = pickle.load(member, encoding="bytes")
        images = np.frombuffer(payload[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
        images = images.transpose(0, 2, 3, 1).copy()
        labels = np.asarray(payload[b"labels"], dtype=np.int64)
        return images, labels

    x_train, y_train = read_batch("data_batch_1")
    x_test, y_test = read_batch("test_batch")
    values = (x_train, y_train, x_test, y_test)
    os.makedirs(root, exist_ok=True)
    np.savez_compressed(
        npz_path,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    _CACHE["cifar10"] = values
    return values


def _take(images: np.ndarray, labels: np.ndarray, limit: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    if len(images) <= limit:
        return images, labels
    indices = rng.choice(len(images), size=limit, replace=False)
    return images[indices], labels[indices]


def real_image_data(dataset: str, size: str, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if dataset == "cifar10":
        x_train, y_train, x_test, y_test = _load_cifar10()
    else:
        x_train, y_train, x_test, y_test = _load_idx_dataset(dataset)
    limit = _SCALE_ROWS.get(size, _SCALE_ROWS["small"])
    if dataset == "cifar10":
        limit = max(192, limit // 2)
    rng = np.random.default_rng(seed)
    train_images, train_labels = _take(x_train, y_train, limit, rng)
    test_images, test_labels = _take(x_test, y_test, max(96, limit // 4), rng)
    return train_images, train_labels, test_images, test_labels


def _torch_cnn_loss(dataset: str, params: Dict[str, Any], size: str, seed: int) -> float:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    x_train, y_train, x_test, y_test = real_image_data(dataset, size, seed)
    train_images = torch.from_numpy(x_train).permute(0, 3, 1, 2).float().div_(255.0)
    test_images = torch.from_numpy(x_test).permute(0, 3, 1, 2).float().div_(255.0)
    train_labels = torch.from_numpy(y_train).long()
    test_labels = torch.from_numpy(y_test).long()
    conv_layers = max(1, min(4, int(params["conv_layers"])))
    filters = max(4, int(params["filters"]))
    layers = []
    channels = train_images.shape[1]
    for layer in range(conv_layers):
        output_channels = min(128, filters * (2 ** layer))
        layers.extend([
            nn.Conv2d(channels, output_channels, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ])
        channels = output_channels
    layers.extend([
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(float(params["dropout"])),
        nn.Linear(channels, 10),
    ])
    model = nn.Sequential(*layers)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    loss_function = nn.CrossEntropyLoss()
    batch_size = max(1, int(params["batch_size"]))
    epochs = max(1, min(int(params["epochs"]), _SCALE_EPOCHS.get(size, 6)))
    for _epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_images))
        for start in range(0, len(train_images), batch_size):
            indices = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_function(model(train_images[indices]), train_labels[indices])
            loss.backward()
            optimizer.step()
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(test_images), 256):
            predictions = model(test_images[start:start + 256]).argmax(dim=1)
            correct += int((predictions == test_labels[start:start + 256]).sum().item())
    return 1.0 - correct / max(1, len(test_images))


def _conv_features(images: np.ndarray, conv_layers: int, filters: int, rng: np.random.Generator) -> np.ndarray:
    values = images.astype(np.float32) / 255.0
    for layer in range(max(1, conv_layers)):
        count = max(4, filters * (2 ** layer))
        height, width, channels = values.shape[1], values.shape[2], values.shape[3]
        kernel = rng.normal(0.0, 0.12, size=(3, 3, channels, count)).astype(np.float32)
        padded = np.pad(values, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
        output = np.zeros((len(values), height, width, count), dtype=np.float32)
        for ky in range(3):
            for kx in range(3):
                output += padded[:, ky:ky + height, kx:kx + width, :] @ kernel[ky, kx]
        values = np.maximum(output, 0.0)[:, ::2, ::2, :]
    return values.reshape(len(values), -1)


def _numpy_cnn_loss(dataset: str, params: Dict[str, Any], size: str, seed: int) -> float:
    x_train, y_train, x_test, y_test = real_image_data(dataset, size, seed)
    rng = np.random.default_rng(seed)
    combined = np.concatenate([x_train, x_test], axis=0)
    features = _conv_features(
        combined,
        int(params["conv_layers"]),
        int(params["filters"]),
        rng,
    )
    mean = features.mean(axis=0, keepdims=True)
    deviation = features.std(axis=0, keepdims=True) + 1e-6
    features = (features - mean) / deviation
    train_features = features[:len(x_train)]
    test_features = features[len(x_train):]
    weights = np.zeros((train_features.shape[1], 10), dtype=np.float32)
    bias = np.zeros(10, dtype=np.float32)
    learning_rate = float(params["learning_rate"])
    weight_decay = float(params["weight_decay"])
    batch_size = max(1, int(params["batch_size"]))
    epochs = max(1, min(int(params["epochs"]), _SCALE_EPOCHS.get(size, 6)))
    for _epoch in range(epochs):
        order = rng.permutation(len(train_features))
        for start in range(0, len(train_features), batch_size):
            indices = order[start:start + batch_size]
            batch = train_features[indices]
            labels = y_train[indices]
            logits = batch @ weights + bias
            logits -= logits.max(axis=1, keepdims=True)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            probabilities[np.arange(len(labels)), labels] -= 1.0
            probabilities /= len(labels)
            weights -= learning_rate * (batch.T @ probabilities + weight_decay * weights)
            bias -= learning_rate * probabilities.sum(axis=0)
    logits = test_features @ weights + bias
    predictions = logits.argmax(axis=1)
    return 1.0 - float((predictions == y_test).sum()) / max(1, len(y_test))


def evaluate_real_image(dataset: str, params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    if importlib.util.find_spec("torch") is None:
        return {"loss": _numpy_cnn_loss(dataset, params, size, seed)}
    return {"loss": _torch_cnn_loss(dataset, params, size, seed)}
