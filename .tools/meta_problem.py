#!/usr/bin/env python3
"""Small synthetic problem families for multi-run and AUTO experiments.

Every family prints one or more ``NAME: value`` result lines. The families are
cheap enough for laptops and CI at the ``tiny`` and ``small`` sizes. Larger
sizes are opt-in and are meant for GPU or Slurm runs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pickle
import shutil
import sys
import tarfile
import urllib.request
from typing import Any, Callable, Dict, Sequence, Tuple

import importlib.util

import numpy as np

try:
    from meta_real_datasets import evaluate_real_image
except Exception:
    _real_dataset_spec = importlib.util.spec_from_file_location(
        "meta_real_datasets",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "meta_real_datasets.py"),
    )
    _real_dataset_module = importlib.util.module_from_spec(_real_dataset_spec)
    _real_dataset_spec.loader.exec_module(_real_dataset_module)
    evaluate_real_image = _real_dataset_module.evaluate_real_image

SIZES = ("tiny", "small", "medium", "large", "hpc")


def _float(name: str, default: float, low: float, high: float, log: bool = False) -> Dict[str, Any]:
    return {"name": name, "type": "float", "default": default, "low": low, "high": high, "log": log}


def _int(name: str, default: int, low: int, high: int) -> Dict[str, Any]:
    return {"name": name, "type": "int", "default": default, "low": low, "high": high}


def _choice(name: str, default: str, values: Sequence[str]) -> Dict[str, Any]:
    return {"name": name, "type": "choice", "default": default, "values": list(values)}


def _families() -> Dict[str, Dict[str, Any]]:
    return {
        "math": {
            "title": "Simple math",
            "auto_groups": ["cheap_local", "smooth_low_dimensional"],
            "parameters": [_float("x", 0.0, -5.0, 5.0), _float("y", 0.0, -5.0, 5.0)],
            "evaluate": _eval_math,
        },
        "tabular": {
            "title": "Tabular regression",
            "auto_groups": ["cheap_local", "smooth_low_dimensional"],
            "parameters": [
                _float("learning_rate", 0.01, 0.00001, 1.0, True),
                _int("epochs", 20, 1, 200),
                _float("regularization", 0.01, 0.0, 1.0, True),
            ],
            "evaluate": _eval_tabular,
        },
        "neural_network": {
            "title": "Small neural network",
            "auto_groups": ["neural_network_training"],
            "parameters": [
                _int("hidden", 8, 1, 128),
                _float("learning_rate", 0.01, 0.00001, 1.0, True),
                _int("epochs", 20, 1, 200),
                _float("dropout", 0.0, 0.0, 0.9),
                _float("weight_decay", 0.0, 0.0, 0.1),
            ],
            "evaluate": _eval_neural_network,
        },
        "image_classification": {
            "title": "Small image classification",
            "auto_groups": ["neural_network_training"],
            "parameters": [
                _int("hidden", 8, 1, 128),
                _float("learning_rate", 0.01, 0.00001, 1.0, True),
                _int("epochs", 20, 1, 200),
                _float("dropout", 0.0, 0.0, 0.9),
                _float("weight_decay", 0.0, 0.0, 0.1),
            ],
            "evaluate": _eval_image_classification,
        },
        "mnist_cnn": {
            "title": "MNIST CNN classification",
            "auto_groups": ["neural_network_training", "real_image_classification"],
            "parameters": _real_cnn_parameters(),
            "evaluate": _eval_mnist_cnn,
        },
        "fashion_mnist_cnn": {
            "title": "Fashion-MNIST CNN classification",
            "auto_groups": ["neural_network_training", "real_image_classification"],
            "parameters": _real_cnn_parameters(),
            "evaluate": _eval_fashion_mnist_cnn,
        },
        "cifar10_cnn": {
            "title": "CIFAR-10 CNN classification",
            "auto_groups": ["neural_network_training", "real_image_classification", "expensive_hpc"],
            "parameters": _real_cnn_parameters(),
            "evaluate": _eval_cifar10_cnn,
        },
        "image_generation": {
            "title": "Small image generation",
            "auto_groups": ["neural_network_training"],
            "parameters": [
                _int("latent_dim", 8, 1, 64),
                _float("learning_rate", 0.01, 0.00001, 1.0, True),
                _int("steps", 20, 1, 200),
                _float("noise", 0.1, 0.0, 1.0),
            ],
            "evaluate": _eval_image_generation,
        },
        "llm": {
            "title": "Small language model surrogate",
            "auto_groups": ["llm_hyperparameters", "expensive_hpc"],
            "parameters": [
                _float("learning_rate", 0.0003, 0.000001, 0.1, True),
                _int("batch_size", 64, 1, 512),
                _int("warmup", 100, 0, 5000),
                _float("dropout", 0.1, 0.0, 0.9),
                _float("weight_decay", 0.0, 0.0, 0.1),
                _int("seq_len", 128, 8, 4096),
                _int("layers", 4, 1, 48),
                _float("temperature", 0.8, 0.05, 2.0),
                _float("top_p", 0.9, 0.05, 1.0),
            ],
            "evaluate": _eval_llm,
        },
        "simulation_3d": {
            "title": "Lorenz time-series prediction",
            "auto_groups": ["simulation_3d", "expensive_hpc"],
            "parameters": [
                _int("hidden", 32, 4, 128),
                _float("learning_rate", 0.01, 0.00001, 1.0, True),
                _int("epochs", 10, 1, 100),
                _int("batch_size", 512, 32, 4096),
                _float("dropout", 0.0, 0.0, 0.8),
                _float("weight_decay", 0.0, 0.0, 0.01),
            ],
            "evaluate": _eval_simulation_3d,
        },
        "simulation_high_dim": {
            "title": "High dimensional simulation",
            "auto_groups": ["high_dimensional_simulation", "high_dimensional"],
            "parameters": [
                *[_float(f"x{index}", 0.0, -5.0, 5.0) for index in range(12)],
            ],
            "evaluate": _eval_simulation_high_dim,
        },
        "math_max": {
            "title": "Simple math maximization",
            "auto_groups": ["cheap_local", "smooth_low_dimensional"],
            "parameters": [_float("x", 0.0, -5.0, 5.0), _float("y", 0.0, -5.0, 5.0)],
            "evaluate": _eval_math_max,
        },
        "smooth_quadratic_5d": {
            "title": "Smooth quadratic 5D",
            "auto_groups": ["cheap_local", "smooth_low_dimensional"],
            "parameters": [_float(f"x{index}", 0.0, -5.0, 5.0) for index in range(5)],
            "evaluate": _eval_smooth_quadratic,
        },
        "smooth_quadratic_10d": {
            "title": "Smooth quadratic 10D",
            "auto_groups": ["cheap_local", "smooth_low_dimensional"],
            "parameters": [_float(f"x{index}", 0.0, -5.0, 5.0) for index in range(10)],
            "evaluate": _eval_smooth_quadratic,
        },
        "smooth_quadratic_20d": {
            "title": "Smooth quadratic 20D",
            "auto_groups": ["cheap_local", "smooth_low_dimensional", "high_dimensional"],
            "parameters": [_float(f"x{index}", 0.0, -5.0, 5.0) for index in range(20)],
            "evaluate": _eval_smooth_quadratic,
        },
        "multi_objective": {
            "title": "Two objective tradeoff",
            "auto_groups": ["multi_objective", "cheap_local"],
            "parameters": [_float("x", 0.0, -5.0, 5.0), _float("y", 0.0, -5.0, 5.0)],
            "evaluate": _eval_multi_objective,
        },
        "many_objective": {
            "title": "Three objective tradeoff",
            "auto_groups": ["many_objective", "multi_objective"],
            "parameters": [
                _float("x", 0.0, -5.0, 5.0),
                _float("y", 0.0, -5.0, 5.0),
                _float("z", 0.0, -5.0, 5.0),
            ],
            "evaluate": _eval_many_objective,
        },
        "noisy": {
            "title": "Noisy math",
            "auto_groups": ["noisy", "multi_modal"],
            "parameters": [_float("x", 0.0, -5.0, 5.0), _float("y", 0.0, -5.0, 5.0)],
            "evaluate": _eval_noisy,
        },
        "plateau": {
            "title": "Plateau math",
            "auto_groups": ["plateau_or_stagnation", "multi_modal"],
            "parameters": [_float("x", 0.0, -5.0, 5.0), _float("y", 0.0, -5.0, 5.0)],
            "evaluate": _eval_plateau,
        },
        "discrete": {
            "title": "Discrete configuration",
            "auto_groups": ["discrete_combinatorial"],
            "parameters": [
                _choice("backend", "cpu", ["cpu", "gpu", "tpu"]),
                _int("workers", 2, 1, 16),
                _choice("precision", "fp32", ["fp16", "bf16", "fp32", "fp64"]),
            ],
            "evaluate": _eval_discrete,
        },
        "text_classification": {
            "title": "Small text classification",
            "auto_groups": ["llm_hyperparameters", "neural_network_training"],
            "parameters": [
                _int("vocab_size", 128, 16, 4096),
                _int("embedding", 16, 4, 128),
                _float("learning_rate", 0.01, 0.00001, 1.0, True),
                _int("epochs", 20, 1, 200),
                _float("dropout", 0.0, 0.0, 0.9),
            ],
            "evaluate": _eval_text_classification,
        },
        "llm_finetuning": {
            "title": "LLM fine-tuning with adapters",
            "auto_groups": ["llm_hyperparameters", "neural_network_training"],
            "parameters": [
                _int("lora_rank", 8, 1, 128),
                _int("lora_alpha", 16, 1, 256),
                _float("lora_dropout", 0.05, 0.0, 0.9),
                _float("learning_rate", 0.0002, 0.000001, 0.1, True),
                _int("warmup_steps", 100, 0, 5000),
                _int("micro_batch_size", 8, 1, 128),
                _int("gradient_accumulation", 1, 1, 64),
                _int("sequence_length", 512, 64, 8192),
            ],
            "evaluate": _eval_llm_finetuning,
        },
        "llm_serving": {
            "title": "LLM serving throughput and latency",
            "auto_groups": ["llm_serving", "expensive_hpc", "discrete_combinatorial"],
            "parameters": [
                _int("max_batch_tokens", 4096, 128, 32768),
                _int("max_num_seqs", 32, 1, 512),
                _choice("kv_cache_dtype", "fp16", ["fp8", "fp16", "bf16", "fp32"]),
                _int("tensor_parallel", 1, 1, 8),
                _float("gpu_memory_utilization", 0.9, 0.5, 0.99),
                _int("request_timeout", 60, 1, 600),
                _float("serving_latency_target", 0.2, 0.01, 5.0, True),
            ],
            "evaluate": _eval_llm_serving,
        },
        "retrieval_embedding": {
            "title": "Retrieval and embedding fine-tuning",
            "auto_groups": ["retrieval_embedding", "llm_hyperparameters", "neural_network_training"],
            "parameters": [
                _int("embedding_dim", 128, 16, 1024),
                _int("chunk_size", 256, 32, 2048),
                _int("chunk_overlap", 32, 0, 512),
                _int("top_k", 10, 1, 100),
                _int("rerank_depth", 50, 1, 500),
                _int("ann_ef", 64, 1, 512),
                _float("learning_rate", 0.0002, 0.000001, 0.1, True),
                _int("epochs", 10, 1, 100),
            ],
            "evaluate": _eval_retrieval_embedding,
        },
        "data_pipeline": {
            "title": "Input pipeline and data loading",
            "auto_groups": ["data_pipeline", "discrete_combinatorial", "cheap_local"],
            "parameters": [
                _int("workers", 4, 1, 64),
                _int("prefetch", 2, 1, 32),
                _int("batch_size", 32, 1, 1024),
                _int("shuffle_buffer", 1000, 0, 100000),
                _int("cache_size_mb", 256, 0, 8192),
                _choice("compression", "zstd", ["none", "gzip", "zstd", "lz4"]),
                _choice("partition", "hash", ["hash", "round_robin", "range"]),
            ],
            "evaluate": _eval_data_pipeline,
        },
        "reinforcement_learning": {
            "title": "Reinforcement-learning policy training",
            "auto_groups": ["reinforcement_learning", "neural_network_training"],
            "parameters": [
                _float("learning_rate", 0.0003, 0.000001, 0.1, True),
                _float("gamma", 0.99, 0.8, 0.9999),
                _float("gae_lambda", 0.95, 0.0, 1.0),
                _float("clip_range", 0.2, 0.01, 1.0),
                _float("entropy_coef", 0.01, 0.0, 1.0),
                _int("rollout_steps", 2048, 64, 8192),
                _int("epochs", 10, 1, 50),
                _int("batch_size", 64, 8, 1024),
            ],
            "evaluate": _eval_reinforcement_learning,
        },
        "speech_recognition": {
            "title": "Speech recognition acoustic model",
            "auto_groups": ["speech_audio", "neural_network_training"],
            "parameters": [
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 10, 1, 100),
                _int("batch_size", 16, 1, 128),
                _int("mel_bins", 80, 20, 256),
                _int("hidden", 256, 32, 1024),
                _float("dropout", 0.1, 0.0, 0.8),
                _int("sample_rate", 16000, 8000, 48000),
            ],
            "evaluate": _eval_speech_recognition,
        },
        "graph_learning": {
            "title": "Graph neural network training",
            "auto_groups": ["graph_learning", "neural_network_training"],
            "parameters": [
                _int("hidden", 64, 8, 512),
                _int("layers", 3, 1, 16),
                _float("dropout", 0.1, 0.0, 0.8),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _int("neighbors", 10, 1, 100),
                _choice("aggregation", "mean", ["mean", "sum", "max", "attention"]),
            ],
            "evaluate": _eval_graph_learning,
        },
        "model_summary": {
            "title": "Model compression tradeoff",
            "auto_groups": ["discrete_combinatorial", "cheap_local"],
            "parameters": [
                _choice("precision", "fp32", ["fp16", "bf16", "fp32", "fp64"]),
                _float("pruning", 0.0, 0.0, 0.95),
                _float("distillation", 0.0, 0.0, 1.0),
                _int("layers", 8, 1, 64),
            ],
            "evaluate": _eval_model_summary,
        },
        "yolo_detection": {
            "title": "YOLO object detection",
            "auto_groups": ["neural_network_training", "expensive_hpc"],
            "parameters": [
                _float("learning_rate", 0.001, 0.00001, 0.1, True),
                _int("epochs", 10, 1, 50),
                _int("batch_size", 8, 1, 32),
                _int("imgsz", 320, 64, 640),
                _float("weight_decay", 0.0, 0.0, 0.01),
                _float("mosaic", 0.5, 0.0, 1.0),
            ],
            "evaluate": _eval_yolo_detection,
        },
    }


def _scale(size: str) -> Dict[str, int]:
    if size == "tiny":
        return {"rows": 48, "epochs": 8, "steps": 4, "resolution": 4, "samples": 48}
    if size == "small":
        return {"rows": 128, "epochs": 20, "steps": 8, "resolution": 6, "samples": 96}
    if size == "medium":
        return {"rows": 512, "epochs": 50, "steps": 16, "resolution": 10, "samples": 256}
    if size == "large":
        return {"rows": 1024, "epochs": 75, "steps": 24, "resolution": 13, "samples": 384}
    return {"rows": 2048, "epochs": 100, "steps": 32, "resolution": 16, "samples": 512}


def _dataset(seed: int, rows: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 4))
    y = 0.8 * x[:, 0] - 0.4 * x[:, 1] + 0.2 * x[:, 2] * x[:, 3] + rng.normal(scale=0.02, size=rows)
    return x, y


def _train_mlp(x: np.ndarray, y: np.ndarray, params: Dict[str, Any], size: str, seed: int) -> float:
    scale = _scale(size)
    hidden = max(1, int(params["hidden"]))
    epochs = max(1, int(params["epochs"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    dropout = max(0.0, min(0.95, float(params["dropout"])))
    weight_decay = max(0.0, float(params["weight_decay"]))
    rng = np.random.default_rng(seed)
    w1 = rng.normal(scale=0.5, size=(x.shape[1], hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(scale=0.5, size=(hidden, 1))
    b2 = np.zeros(1)
    loss = 1.0
    for _ in range(min(epochs, scale["epochs"])):
        hidden_out = np.tanh(x @ w1 + b1)
        if dropout > 0.0:
            mask = (rng.random(hidden_out.shape) > dropout).astype(float)
            hidden_out = hidden_out * mask / max(1e-9, 1.0 - dropout)
        prediction = (hidden_out @ w2 + b2).reshape(-1)
        error = prediction - y
        loss = float(np.mean(error ** 2))
        gradient = (error / max(1, len(y))).reshape(-1, 1)
        grad_w2 = hidden_out.T @ gradient + weight_decay * w2
        grad_b2 = np.sum(gradient, axis=0)
        grad_hidden = gradient @ w2.T * (1.0 - hidden_out ** 2)
        grad_w1 = x.T @ grad_hidden + weight_decay * w1
        grad_b1 = np.sum(grad_hidden, axis=0)
        w1 -= learning_rate * grad_w1
        b1 -= learning_rate * grad_b1
        w2 -= learning_rate * grad_w2
        b2 -= learning_rate * grad_b2
    return loss


def _eval_math(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    x = float(params["x"])
    y = float(params["y"])
    return {"loss": (x - 1.0) ** 2 + (y + 2.0) ** 2 + 0.1 * math.sin(3.0 * x) * math.cos(3.0 * y)}


def _eval_tabular(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    scale = _scale(size)
    x, y = _dataset(seed, scale["rows"])
    ridge = float(params["regularization"])
    epochs = min(int(params["epochs"]), scale["epochs"])
    learning_rate = max(1e-12, float(params["learning_rate"]))
    weights = np.zeros(x.shape[1])
    loss = 1.0
    for _ in range(max(1, epochs)):
        prediction = x @ weights
        error = prediction - y
        loss = float(np.mean(error ** 2) + ridge * float(np.sum(weights ** 2)))
        weights -= learning_rate * (x.T @ error / max(1, len(y)) + ridge * weights)
    return {"loss": loss}


def _eval_neural_network(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    scale = _scale(size)
    x, y = _dataset(seed, scale["rows"])
    return {"loss": _train_mlp(x, y, params, size, seed)}


def _eval_image_classification(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    scale = _scale(size)
    rng = np.random.default_rng(seed)
    images = rng.normal(size=(scale["samples"], 8, 8))
    labels = (images[:, :, :4].sum(axis=(1, 2)) > images[:, :, 4:].sum(axis=(1, 2))).astype(float)
    x = images.reshape(scale["samples"], 64) / 8.0
    return {"loss": _train_mlp(x, labels, params, size, seed)}


def _real_cnn_parameters() -> list[Dict[str, Any]]:
    return [
        _int("conv_layers", 2, 1, 4),
        _int("filters", 16, 4, 128),
        _float("learning_rate", 0.001, 0.00001, 0.1, True),
        _int("epochs", 4, 1, 30),
        _int("batch_size", 32, 8, 256),
        _float("dropout", 0.1, 0.0, 0.8),
        _float("weight_decay", 0.0, 0.0, 0.01),
    ]


def _eval_real_image_cnn(dataset: str, params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    if os.environ.get("OMNIOPT_DATASET_MODE", "real").lower() == "synthetic":
        synthetic_params = {
            "hidden": max(1, int(params["filters"])),
            "learning_rate": params["learning_rate"],
            "epochs": params["epochs"],
            "dropout": params["dropout"],
            "weight_decay": params["weight_decay"],
        }
        return _eval_image_classification(synthetic_params, size, seed)
    try:
        return evaluate_real_image(dataset, params, size, seed)
    except Exception as error:
        print(
            f"warning: real dataset {dataset!r} unavailable ({error}); using the synthetic image fallback",
            file=sys.stderr,
        )
        synthetic_params = {
            "hidden": max(1, int(params["filters"])),
            "learning_rate": params["learning_rate"],
            "epochs": params["epochs"],
            "dropout": params["dropout"],
            "weight_decay": params["weight_decay"],
        }
        return _eval_image_classification(synthetic_params, size, seed)


def _eval_mnist_cnn(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    return _eval_real_image_cnn("mnist", params, size, seed)


def _eval_fashion_mnist_cnn(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    return _eval_real_image_cnn("fashion_mnist", params, size, seed)


def _eval_cifar10_cnn(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    return _eval_real_image_cnn("cifar10", params, size, seed)


def _eval_image_generation(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    scale = _scale(size)
    rng = np.random.default_rng(seed)
    latent_dim = max(1, int(params["latent_dim"]))
    steps = min(max(1, int(params["steps"])), scale["steps"] * 4)
    learning_rate = max(1e-12, float(params["learning_rate"]))
    noise = max(0.0, float(params["noise"]))
    target = rng.normal(size=(scale["samples"], 16))
    latent = rng.normal(size=(scale["samples"], latent_dim))
    decoder = rng.normal(scale=0.1, size=(latent_dim, 16))
    loss = 1.0
    for _ in range(steps):
        prediction = latent @ decoder
        error = prediction - target
        loss = float(np.mean(error ** 2) + noise * float(np.mean(latent ** 2)))
        decoder -= learning_rate * (latent.T @ error / max(1, len(target)) + noise * decoder)
    return {"loss": loss}


def _eval_llm(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    learning_rate = max(1e-12, float(params["learning_rate"]))
    batch_size = max(1.0, float(params["batch_size"]))
    warmup = max(0.0, float(params["warmup"]))
    dropout = max(0.0, float(params["dropout"]))
    weight_decay = max(0.0, float(params["weight_decay"]))
    seq_len = max(8.0, float(params["seq_len"]))
    layers = max(1.0, float(params["layers"]))
    temperature = max(0.05, float(params["temperature"]))
    top_p = max(0.05, min(1.0, float(params["top_p"])))
    lr_gap = math.log10(learning_rate) - math.log10(3e-4)
    batch_gap = math.log10(batch_size) - math.log10(64.0)
    loss = 2.55
    loss += 0.18 * lr_gap ** 2
    loss += 0.05 * batch_gap ** 2
    loss += 0.02 * (warmup / (warmup + 200.0))
    loss += 0.35 * dropout
    loss += 8.0 * weight_decay
    loss += 0.00008 * seq_len
    loss -= 0.045 * math.log(layers + 1.0)
    loss += 0.15 * (temperature - 0.8) ** 2
    loss += 0.08 * (1.0 - top_p) ** 2
    return {"loss": loss}


_LORENZ_TRAIN_POINTS = 100_000
_LORENZ_BURN_IN = 1_000
_LORENZ_SERIES_CACHE: Dict[str, np.ndarray] = {}
_LORENZ_DATA_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _lorenz_trajectory(sigma: float, rho: float, beta: float, state: Sequence[float], steps: int, dt: float = 0.01) -> np.ndarray:
    trajectory = np.zeros((steps + 1, 3), dtype=float)
    trajectory[0] = np.asarray(state, dtype=float)
    current = trajectory[0].copy()

    def derivative(point: np.ndarray) -> np.ndarray:
        x, y, z = point
        return np.asarray([sigma * (y - x), x * (rho - z) - y, x * y - beta * z], dtype=float)

    for index in range(steps):
        k1 = derivative(current)
        k2 = derivative(current + 0.5 * dt * k1)
        k3 = derivative(current + 0.5 * dt * k2)
        k4 = derivative(current + dt * k3)
        current = current + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        trajectory[index + 1] = current
    return trajectory


def _lorenz_series(steps: int) -> np.ndarray:
    key = str(steps)
    if key not in _LORENZ_SERIES_CACHE:
        _LORENZ_SERIES_CACHE[key] = _lorenz_trajectory(10.0, 28.0, 8.0 / 3.0, [1.0, 1.0, 1.0], steps)
    return _LORENZ_SERIES_CACHE[key]


def _lorenz_training_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = "train"
    if key in _LORENZ_DATA_CACHE:
        return _LORENZ_DATA_CACHE[key]
    total = _LORENZ_BURN_IN + _LORENZ_TRAIN_POINTS + 1
    series = _lorenz_series(total)[_LORENZ_BURN_IN:total]
    mean = series.mean(axis=0)
    std = series.std(axis=0) + 1e-9
    normalized = (series - mean) / std
    inputs = normalized[:-1].astype(np.float32)
    targets = normalized[1:].astype(np.float32)
    split = int(len(inputs) * 0.8)
    _LORENZ_DATA_CACHE[key] = (inputs[:split], targets[:split], inputs[split:], targets[split:])
    return _LORENZ_DATA_CACHE[key]


def _train_lorenz_predictor(params: Dict[str, Any], size: str, seed: int) -> float:
    x_train, y_train, x_test, y_test = _lorenz_training_data()
    hidden = min(max(4, int(params["hidden"])), 256)
    epochs = min(max(1, int(params["epochs"])), int(_scale(size)["epochs"]))
    learning_rate = max(1e-8, float(params["learning_rate"]))
    batch_size = min(max(16, int(params["batch_size"])), len(x_train))
    dropout = max(0.0, min(0.9, float(params["dropout"])))
    weight_decay = max(0.0, float(params["weight_decay"]))
    rng = np.random.default_rng(seed)
    w1 = rng.normal(scale=0.25, size=(x_train.shape[1], hidden)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = rng.normal(scale=0.25, size=(hidden, y_train.shape[1])).astype(np.float32)
    b2 = np.zeros(y_train.shape[1], dtype=np.float32)
    vw1 = np.zeros_like(w1)
    vb1 = np.zeros_like(b1)
    vw2 = np.zeros_like(w2)
    vb2 = np.zeros_like(b2)
    momentum = 0.9
    loss = 1e6
    for _ in range(epochs):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch_x = x_train[indices]
            batch_y = y_train[indices]
            hidden_out = np.tanh(batch_x @ w1 + b1)
            if dropout > 0.0:
                mask = (rng.random(hidden_out.shape) > dropout).astype(np.float32)
                hidden_out = hidden_out * mask / max(1e-9, 1.0 - dropout)
            prediction = hidden_out @ w2 + b2
            error = prediction - batch_y
            gradient = (2.0 * error / max(1, len(batch_y))).astype(np.float32)
            grad_w2 = hidden_out.T @ gradient + weight_decay * w2
            grad_b2 = np.sum(gradient, axis=0)
            grad_hidden = (gradient @ w2.T) * (1.0 - hidden_out ** 2)
            grad_w1 = batch_x.T @ grad_hidden + weight_decay * w1
            grad_b1 = np.sum(grad_hidden, axis=0)
            vw1 = momentum * vw1 - learning_rate * grad_w1
            vb1 = momentum * vb1 - learning_rate * grad_b1
            vw2 = momentum * vw2 - learning_rate * grad_w2
            vb2 = momentum * vb2 - learning_rate * grad_b2
            w1 += vw1
            b1 += vb1
            w2 += vw2
            b2 += vb2
        test_prediction = np.tanh(x_test @ w1 + b1) @ w2 + b2
        loss = float(np.mean((test_prediction - y_test) ** 2))
        if not np.isfinite(loss):
            return 1e6
    return loss


def _eval_simulation_3d(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    return {"loss": _train_lorenz_predictor(params, size, seed)}


def _eval_simulation_high_dim(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    active = (0, 3, 7, 11)
    loss = sum(float(params.get(f"x{index}", 0.0)) ** 2 for index in active)
    loss += 0.5 * float(params.get("x0", 0.0)) * float(params.get("x3", 0.0))
    return {"loss": loss}


def _eval_math_max(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    loss = _eval_math(params, size, seed)["loss"]
    return {"reward": -loss}


def _eval_smooth_quadratic(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    indices = sorted(int(name[1:]) for name in params if name.startswith("x") and name[1:].isdigit())
    loss = 0.0
    for position, index in enumerate(indices):
        target = 0.6 * math.sin(0.7 * (position + 1))
        weight = 1.0 + 0.25 * position
        value = float(params[f"x{index}"])
        loss += weight * (value - target) ** 2
        loss += 0.01 * (math.cos(0.8 * value) - 1.0)
    return {"loss": loss}


def _eval_multi_objective(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    x = float(params["x"])
    y = float(params["y"])
    loss = (x - 1.0) ** 2 + (y + 2.0) ** 2
    distance = abs(x + y)
    balance = abs(x - 1.0) + abs(y + 2.0)
    return {"loss": loss, "distance": distance, "balance": balance}


def _eval_many_objective(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    x = float(params["x"])
    y = float(params["y"])
    z = float(params["z"])
    return {
        "loss": (x - 1.0) ** 2 + (y + 2.0) ** 2 + (z - 0.5) ** 2,
        "distance": abs(x + y + z),
        "balance": abs(x - 1.0) + abs(y + 2.0) + abs(z - 0.5),
    }


def _eval_noisy(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    noise = float(rng.normal(scale=0.35))
    loss = _eval_math(params, size, seed)["loss"] + noise
    return {"loss": loss}


def _eval_plateau(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    x = float(params["x"])
    y = float(params["y"])
    loss = math.floor(abs(x - 1.0) * 2.0) + math.floor(abs(y + 2.0) * 2.0)
    return {"loss": float(loss)}


def _eval_discrete(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    backend_cost = {"cpu": 0.0, "gpu": 0.6, "tpu": 1.2}[str(params["backend"])]
    precision_cost = {"fp64": 0.8, "fp32": 0.1, "bf16": 0.05, "fp16": 0.0}[str(params["precision"])]
    workers = int(params["workers"])
    loss = backend_cost + precision_cost + abs(math.log2(workers) - 2.0) * 0.2
    return {"loss": loss}


def _eval_text_classification(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    scale = _scale(size)
    rng = np.random.default_rng(seed)
    vocab_size = max(4, int(params["vocab_size"]))
    embedding = max(1, int(params["embedding"]))
    tokens = rng.integers(0, vocab_size, size=(scale["samples"], 12))
    labels = (tokens[:, :6].sum(axis=1) > tokens[:, 6:].sum(axis=1)).astype(float)
    table = rng.normal(scale=0.2, size=(vocab_size, embedding))
    features = np.zeros((scale["samples"], embedding))
    for row in range(scale["samples"]):
        features[row] = table[tokens[row]].mean(axis=0)
    mlp_params = {
        "hidden": max(2, embedding * 2),
        "learning_rate": params["learning_rate"],
        "epochs": params["epochs"],
        "dropout": params["dropout"],
        "weight_decay": 0.0,
    }
    loss = _train_mlp(features, labels, mlp_params, size, seed)
    loss += 0.00002 * vocab_size + 0.0005 * embedding
    return {"loss": loss}


def _choice_index(value: Any, choices: Sequence[str]) -> int:
    text = str(value)
    return list(choices).index(text) if text in choices else 0


def _eval_llm_finetuning(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    lr = max(1e-12, float(params["learning_rate"]))
    rank = max(1.0, float(params["lora_rank"]))
    alpha = max(1.0, float(params["lora_alpha"]))
    dropout = max(0.0, float(params["lora_dropout"]))
    warmup = max(0.0, float(params["warmup_steps"]))
    micro_batch = max(1.0, float(params["micro_batch_size"]))
    accumulation = max(1.0, float(params["gradient_accumulation"]))
    sequence = max(64.0, float(params["sequence_length"]))
    lr_gap = math.log10(lr) - math.log10(2e-4)
    rank_gap = math.log2(rank / 8.0)
    effective_batch = micro_batch * accumulation
    loss = (
        2.10
        + 0.20 * lr_gap ** 2
        + 0.025 * rank_gap ** 2
        + 0.25 * dropout
        + 0.30 * alpha / (alpha + rank)
        + 0.02 * (warmup / (warmup + 100.0))
        + 0.01 * abs(math.log2(effective_batch / 8.0))
        + 0.00005 * max(0.0, sequence - 512.0)
    )
    return {"loss": loss}


def _eval_llm_serving(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    batch_tokens = max(1.0, float(params["max_batch_tokens"]))
    sequences = max(1.0, float(params["max_num_seqs"]))
    cache_index = _choice_index(params["kv_cache_dtype"], ["fp8", "fp16", "bf16", "fp32"])
    parallel = max(1.0, float(params["tensor_parallel"]))
    memory = min(0.99, max(0.5, float(params["gpu_memory_utilization"])))
    timeout = max(1.0, float(params["request_timeout"]))
    target = max(0.01, float(params["serving_latency_target"]))
    cache_gain = [0.75, 0.85, 0.90, 0.98][cache_index]
    latency = (
        0.000010 * batch_tokens
        + 0.0015 * sequences
        + 0.08 / memory
        + 0.02 * parallel
        + 0.05 * (1.0 - cache_gain)
        + 0.0002 * min(timeout, 120.0)
    )
    throughput_gap = max(0.0, target - 1.0 / max(1e-6, latency))
    return {"loss": latency + 2.5 * throughput_gap ** 2}


def _eval_retrieval_embedding(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    dim = max(16.0, float(params["embedding_dim"]))
    chunk = max(32.0, float(params["chunk_size"]))
    overlap = max(0.0, float(params["chunk_overlap"]))
    top_k = max(1.0, float(params["top_k"]))
    rerank = max(1.0, float(params["rerank_depth"]))
    ann_ef = max(1.0, float(params["ann_ef"]))
    lr = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    dim_gain = 1.0 - math.exp(-dim / 256.0)
    chunk_gain = 1.0 - math.exp(-chunk / 512.0)
    overlap_penalty = min(0.25, overlap / max(1.0, chunk))
    recall = 0.55 + 0.18 * dim_gain + 0.12 * chunk_gain - 0.20 * overlap_penalty
    recall *= 1.0 - math.exp(-(top_k + rerank) / 80.0)
    recall *= 0.85 + 0.15 * (1.0 - math.exp(-ann_ef / 128.0))
    recall *= 1.0 - min(0.25, abs(math.log10(lr) - math.log10(2e-4)) * 0.12)
    recall *= 1.0 - 0.08 / math.sqrt(epochs)
    return {"loss": 1.0 - max(0.0, min(1.0, recall))}


def _eval_data_pipeline(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    workers = max(1.0, float(params["workers"]))
    prefetch = max(1.0, float(params["prefetch"]))
    batch = max(1.0, float(params["batch_size"]))
    shuffle = max(0.0, float(params["shuffle_buffer"]))
    cache = max(0.0, float(params["cache_size_mb"]))
    compression = _choice_index(params["compression"], ["none", "gzip", "zstd", "lz4"])
    partition = _choice_index(params["partition"], ["hash", "round_robin", "range"])
    compression_factor = [1.0, 1.35, 1.20, 1.10][compression]
    partition_penalty = [0.0, 0.05, 0.10][partition]
    seconds = (
        12.0 / (workers * (1.0 + prefetch * 0.15))
        + 0.0015 * batch
        + 0.00001 * shuffle
        - 0.00020 * min(cache, 4096.0)
    )
    seconds *= compression_factor
    seconds += partition_penalty
    return {"loss": max(0.001, seconds)}


def _eval_reinforcement_learning(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    lr = max(1e-12, float(params["learning_rate"]))
    gamma = min(0.9999, max(0.8, float(params["gamma"])))
    gae = min(1.0, max(0.0, float(params["gae_lambda"])))
    clip = max(0.01, float(params["clip_range"]))
    entropy = max(0.0, float(params["entropy_coef"]))
    rollout = max(64.0, float(params["rollout_steps"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(8.0, float(params["batch_size"]))
    reward = (
        1.0
        - 0.8 * (1.0 - gamma)
        - 0.3 * (1.0 - gae)
        - 0.2 * abs(clip - 0.2)
        - 0.4 * abs(entropy - 0.01)
        + 0.08 * math.log2(rollout / 512.0)
        + 0.04 * math.log2(epochs + 1.0)
        + 0.03 * math.log2(batch / 32.0)
        - 0.25 * abs(math.log10(lr) - math.log10(3e-4))
    )
    return {"loss": -reward}


def _eval_speech_recognition(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    lr = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(1.0, float(params["batch_size"]))
    mel = max(20.0, float(params["mel_bins"]))
    hidden = max(32.0, float(params["hidden"]))
    dropout = max(0.0, float(params["dropout"]))
    rate = max(8000.0, float(params["sample_rate"]))
    wer = (
        0.48
        + 0.12 * (math.log10(lr) - math.log10(1e-3)) ** 2
        + 0.18 * (80.0 / mel)
        + 0.08 * (256.0 / hidden)
        + 0.12 * dropout
        + 0.06 * (1.0 / math.sqrt(epochs))
        + 0.04 * abs(math.log2(rate / 16000.0))
        + 0.02 * (1.0 / math.sqrt(batch))
    )
    return {"loss": wer}


def _eval_graph_learning(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    hidden = max(8.0, float(params["hidden"]))
    layers = max(1.0, float(params["layers"]))
    dropout = max(0.0, float(params["dropout"]))
    lr = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    neighbors = max(1.0, float(params["neighbors"]))
    aggregation = _choice_index(params["aggregation"], ["mean", "sum", "max", "attention"])
    aggregation_gain = [0.0, 0.02, 0.03, 0.08][aggregation]
    loss = (
        0.85
        - 0.12 * math.log2(hidden / 32.0)
        - 0.05 * math.log2(layers + 1.0)
        + 0.20 * dropout
        + 0.10 * abs(math.log10(lr) - math.log10(1e-3))
        - 0.06 * math.log2(neighbors / 5.0)
        - aggregation_gain
        + 0.08 / math.sqrt(epochs)
    )
    return {"loss": max(0.01, loss)}


def _eval_model_summary(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    precision_bits = {"fp16": 16.0, "bf16": 16.0, "fp32": 32.0, "fp64": 64.0}[str(params["precision"])]
    pruning = max(0.0, min(0.95, float(params["pruning"])))
    distillation = max(0.0, min(1.0, float(params["distillation"])))
    layers = max(1, int(params["layers"]))
    size_ratio = (1.0 - pruning) * (precision_bits / 32.0) * (layers / 8.0)
    accuracy_penalty = 1.0 - math.exp(-2.0 * distillation)
    accuracy_penalty += 0.55 * pruning ** 1.5
    accuracy_penalty += 0.08 * max(0.0, math.log2(max(1.0, layers / 8.0)))
    return {"loss": 0.7 * size_ratio + 0.8 * accuracy_penalty}


def _convert(spec: Dict[str, Any], raw: str) -> Any:
    kind = str(spec["type"])
    if kind == "int":
        return int(float(raw))
    if kind == "float":
        return float(raw)
    return str(raw)


def _parse_overrides(specs: Sequence[Dict[str, Any]], tokens: Sequence[str]) -> Dict[str, Any]:
    values = {str(spec["name"]): spec["default"] for spec in specs}
    by_name = {str(spec["name"]): spec for spec in specs}
    index = 0
    while index < len(tokens):
        token = str(tokens[index])
        if not token.startswith("--"):
            raise ValueError(f"Unexpected argument: {token}")
        name_value = token[2:]
        if "=" in name_value:
            name, raw = name_value.split("=", 1)
        else:
            if index + 1 >= len(tokens):
                raise ValueError(f"Missing value for {token}")
            name = name_value
            raw = str(tokens[index + 1])
            index += 1
        if name not in by_name:
            raise ValueError(f"Unknown parameter: --{name}")
        values[name] = _convert(by_name[name], raw)
        index += 1
    return values


def _yolo_surrogate_loss(params: Dict[str, Any]) -> float:
    learning_rate = max(1e-8, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch_size = max(1.0, float(params["batch_size"]))
    image_size = max(64.0, float(params["imgsz"]))
    weight_decay = max(0.0, float(params["weight_decay"]))
    mosaic = max(0.0, min(1.0, float(params["mosaic"])))
    lr_gap = math.log10(learning_rate) - math.log10(0.003)
    batch_gap = (batch_size - 8.0) / 8.0
    image_gap = (image_size - 320.0) / 320.0
    loss = (
        1.15
        + 0.12 * lr_gap ** 2
        + 0.75 / epochs
        + 0.025 * batch_gap ** 2
        + 0.09 * image_gap ** 2
        + 0.45 * weight_decay
        + 0.05 * (mosaic - 0.55) ** 2
    )
    return float(max(0.0, loss))


def _yolo_cache_root() -> str:
    root = os.environ.get("OMNIOPT_YOLO_CACHE")
    if root:
        return root
    return os.path.join(os.path.expanduser("~"), ".cache", "omniopt_yolo")


def _yolo_dataset(size: str, seed: int) -> str:
    from PIL import Image, ImageDraw

    dataset_dir = os.path.join(_yolo_cache_root(), f"shapes_{size}_{seed}")
    train_images = os.path.join(dataset_dir, "images", "train")
    train_labels = os.path.join(dataset_dir, "labels", "train")
    val_images = os.path.join(dataset_dir, "images", "val")
    val_labels = os.path.join(dataset_dir, "labels", "val")
    for folder in (train_images, train_labels, val_images, val_labels):
        os.makedirs(folder, exist_ok=True)
    data_yaml = os.path.join(dataset_dir, "data.yaml")
    if os.path.exists(data_yaml) and os.listdir(train_images):
        return data_yaml
    counts = {"tiny": 8, "small": 16, "medium": 24, "large": 32, "hpc": 48}
    train_count = counts.get(size, 8)
    val_count = max(2, train_count // 4)
    rng = np.random.default_rng(seed + 1701)
    colors = [(239, 68, 68), (34, 197, 94), (59, 130, 246)]
    classes = ["circle", "square", "triangle"]

    def draw_sample(path: str, label_path: str) -> None:
        canvas = Image.new("RGB", (320, 320), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        lines = []
        for _ in range(int(rng.integers(1, 4))):
            cls = int(rng.integers(0, len(classes)))
            width = int(rng.integers(48, 128))
            height = int(rng.integers(48, 128))
            x0 = int(rng.integers(4, 320 - width - 4))
            y0 = int(rng.integers(4, 320 - height - 4))
            x1 = x0 + width
            y1 = y0 + height
            color = colors[cls]
            if cls == 0:
                draw.ellipse((x0, y0, x1, y1), fill=color, outline=(15, 23, 42), width=3)
            elif cls == 1:
                draw.rectangle((x0, y0, x1, y1), fill=color, outline=(15, 23, 42), width=3)
            else:
                draw.polygon([((x0 + x1) // 2, y0), (x1, y1), (x0, y1)], fill=color, outline=(15, 23, 42))
            center_x = (x0 + x1) / 2.0 / 320.0
            center_y = (y0 + y1) / 2.0 / 320.0
            box_width = (x1 - x0) / 320.0
            box_height = (y1 - y0) / 320.0
            lines.append(f"{cls} {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}")
        canvas.save(path, format="JPEG", quality=92)
        with open(label_path, mode="w", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + ("\n" if lines else ""))

    for index in range(train_count):
        draw_sample(
            os.path.join(train_images, f"train_{index:04d}.jpg"),
            os.path.join(train_labels, f"train_{index:04d}.txt"),
        )
    for index in range(val_count):
        draw_sample(
            os.path.join(val_images, f"val_{index:04d}.jpg"),
            os.path.join(val_labels, f"val_{index:04d}.txt"),
        )
    with open(data_yaml, mode="w", encoding="utf-8") as stream:
        stream.write(f"path: {dataset_dir}\n")
        stream.write("train: images/train\n")
        stream.write("val: images/val\n")
        stream.write("names:\n")
        for index, name in enumerate(classes):
            stream.write(f"  {index}: {name}\n")
    return data_yaml


def _yolo_real_training(params: Dict[str, Any], size: str, seed: int) -> float:
    from ultralytics import YOLO
    import torch

    data_yaml = _yolo_dataset(size, seed)
    model_name = os.environ.get("OMNIOPT_YOLO_MODEL", "yolov8n.yaml")
    model = YOLO(model_name)
    device = os.environ.get("OMNIOPT_YOLO_DEVICE")
    if not device:
        device = "0" if torch.cuda.is_available() else "cpu"
    project = os.path.join(_yolo_cache_root(), "runs", f"{size}_{seed}")
    model.train(
        data=data_yaml,
        epochs=max(1, int(params["epochs"])),
        imgsz=max(64, int(params["imgsz"])),
        batch=max(1, int(params["batch_size"])),
        lr0=max(1e-8, float(params["learning_rate"])),
        weight_decay=max(0.0, float(params["weight_decay"])),
        mosaic=max(0.0, min(1.0, float(params["mosaic"]))),
        seed=seed,
        device=device,
        workers=0,
        project=project,
        name=f"train_{os.getpid()}",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    metrics = model.val(
        data=data_yaml,
        imgsz=max(64, int(params["imgsz"])),
        batch=max(1, int(params["batch_size"])),
        device=device,
        plots=False,
        verbose=False,
    )
    box = getattr(metrics, "box", None)
    map50 = float(getattr(box, "map50", 0.0) or 0.0)
    return float(max(0.0, 1.0 - map50))


def _eval_yolo_detection(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    mode = os.environ.get("OMNIOPT_YOLO_MODE", "auto").strip().lower()
    if mode != "synthetic" and size in ("large", "hpc"):
        try:
            import torch  # noqa: F401
            import ultralytics  # noqa: F401
            if mode == "real" or torch.cuda.is_available():
                return {"loss": _yolo_real_training(params, size, seed)}
        except Exception as error:  # pragma: no cover - optional GPU path
            print(f"[meta-problem] yolo fallback: {error}", file=sys.stderr)
    return {"loss": _yolo_surrogate_loss(params)}


def _formula_examples() -> Dict[str, Dict[str, Any]]:
    return {
        "math": {
            "formula": r"\begin{aligned}\min_{x,y\in[-5,5]}\;&(x-1)^2+(y+2)^2+0.1\sin(3x)\cos(3y)\\\text{input: }&x,y\in\mathbb{R}\text{ (no dataset)}\end{aligned}",
            "examples": [{"title": "Two continuous parameters", "kind": "text", "text": "x in [-5, 5], y in [-5, 5]"}],
        },
        "tabular": {
            "formula": r"\begin{aligned}\min_{w}\;&\frac{1}{n}\|Xw-y\|_2^2+\lambda\|w\|_2^2\\&\text{gradient descent: }\eta=\text{learning rate},\ \lambda=\text{regularization}\\\text{data: }&X\in\mathbb{R}^{n\times d},\ y\in\mathbb{R}^n\text{ synthetic tabular data}\end{aligned}",
            "examples": [{"title": "Ridge regression", "kind": "text", "text": "Features X, target y, regularization lambda."}],
        },
        "neural_network": {
            "formula": r"\begin{aligned}\min_{\theta=(W_1,b_1,W_2,b_2)}\;&\frac{1}{n}\sum_i(\mathrm{MLP}_\theta(x_i)-y_i)^2\\&\mathrm{MLP}(x)=\tanh(xW_1+b_1)W_2+b_2\\\text{data: }&x_i\in\mathbb{R}^4,\ y_i\in\mathbb{R}\text{ synthetic regression}\end{aligned}",
            "examples": [{"title": "Model summary", "kind": "model_summary", "text": "MLP: 4 -> hidden -> 1\nActivation: tanh\nLoss: MSE"}],
        },
        "image_classification": {
            "formula": r"\begin{aligned}\min_{\theta}\;&\frac{1}{n}\sum_i(\mathrm{MLP}_\theta(\mathrm{flatten}(I_i))-y_i)^2\\\text{data: }&I_i\in\mathbb{R}^{8\times8},\ y_i\in\{0,1\}\text{ synthetic image patches}\\\text{real option: }&\text{MNIST / Fashion-MNIST / CIFAR-10}\end{aligned}",
            "examples": [
                {"title": "MNIST-like sample 0", "kind": "image", "url": "imgs/meta_example_mnist_0.svg"},
                {"title": "MNIST-like sample 1", "kind": "image", "url": "imgs/meta_example_mnist_1.svg"},
                {"title": "MNIST-like sample 2", "kind": "image", "url": "imgs/meta_example_mnist_2.svg"},
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic 8x8 image patches by default. Real options: MNIST, Fashion-MNIST, CIFAR-10."},
                {"title": "8x8 synthetic image", "kind": "image", "url": "imgs/meta_example_image_classification.svg"},
                {"title": "Model summary", "kind": "model_summary", "text": "Input: 8x8 grayscale\nFlatten: 64\nHidden: configurable\nOutput: binary class"},
            ],
        },
        "mnist_cnn": {
            "formula": r"\begin{aligned}\min_{\theta}\;&\frac{1}{n}\sum_i\mathrm{CE}(f_\theta(I_i),y_i)+\lambda\|\theta\|_2^2\\\text{data: }&\text{real MNIST images }I_i\in\mathbb{R}^{28\times28\times1},\ y_i\in\{0,\dots,9\}\\\text{model: }&\text{CNN with configurable conv layers, filters, dropout and batch size}\end{aligned}",
            "examples": [
                {"title": "Real MNIST sample 0", "kind": "image", "url": "imgs/meta_example_mnist_0.svg"},
                {"title": "Real MNIST sample 1", "kind": "image", "url": "imgs/meta_example_mnist_1.svg"},
                {"title": "Dataset", "kind": "dataset", "text": "Real MNIST is downloaded once and cached in ~/.cache/omniopt_datasets. If the download is unavailable, the family falls back to the synthetic image classifier so the run still completes."},
                {"title": "Model summary", "kind": "model_summary", "text": "CNN\nInput: 28x28x1\nConv layers: configurable\nFilters: configurable\nPooling: 2x2 after every conv layer\nHead: global average pool, dropout, dense 10\nLoss: cross-entropy"},
            ],
        },
        "fashion_mnist_cnn": {
            "formula": r"\begin{aligned}\min_{\theta}\;&\frac{1}{n}\sum_i\mathrm{CE}(f_\theta(I_i),y_i)+\lambda\|\theta\|_2^2\\\text{data: }&\text{real Fashion-MNIST images }I_i\in\mathbb{R}^{28\times28\times1},\ y_i\in\{0,\dots,9\}\\\text{model: }&\text{CNN with configurable conv layers and filters}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Real Fashion-MNIST is downloaded once from Zalando and cached in ~/.cache/omniopt_datasets. If the download is unavailable, the family falls back to the synthetic image classifier."},
                {"title": "Model summary", "kind": "model_summary", "text": "CNN\nInput: 28x28x1\nConv layers: configurable\nFilters: configurable\nHead: global average pool, dropout, dense 10\nLoss: cross-entropy"},
            ],
        },
        "cifar10_cnn": {
            "formula": r"\begin{aligned}\min_{\theta}\;&\frac{1}{n}\sum_i\mathrm{CE}(f_\theta(I_i),y_i)+\lambda\|\theta\|_2^2\\\text{data: }&\text{real CIFAR-10 images }I_i\in\mathbb{R}^{32\times32\times3},\ y_i\in\{0,\dots,9\}\\\text{model: }&\text{CNN with configurable conv layers and filters}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Real CIFAR-10 is downloaded once from the University of Toronto and cached in ~/.cache/omniopt_datasets. If the download is unavailable, the family falls back to the synthetic image classifier."},
                {"title": "Model summary", "kind": "model_summary", "text": "CNN\nInput: 32x32x3\nConv layers: configurable\nFilters: configurable\nHead: global average pool, dropout, dense 10\nLoss: cross-entropy"},
            ],
        },
        "image_generation": {
            "formula": r"\begin{aligned}\min_{L,D}\;&\|LD-T\|_F^2+\nu\|L\|_F^2\\\text{data: }&T\in\mathbb{R}^{n\times16}\text{ synthetic image targets},\ L\in\mathbb{R}^{n\times k}\\\text{real option: }&\text{MNIST / Fashion-MNIST}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic 4x4 target patterns by default. Real options: MNIST and Fashion-MNIST."},
                {"title": "Generated 4x4 pattern", "kind": "image", "url": "imgs/meta_example_image_generation.svg"},
            ],
        },
        "llm": {
            "formula": r"\begin{aligned}\min_{\theta}\;&\mathcal{L}_{\mathrm{surrogate}}(\eta,B,W,D,\ell,s,T,p)\\\text{data: }&\text{synthetic language-model surrogate; small text corpus optional}\\\text{model: }&\ell\text{ layers},\ \eta\text{ lr},\ B\text{ batch},\ D\text{ dropout},\ s\text{ sequence length}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic language-model surrogate by default. The same interface can point at a small text corpus."},
                {"title": "Model summary", "kind": "model_summary", "text": "LLM surrogate\nLayers: configurable\nSequence length: configurable\nOptimizer: AdamW"},
            ],
        },
        "simulation_3d": {
            "formula": r"\begin{aligned}\min_{\theta}\;&\frac{1}{N}\sum_{t=1}^{N}\frac{\|f_\theta(u_t)-u_{t+1}\|_2^2}{\overline{\|u\|_2^2}}\\&u_t=(x_t,y_t,z_t),\quad f_\theta\text{ is a small MLP}\\\text{data: }&100{,}000\text{ consecutive Lorenz points from a measured time series}\\&\text{true system: }\sigma=10,\ \rho=28,\ \beta=8/3\end{aligned}",
            "formula_symbols": [
                {"symbol": "θ", "name": "MLP weights and biases"},
                {"symbol": "u_t", "name": "current Lorenz state (x,y,z)"},
                {"symbol": "u_{t+1}", "name": "next Lorenz state"},
                {"symbol": "N", "name": "number of training points"},
                {"symbol": "f_θ", "name": "predicted next state"},
            ],
            "examples": [
                {"title": "Lorenz attractor · 10,000-step trajectory (animated)", "kind": "image", "url": "imgs/meta_example_lorenz_attractor.gif"},
                {"title": "Dataset", "kind": "dataset", "text": "The animation shows a 10,000-step Lorenz trajectory. For training, the measured series contains 100,000 consecutive (x,y,z) points. The MLP sees the current state u_t and must predict the next state u_{t+1}; the last 20% of points are held out for validation."},
                {"title": "What you see", "kind": "text", "text": "Left: the 3D Lorenz state moving along the butterfly-shaped attractor for 10,000 steps. Right: the measured x, y and z time series with the current time marker. A good NN follows the same local transition rule and keeps the normalized validation MSE low."},
                {"title": "Model summary", "kind": "model_summary", "text": "Input: x, y, z at time t\nHidden layer: tanh MLP, size = hidden\nOutput: x, y, z at time t+1\nData: 100,000 consecutive Lorenz points\nLoss: normalized MSE on the held-out last 20%"},
            ],
        },
        "simulation_high_dim": {
            "formula": r"\begin{aligned}\min_{x\in[-5,5]^{12}}\;&\sum_{i\in\{0,3,7,11\}}x_i^2+0.5x_0x_3\\\text{data: }&\text{12-dimensional synthetic sparse objective}\end{aligned}",
            "examples": [{"title": "Sparse high-dimensional input", "kind": "text", "text": "12 parameters, only four active dimensions."}],
        },
        "math_max": {
            "formula": r"\begin{aligned}\max_{x,y\in[-5,5]}\;&-(x-1)^2-(y+2)^2-0.1\sin(3x)\cos(3y)\\\text{input: }&x,y\in\mathbb{R}\text{ (no dataset)}\end{aligned}",
            "examples": [{"title": "Maximization", "kind": "text", "text": "The reward is the negative math loss."}],
        },
        "smooth_quadratic_5d": {
            "formula": r"\begin{aligned}\min_{x\in[-5,5]^5}\;&\sum_{i=0}^{4}w_i(x_i-t_i)^2+0.01(\cos(0.8x_i)-1)\\\text{input: }&x\in\mathbb{R}^5\text{ (no dataset)}\end{aligned}",
            "examples": [{"title": "Five continuous parameters", "kind": "text", "text": "x0..x4 in [-5, 5], smooth quadratic with a mild periodic ripple."}],
        },
        "smooth_quadratic_10d": {
            "formula": r"\begin{aligned}\min_{x\in[-5,5]^{10}}\;&\sum_{i=0}^{9}w_i(x_i-t_i)^2+0.01(\cos(0.8x_i)-1)\\\text{input: }&x\in\mathbb{R}^{10}\text{ (no dataset)}\end{aligned}",
            "examples": [{"title": "Ten continuous parameters", "kind": "text", "text": "x0..x9 in [-5, 5], smooth quadratic with a mild periodic ripple."}],
        },
        "smooth_quadratic_20d": {
            "formula": r"\begin{aligned}\min_{x\in[-5,5]^{20}}\;&\sum_{i=0}^{19}w_i(x_i-t_i)^2+0.01(\cos(0.8x_i)-1)\\\text{input: }&x\in\mathbb{R}^{20}\text{ (no dataset)}\end{aligned}",
            "examples": [{"title": "Twenty continuous parameters", "kind": "text", "text": "x0..x19 in [-5, 5], smooth quadratic with a mild periodic ripple."}],
        },
        "multi_objective": {
            "formula": r"\begin{aligned}\min_{x,y}\;&\big((x-1)^2+(y+2)^2,\ |x+y|\big)\\\text{input: }&x,y\in[-5,5]\text{ continuous}\end{aligned}",
            "examples": [{"title": "Two objectives", "kind": "text", "text": "Loss and distance trade off."}],
        },
        "many_objective": {
            "formula": r"\begin{aligned}\min_{x,y,z}\;&\big(L(x,y,z),\ |x+y+z|,\ B(x,y,z)\big)\\\text{input: }&x,y,z\in[-5,5]\text{ continuous}\end{aligned}",
            "examples": [{"title": "Three objectives", "kind": "text", "text": "Loss, distance and balance."}],
        },
        "noisy": {
            "formula": r"\begin{aligned}\min_{x,y}\;&(x-1)^2+(y+2)^2+\varepsilon,\quad \varepsilon\sim\mathcal{N}(0,0.35^2)\\\text{input: }&x,y\in[-5,5]\text{ continuous, fresh noise per evaluation}\end{aligned}",
            "examples": [{"title": "Noisy observations", "kind": "text", "text": "Each evaluation adds fresh Gaussian noise."}],
        },
        "plateau": {
            "formula": r"\begin{aligned}\min_{x,y}\;&\lfloor 2|x-1|\rfloor+\lfloor 2|y+2|\rfloor\\\text{input: }&x,y\in[-5,5]\text{ continuous, piecewise constant}\end{aligned}",
            "examples": [{"title": "Piecewise constant", "kind": "text", "text": "Large flat plateaus with weak gradient information."}],
        },
        "discrete": {
            "formula": r"\begin{aligned}\min\;&c(\mathrm{backend})+c(\mathrm{precision})+0.2|\log_2(\mathrm{worker\ count})-2|\\\text{input: }&\text{choice backend, choice precision, integer worker count}\end{aligned}",
            "examples": [{"title": "Discrete configuration", "kind": "text", "text": "Backend, precision and worker count."}],
        },
        "text_classification": {
            "formula": r"\begin{aligned}\min_{\theta}\;&-\frac{1}{n}\sum_i\log\mathrm{softmax}(W\phi(x_i))_{y_i}\\\text{data: }&x_i\in\mathbb{Z}^{12}\text{ token ids},\ y_i\in\{0,1\}\text{ synthetic text}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic short sentences with binary labels by default. Can be replaced by a small labelled text corpus."},
                {"title": "Sample text", "kind": "text", "text": "A short synthetic sentence with a binary label."},
            ],
        },
        "llm_finetuning": {
            "formula": r"\begin{aligned}\min_{\eta,r,\alpha,d,w,b,g,s}\;&\mathcal{L}_{\mathrm{LoRA}}(\eta,r,\alpha,d,w,b,g,s)\\\text{data: }&\text{synthetic instruction/response pairs; a small text corpus is optional}\\\text{model: }&\text{frozen base model with low-rank adapters}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic instruction/response pairs by default; a small local text corpus can be used instead."},
                {"title": "Model summary", "kind": "model_summary", "text": "LLM fine-tuning\nAdapters: low-rank LoRA\nBase model: frozen\nOptimizer: AdamW"},
            ],
        },
        "llm_serving": {
            "formula": r"\begin{aligned}\min_{B,Q,c,p,u,t}\;&L_{\mathrm{serve}}(B,Q,c,p,u,t)\\\text{input: }&\text{synthetic request stream with a latency target}\\\text{model: }&\text{autoregressive LLM server with KV cache and tensor parallelism}\end{aligned}",
            "examples": [
                {"title": "Workload", "kind": "dataset", "text": "Synthetic request stream with configurable concurrency, prompt lengths and a latency target."},
                {"title": "Serving stack", "kind": "model_summary", "text": "LLM serving\nKV cache: fp8/fp16/bf16/fp32\nParallelism: tensor-parallel workers\nMetrics: latency and throughput"},
            ],
        },
        "retrieval_embedding": {
            "formula": r"\begin{aligned}\max_{d,k,c,o,\eta,E}\;&\mathrm{Recall@}k(d,k,c,o,\eta,E)\\\text{data: }&\text{synthetic passages and queries with graded relevance}\\\text{model: }&\text{embedding encoder with ANN index and optional reranker}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic passages, queries and graded relevance labels generated locally."},
                {"title": "Retrieval stack", "kind": "model_summary", "text": "Retrieval\nEmbedding dimension: configurable\nANN index: configurable ef\nReranker: configurable depth"},
            ],
        },
        "data_pipeline": {
            "formula": r"\begin{aligned}\min_{W,P,B,S,C,\kappa}\;&\mathrm{seconds/epoch}(W,P,B,S,C,\kappa)\\\text{data: }&\text{synthetic sharded records with optional compression}\\\text{model: }&\text{parallel input pipeline with prefetch and shuffle buffer}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic sharded records; no external download is required."},
                {"title": "Pipeline", "kind": "model_summary", "text": "Input pipeline\nWorkers: parallel readers\nPrefetch: batches in flight\nCache: optional local cache"},
            ],
        },
        "reinforcement_learning": {
            "formula": r"\begin{aligned}\max_{\eta,\gamma,\lambda,\epsilon,H,R}\;&\mathbb{E}[R]\\\text{input: }&\text{synthetic episodic environment}\\\text{model: }&\text{policy network trained with clipped policy gradients}\end{aligned}",
            "examples": [
                {"title": "Environment", "kind": "dataset", "text": "Synthetic episodic environment with a shaped reward; no simulator download is required."},
                {"title": "Policy", "kind": "model_summary", "text": "Reinforcement learning\nPolicy: neural network\nObjective: discounted reward\nClipping: configurable"},
            ],
        },
        "speech_recognition": {
            "formula": r"\begin{aligned}\min_{\eta,E,B,M,H,d}\;&\mathrm{WER}(\eta,E,B,M,H,d)\\\text{data: }&\text{synthetic spectrograms and phoneme labels}\\\text{model: }&\text{acoustic encoder with CTC output}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic spectrogram frames with phoneme labels; a real audio corpus can replace it."},
                {"title": "Acoustic model", "kind": "model_summary", "text": "Speech recognition\nFrontend: mel filterbank\nEncoder: configurable hidden width\nLoss: CTC"},
            ],
        },
        "graph_learning": {
            "formula": r"\begin{aligned}\min_{\eta,E,H,L,d,N}\;&\mathcal{L}_{\mathrm{graph}}(\eta,E,H,L,d,N)\\\text{data: }&\text{synthetic attributed graph with node labels}\\\text{model: }&\text{message-passing graph neural network}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic attributed graph with node labels; no external graph download is required."},
                {"title": "Graph model", "kind": "model_summary", "text": "Graph learning\nLayers: message passing\nNeighbors: sampled fanout\nAggregation: mean/sum/max/attention"},
            ],
        },
        "model_summary": {
            "formula": r"\begin{aligned}\min_{p,r,d,\ell}\;&0.7\,s(p,r,\ell)+0.8\,a(d,r)\\\text{data: }&\text{synthetic model summaries; }p=\text{precision},\ r=\text{prune},\ d=\text{distill}\end{aligned}",
            "examples": [
                {"title": "Dataset", "kind": "dataset", "text": "Synthetic compressed-model summaries by default; no external download is required."},
                {"title": "Compressed model summary", "kind": "model_summary", "text": "Precision: fp16/bf16/fp32/fp64\nPruning: 0..0.95\nDistillation: 0..1\nLayers: 1..64"},
            ],
        },
        "yolo_detection": {
            "formula": r"\begin{aligned}\min_{\eta,E,B,S,\lambda,M}\;&\mathcal{L}_{\mathrm{YOLO}}(\eta,E,B,S,\lambda,M)\\\text{data: }&\text{license-free synthetic 320x320 images with YOLO boxes}\\\text{model: }&\text{YOLO detector with CSP backbone, PAN neck and detect head}\end{aligned}",
            "formula_symbols": [
                {"symbol": "η", "name": "learning rate"},
                {"symbol": "E", "name": "epochs"},
                {"symbol": "B", "name": "batch size"},
                {"symbol": "S", "name": "image size"},
                {"symbol": "λ", "name": "weight decay"},
                {"symbol": "M", "name": "mosaic"},
            ],
            "examples": [
                {"title": "Training sample with YOLO boxes", "kind": "image", "url": "imgs/meta_example_yolo_detection.png"},
                {"title": "Dataset", "kind": "dataset", "text": "License-free synthetic shapes generated locally. No external image download is required. Larger sizes can train a real Ultralytics YOLO detector when the optional package and a GPU are available."},
                {"title": "Model summary", "kind": "model_summary", "text": "YOLO detector\nInput: 320x320 RGB\nBackbone: CSPDarknet\nNeck: PAN-FPN\nHead: anchor-free detect\nClasses: circle / square / triangle"},
            ],
        },
    }


def _describe() -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    metadata = _formula_examples()
    for name, family in _families().items():
        extra = metadata.get(name, {})
        result[name] = {
            "title": family["title"],
            "auto_groups": family["auto_groups"],
            "parameters": family["parameters"],
            "formula": extra.get("formula", ""),
            "formula_symbols": extra.get("formula_symbols", []),
            "examples": extra.get("examples", []),
        }
    return result


def _run_family(name: str, size: str, seed: int, params: Dict[str, Any]) -> Dict[str, float]:
    families = _families()
    if name not in families:
        raise ValueError(f"Unknown family: {name}. Use --list to see all families.")
    evaluator: Callable[[Dict[str, Any], str, int], Dict[str, float]] = families[name]["evaluate"]
    return evaluator(params, size, seed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic multi-run problem families.")
    parser.add_argument("--family", default="math", help="Problem family name.")
    parser.add_argument("--size", default="tiny", choices=SIZES, help="Problem size.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--list", action="store_true", help="Print the family descriptions as JSON.")
    parser.add_argument("--self-check", action="store_true", help="Run each family once at tiny size.")
    parser.add_argument("--quiet", action="store_true", help="Only print result lines.")
    args, unknown = parser.parse_known_args(list(argv) if argv is not None else None)
    if args.list:
        print(json.dumps(_describe(), indent=2, sort_keys=True))
        return 0
    if args.self_check:
        os.environ["OMNIOPT_DATASET_MODE"] = "synthetic"
        for family in _families():
            specs = _families()[family]["parameters"]
            values = {str(spec["name"]): spec["default"] for spec in specs}
            try:
                results = _run_family(family, "tiny", 1, values)
            except Exception as error:  # pylint: disable=broad-except
                print(f"{family}: FAIL {error}", file=sys.stderr)
                return 1
            print(f"{family}: OK {results}")
        return 0
    specs = _families()[args.family]["parameters"]
    params = _parse_overrides(specs, unknown)
    if not args.quiet:
        print(f"[meta-problem] family={args.family} size={args.size} seed={args.seed}")
    for name, value in _run_family(args.family, args.size, args.seed, params).items():
        print(f"{name}: {value:.12g}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError) as error:
        print(f"[meta-problem] {error}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
