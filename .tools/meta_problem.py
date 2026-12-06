#!/usr/bin/env python3
"""Small synthetic problem families for multi-run and AUTO experiments.

Every family prints one or more ``NAME: value`` result lines. The families are
cheap enough for laptops and CI at the ``tiny`` and ``small`` sizes. Larger
sizes are opt-in and are meant for GPU or Slurm runs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Callable, Dict, Sequence, Tuple

import numpy as np

SIZES = ("tiny", "small", "medium", "hpc")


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
            "title": "Three dimensional simulation",
            "auto_groups": ["simulation_3d", "expensive_hpc"],
            "parameters": [
                _int("resolution", 8, 4, 64),
                _int("steps", 10, 1, 200),
                _float("conductivity", 0.1, 0.0, 1.0),
                _float("dt", 0.01, 0.000001, 0.1, True),
                _float("source", 1.0, 0.0, 10.0),
                _float("cooling", 0.01, 0.0, 1.0),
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
    }


def _scale(size: str) -> Dict[str, int]:
    if size == "tiny":
        return {"rows": 48, "epochs": 8, "steps": 4, "resolution": 4, "samples": 48}
    if size == "small":
        return {"rows": 128, "epochs": 20, "steps": 8, "resolution": 6, "samples": 96}
    if size == "medium":
        return {"rows": 512, "epochs": 50, "steps": 16, "resolution": 10, "samples": 256}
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


def _eval_simulation_3d(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del seed
    scale = _scale(size)
    resolution = min(max(4, int(params["resolution"])), scale["resolution"] * 2)
    steps = min(max(1, int(params["steps"])), scale["steps"] * 2)
    conductivity = float(params["conductivity"])
    dt = max(1e-9, float(params["dt"]))
    source = float(params["source"])
    cooling = max(0.0, float(params["cooling"]))
    field = np.zeros((resolution, resolution, resolution), dtype=float)
    center = resolution // 2
    field[center, center, center] = source
    for _ in range(steps):
        laplacian = np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0)
        laplacian = laplacian + np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1)
        laplacian = laplacian + np.roll(field, 1, axis=2) + np.roll(field, -1, axis=2)
        laplacian = laplacian - 6.0 * field
        field = field + conductivity * dt * laplacian - cooling * dt * field
        field[center, center, center] += source * dt
    gradient = np.gradient(field)
    gradient_norm = sum(float(np.mean(component ** 2)) for component in gradient)
    return {"loss": (gradient_norm - 0.02) ** 2 + 0.01 * float(np.mean(field ** 2))}


def _eval_simulation_high_dim(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    active = (0, 3, 7, 11)
    loss = sum(float(params.get(f"x{index}", 0.0)) ** 2 for index in active)
    loss += 0.5 * float(params.get("x0", 0.0)) * float(params.get("x3", 0.0))
    return {"loss": loss}


def _eval_math_max(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    loss = _eval_math(params, size, seed)["loss"]
    return {"reward": -loss}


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


def _describe() -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for name, family in _families().items():
        result[name] = {
            "title": family["title"],
            "auto_groups": family["auto_groups"],
            "parameters": family["parameters"],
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
