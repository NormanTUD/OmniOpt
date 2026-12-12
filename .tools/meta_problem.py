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
import os
import sys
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
        "time_series_forecasting": {
            "title": "Time-series forecasting",
            "auto_groups": ["time_series_forecasting", "neural_network_training"],
            "parameters": [
                _int("window_size", 64, 8, 512),
                _int("horizon", 24, 1, 168),
                _int("seasonal_period", 24, 1, 365),
                _int("hidden", 64, 4, 512),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _float("dropout", 0.1, 0.0, 0.8),
                _int("batch_size", 64, 1, 512),
            ],
            "evaluate": _eval_time_series_forecasting,
        },
        "image_segmentation": {
            "title": "Image segmentation",
            "auto_groups": ["image_segmentation", "neural_network_training", "expensive_hpc"],
            "parameters": [
                _int("encoder_depth", 3, 1, 6),
                _int("filters", 32, 8, 256),
                _choice("patch_size", "16", ["8", "16", "32", "64"]),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _int("batch_size", 8, 1, 64),
                _float("dropout", 0.1, 0.0, 0.8),
                _int("classes", 2, 2, 150),
            ],
            "evaluate": _eval_image_segmentation,
        },
        "generative_modeling": {
            "title": "Generative modeling",
            "auto_groups": ["generative_modeling", "neural_network_training", "expensive_hpc"],
            "parameters": [
                _int("latent_dim", 64, 4, 512),
                _int("diffusion_steps", 100, 1, 1000),
                _float("guidance_scale", 7.5, 0.0, 20.0),
                _float("learning_rate", 0.0002, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _int("batch_size", 32, 1, 256),
                _float("dropout", 0.1, 0.0, 0.8),
            ],
            "evaluate": _eval_generative_modeling,
        },
        "recommender_systems": {
            "title": "Recommender systems",
            "auto_groups": ["recommender_systems", "discrete_combinatorial", "neural_network_training"],
            "parameters": [
                _int("embedding_dim", 64, 4, 512),
                _int("factors", 32, 1, 256),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _int("batch_size", 256, 1, 4096),
                _float("regularization", 0.001, 0.00000001, 1.0, True),
                _int("negative_samples", 4, 1, 64),
            ],
            "evaluate": _eval_recommender_systems,
        },
        "anomaly_detection": {
            "title": "Anomaly detection",
            "auto_groups": ["anomaly_detection", "cheap_local"],
            "parameters": [
                _float("contamination", 0.05, 0.001, 0.5, True),
                _int("n_estimators", 100, 10, 1000),
                _float("max_features", 0.5, 0.1, 1.0),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _int("window_size", 64, 8, 1024),
            ],
            "evaluate": _eval_anomaly_detection,
        },
        "causal_inference": {
            "title": "Causal inference",
            "auto_groups": ["causal_inference", "cheap_local"],
            "parameters": [
                _float("propensity", 0.5, 0.0, 1.0),
                _float("treatment_effect", 0.2, -2.0, 2.0),
                _float("confounder_strength", 0.3, 0.0, 1.0),
                _int("max_depth", 4, 1, 20),
                _int("min_samples_leaf", 5, 1, 100),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
            ],
            "evaluate": _eval_causal_inference,
        },
        "constrained_optimization": {
            "title": "Constrained optimization",
            "auto_groups": ["constrained_optimization", "cheap_local"],
            "parameters": [
                _float("x", 0.0, -5.0, 5.0),
                _float("y", 0.0, -5.0, 5.0),
                _float("z", 0.0, -5.0, 5.0),
                _float("penalty_weight", 10.0, 0.01, 1000.0, True),
                _float("tolerance", 0.01, 0.000001, 1.0, True),
            ],
            "evaluate": _eval_constrained_optimization,
        },
        "job_scheduling": {
            "title": "Job scheduling",
            "auto_groups": ["scheduling_combinatorial", "discrete_combinatorial", "cheap_local"],
            "parameters": [
                _choice("priority_rule", "edf", ["fifo", "sjf", "edf", "critical_path", "random"]),
                _int("time_slice", 10, 1, 1000),
                _int("workers", 4, 1, 64),
                _int("buffer_size", 128, 1, 4096),
                _int("retries", 1, 0, 10),
                _int("makespan_target", 100, 1, 10000),
            ],
            "evaluate": _eval_job_scheduling,
        },
        "molecular_materials": {
            "title": "Molecular materials design",
            "auto_groups": ["molecular_materials", "expensive_hpc", "high_dimensional"],
            "parameters": [
                _float("electronegativity", 2.5, 0.5, 4.5),
                _float("bond_length", 1.5, 0.5, 5.0),
                _float("temperature", 300.0, 1.0, 5000.0),
                _float("pressure", 1.0, 0.001, 1000.0, True),
                _float("concentration", 0.5, 0.001, 1.0, True),
                _int("annealing_steps", 1000, 1, 100000),
                _float("learning_rate", 0.001, 0.00000001, 0.1, True),
            ],
            "evaluate": _eval_molecular_materials,
        },
        "bioinformatics": {
            "title": "Bioinformatics sequence model",
            "auto_groups": ["bioinformatics", "neural_network_training"],
            "parameters": [
                _int("hidden", 64, 4, 512),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _int("batch_size", 32, 1, 512),
                _float("dropout", 0.1, 0.0, 0.8),
                _int("sequence_length", 512, 32, 8192),
                _int("kmer_size", 6, 1, 15),
                _float("regularization", 0.01, 0.00000001, 1.0, True),
            ],
            "evaluate": _eval_bioinformatics,
        },
        "climate_energy": {
            "title": "Climate and energy simulation",
            "auto_groups": ["climate_energy", "high_dimensional_simulation", "expensive_hpc"],
            "parameters": [
                _int("grid_resolution", 64, 8, 512),
                _float("timestep", 0.01, 0.00001, 1.0, True),
                _float("diffusion", 0.1, 0.000001, 10.0, True),
                _float("albedo", 0.3, 0.0, 1.0),
                _float("emissivity", 0.9, 0.0, 1.0),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
            ],
            "evaluate": _eval_climate_energy,
        },
        "federated_learning": {
            "title": "Federated learning",
            "auto_groups": ["federated_learning", "neural_network_training", "expensive_hpc"],
            "parameters": [
                _int("clients", 100, 1, 10000),
                _int("local_epochs", 5, 1, 100),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("batch_size", 32, 1, 512),
                _float("dropout", 0.1, 0.0, 0.8),
                _int("aggregation_rounds", 50, 1, 1000),
                _float("client_fraction", 0.1, 0.001, 1.0, True),
            ],
            "evaluate": _eval_federated_learning,
        },
        "feature_selection": {
            "title": "Feature selection",
            "auto_groups": ["feature_selection", "sparse_high_dimensional", "high_dimensional", "cheap_local"],
            "parameters": [
                *[_float(f"x{index}", 0.0, -5.0, 5.0) for index in range(40)],
                _float("feature_threshold", 0.5, 0.0, 1.0),
                _float("regularization", 0.01, 0.00000001, 1.0, True),
            ],
            "evaluate": _eval_feature_selection,
        },
        "multi_fidelity": {
            "title": "Multi-fidelity optimization",
            "auto_groups": ["multi_fidelity", "expensive_hpc"],
            "parameters": [
                _float("fidelity", 0.5, 0.01, 1.0, True),
                _int("budget", 100, 1, 10000),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _int("batch_size", 32, 1, 512),
                _float("dropout", 0.1, 0.0, 0.8),
            ],
            "evaluate": _eval_multi_fidelity,
        },
        "uncertainty_quantification": {
            "title": "Uncertainty quantification",
            "auto_groups": ["uncertainty_quantification", "expensive_hpc", "simulation_3d"],
            "parameters": [
                _int("samples", 100, 1, 10000),
                _int("hidden", 64, 4, 512),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _float("dropout", 0.1, 0.0, 0.8),
                _float("noise_scale", 0.1, 0.000001, 1.0, True),
                _float("confidence", 0.95, 0.5, 0.999),
            ],
            "evaluate": _eval_uncertainty_quantification,
        },
        "sparse_regression": {
            "title": "Sparse high-dimensional regression",
            "auto_groups": ["sparse_high_dimensional", "high_dimensional", "cheap_local"],
            "parameters": [
                *[_float(f"x{index}", 0.0, -5.0, 5.0) for index in range(30)],
                _float("regularization", 0.01, 0.00000001, 1.0, True),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
            ],
            "evaluate": _eval_sparse_regression,
        },
        "rastrigin": {
            "title": "Rastrigin multimodal function",
            "auto_groups": ["multi_modal", "cheap_local"],
            "parameters": [
                *[_float(f"x{index}", 0.0, -5.12, 5.12) for index in range(8)],
                _float("amplitude", 10.0, 1.0, 100.0),
                _float("shift", 0.0, -4.0, 4.0),
            ],
            "evaluate": _eval_rastrigin,
        },
        "ackley": {
            "title": "Ackley noisy multimodal function",
            "auto_groups": ["multi_modal", "noisy", "cheap_local"],
            "parameters": [
                *[_float(f"x{index}", 0.0, -5.0, 5.0) for index in range(6)],
                _float("noise_scale", 0.1, 0.0, 1.0),
            ],
            "evaluate": _eval_ackley,
        },
        "zdt1": {
            "title": "ZDT1 two-objective benchmark",
            "auto_groups": ["multi_objective", "cheap_local"],
            "parameters": [*[_float(f"x{index}", 0.0, 0.0, 1.0) for index in range(10)]],
            "evaluate": _eval_zdt1,
        },
        "dtlz2": {
            "title": "DTLZ2 many-objective benchmark",
            "auto_groups": ["many_objective", "multi_objective", "cheap_local"],
            "parameters": [*[_float(f"x{index}", 0.5, 0.0, 1.0) for index in range(12)]],
            "evaluate": _eval_dtlz2,
        },
        "step_landscape": {
            "title": "Step landscape",
            "auto_groups": ["plateau_or_stagnation", "multi_modal", "cheap_local"],
            "parameters": [
                _float("x", 0.0, -5.0, 5.0),
                _float("y", 0.0, -5.0, 5.0),
                _float("step_size", 0.5, 0.01, 2.0, True),
                _float("offset", 0.0, -2.0, 2.0),
            ],
            "evaluate": _eval_step_landscape,
        },
        "streaming_pipeline": {
            "title": "Streaming data pipeline",
            "auto_groups": ["data_pipeline", "discrete_combinatorial", "cheap_local"],
            "parameters": [
                _int("producers", 2, 1, 32),
                _int("consumers", 4, 1, 64),
                _int("queue_size", 1024, 1, 65536),
                _int("batch_size", 128, 1, 4096),
                _choice("compression", "zstd", ["none", "gzip", "zstd", "lz4"]),
                _float("flush_interval", 0.1, 0.0001, 10.0, True),
                _float("backpressure", 0.5, 0.0, 1.0),
            ],
            "evaluate": _eval_streaming_pipeline,
        },
        "reranking_pipeline": {
            "title": "Retrieval reranking pipeline",
            "auto_groups": ["retrieval_embedding", "data_pipeline", "cheap_local"],
            "parameters": [
                _int("candidates", 100, 1, 1000),
                _int("top_k", 10, 1, 100),
                _int("rerank_depth", 50, 1, 500),
                _float("learning_rate", 0.0002, 0.000001, 0.1, True),
                _int("epochs", 10, 1, 100),
                _int("batch_size", 32, 1, 512),
                _float("score_threshold", 0.5, 0.0, 1.0),
            ],
            "evaluate": _eval_reranking_pipeline,
        },
        "offline_reinforcement_learning": {
            "title": "Offline reinforcement learning",
            "auto_groups": ["reinforcement_learning", "neural_network_training"],
            "parameters": [
                _float("learning_rate", 0.0003, 0.000001, 0.1, True),
                _float("gamma", 0.99, 0.8, 0.9999),
                _int("batch_size", 64, 8, 1024),
                _int("epochs", 10, 1, 100),
                _int("hidden", 64, 8, 512),
                _int("target_update", 100, 1, 10000),
                _int("dataset_size", 10000, 100, 1000000),
            ],
            "evaluate": _eval_offline_reinforcement_learning,
        },
        "text_to_speech": {
            "title": "Text-to-speech synthesis",
            "auto_groups": ["speech_audio", "generative_modeling", "neural_network_training"],
            "parameters": [
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 10, 1, 100),
                _int("batch_size", 16, 1, 128),
                _int("mel_bins", 80, 20, 256),
                _int("hidden", 256, 32, 1024),
                _float("dropout", 0.1, 0.0, 0.8),
                _int("vocoder_steps", 1000, 1, 100000),
            ],
            "evaluate": _eval_text_to_speech,
        },
        "graph_link_prediction": {
            "title": "Graph link prediction",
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
            "evaluate": _eval_graph_link_prediction,
        },
        "llm_pretraining": {
            "title": "LLM pretraining surrogate",
            "auto_groups": ["llm_hyperparameters", "expensive_hpc", "neural_network_training"],
            "parameters": [
                _float("learning_rate", 0.0003, 0.000001, 0.1, True),
                _int("batch_size", 512, 1, 8192),
                _int("warmup", 2000, 0, 50000),
                _float("dropout", 0.1, 0.0, 0.9),
                _float("weight_decay", 0.0, 0.0, 0.1),
                _int("seq_len", 2048, 128, 32768),
                _int("layers", 12, 1, 96),
                _int("total_tokens", 1000000000, 1000000, 1000000000000),
                _choice("gradient_checkpointing", "on", ["on", "off"]),
            ],
            "evaluate": _eval_llm_pretraining,
        },
        "llm_quantization": {
            "title": "LLM quantization and serving",
            "auto_groups": ["llm_serving", "discrete_combinatorial", "expensive_hpc"],
            "parameters": [
                _choice("quantization", "int8", ["none", "int8", "int4", "fp8", "gptq"]),
                _int("group_size", 128, 1, 1024),
                _int("calibration_samples", 512, 1, 65536),
                _int("max_batch_tokens", 4096, 128, 32768),
                _int("request_timeout", 60, 1, 600),
                _int("tensor_parallel", 1, 1, 8),
                _float("memory_utilization", 0.9, 0.5, 0.99),
            ],
            "evaluate": _eval_llm_quantization,
        },
        "lotka_volterra": {
            "title": "Lotka-Volterra simulation",
            "auto_groups": ["simulation_3d", "expensive_hpc"],
            "parameters": [
                _float("alpha", 1.1, 0.1, 2.0),
                _float("beta", 0.4, 0.01, 2.0),
                _float("gamma", 0.4, 0.01, 2.0),
                _float("delta", 0.1, 0.01, 2.0),
                _float("timestep", 0.01, 0.000001, 0.5, True),
                _int("hidden", 32, 4, 256),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 10, 1, 100),
            ],
            "evaluate": _eval_lotka_volterra,
        },
        "heat_equation": {
            "title": "High-dimensional heat equation",
            "auto_groups": ["high_dimensional_simulation", "high_dimensional", "expensive_hpc"],
            "parameters": [
                *[_float(f"x{index}", 0.0, -2.0, 2.0) for index in range(12)],
                _float("timestep", 0.001, 0.00000001, 0.1, True),
                _float("diffusion", 0.05, 0.000001, 10.0, True),
                _float("conductivity", 1.0, 0.01, 100.0, True),
                _choice("boundary", "dirichlet", ["dirichlet", "neumann", "periodic"]),
            ],
            "evaluate": _eval_heat_equation,
        },
        "click_through_rate": {
            "title": "Click-through-rate prediction",
            "auto_groups": ["near_zero_heavy", "recommender_systems", "cheap_local"],
            "parameters": [
                _int("embedding_dim", 32, 4, 512),
                _float("learning_rate", 0.001, 0.000001, 0.1, True),
                _int("epochs", 20, 1, 200),
                _int("batch_size", 512, 1, 8192),
                _float("regularization", 0.001, 0.00000001, 1.0, True),
                _float("dropout", 0.1, 0.0, 0.8),
                _int("negative_samples", 4, 1, 64),
            ],
            "evaluate": _eval_click_through_rate,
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
            if mode == "real" or torch.cuda.is_available():
                return {"loss": _yolo_real_training(params, size, seed)}
        except Exception as error:  # pragma: no cover - optional GPU path
            print(f"[meta-problem] yolo fallback: {error}", file=sys.stderr)
    return {"loss": _yolo_surrogate_loss(params)}


def _eval_time_series_forecasting(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    window = max(8.0, float(params["window_size"]))
    horizon = max(1.0, float(params["horizon"]))
    period = max(1.0, float(params["seasonal_period"]))
    hidden = max(4.0, float(params["hidden"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    dropout = max(0.0, min(0.9, float(params["dropout"])))
    batch = max(1.0, float(params["batch_size"]))
    coverage = min(1.0, window / max(1.0, 2.0 * period))
    horizon_penalty = max(0.0, horizon - period) / max(1.0, period)
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    loss = (
        0.32
        + 0.22 * horizon_penalty
        + 0.18 * (1.0 - coverage)
        + 0.11 * lr_gap ** 2
        + 0.14 * dropout
        + 0.08 * (32.0 / hidden)
        + 0.04 / math.sqrt(epochs)
        + 0.03 * abs(math.log2(batch / 64.0))
    )
    return {"loss": loss}


def _eval_image_segmentation(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    depth = max(1.0, float(params["encoder_depth"]))
    filters = max(8.0, float(params["filters"]))
    patch = float(str(params["patch_size"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(1.0, float(params["batch_size"]))
    dropout = max(0.0, min(0.9, float(params["dropout"])))
    classes = max(2.0, float(params["classes"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    dice = (
        0.58
        - 0.045 * math.log2(depth + 1.0)
        - 0.07 * math.log2(filters / 32.0)
        + 0.04 * abs(math.log2(patch / 16.0))
        + 0.10 * lr_gap ** 2
        + 0.13 * dropout
        + 0.05 / math.sqrt(epochs)
        + 0.04 / math.sqrt(batch)
        + 0.02 * math.log2(classes)
    )
    return {"loss": max(0.01, dice)}


def _eval_generative_modeling(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    latent = max(4.0, float(params["latent_dim"]))
    steps = max(1.0, float(params["diffusion_steps"]))
    guidance = max(0.0, float(params["guidance_scale"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(1.0, float(params["batch_size"]))
    dropout = max(0.0, min(0.9, float(params["dropout"])))
    lr_gap = math.log10(learning_rate) - math.log10(2e-4)
    fid = (
        42.0
        - 5.0 * math.log2(latent / 32.0)
        - 3.5 * math.log2(steps / 100.0)
        + 0.35 * (guidance - 7.5) ** 2
        + 38.0 * lr_gap ** 2
        + 22.0 * dropout
        + 6.0 / math.sqrt(epochs)
        + 4.0 / math.sqrt(batch)
    )
    return {"loss": max(0.5, fid)}


def _eval_recommender_systems(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    embedding = max(4.0, float(params["embedding_dim"]))
    factors = max(1.0, float(params["factors"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(1.0, float(params["batch_size"]))
    regularization = max(1e-12, float(params["regularization"]))
    negatives = max(1.0, float(params["negative_samples"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    loss = (
        0.62
        - 0.045 * math.log2(embedding / 32.0)
        - 0.03 * math.log2(factors / 16.0)
        + 0.08 * lr_gap ** 2
        + 0.06 / math.sqrt(epochs)
        + 0.03 * abs(math.log2(batch / 256.0))
        + 0.18 * math.log10(1.0 + regularization * 1000.0)
        + 0.015 * math.log2(negatives / 4.0 + 1.0)
    )
    return {"loss": max(0.01, loss)}


def _eval_anomaly_detection(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    contamination = min(0.5, max(0.001, float(params["contamination"])))
    estimators = max(10.0, float(params["n_estimators"]))
    features = min(1.0, max(0.1, float(params["max_features"])))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    window = max(8.0, float(params["window_size"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    error = (
        0.30
        + 0.30 * abs(contamination - 0.05)
        + 0.12 / math.sqrt(estimators)
        - 0.06 * math.log2(window / 64.0)
        + 0.05 * lr_gap ** 2
        + 0.07 / math.sqrt(epochs)
        + 0.04 * (1.0 - features)
    )
    return {"loss": max(0.005, error)}


def _eval_causal_inference(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    propensity = min(1.0, max(0.0, float(params["propensity"])))
    effect = float(params["treatment_effect"])
    confounder = min(1.0, max(0.0, float(params["confounder_strength"])))
    depth = max(1.0, float(params["max_depth"]))
    leaf = max(1.0, float(params["min_samples_leaf"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    error = (
        0.18
        + 0.25 * abs(propensity - 0.5)
        + 0.10 * abs(effect - 0.2)
        + 0.20 * confounder
        + 0.05 * abs(math.log2(depth / 4.0))
        + 0.03 * math.log2(leaf / 5.0)
        + 0.06 * lr_gap ** 2
        + 0.04 / math.sqrt(epochs)
    )
    return {"loss": max(0.005, error)}


def _eval_constrained_optimization(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    x = float(params["x"])
    y = float(params["y"])
    z = float(params["z"])
    penalty_weight = max(1e-6, float(params["penalty_weight"]))
    tolerance = max(1e-6, float(params["tolerance"]))
    objective = (x - 1.0) ** 2 + (y + 1.0) ** 2 + (z - 0.5) ** 2
    constraint = max(0.0, x + y - 1.0) + max(0.0, z - 0.25) + max(0.0, tolerance - abs(x - y))
    return {"loss": objective + penalty_weight * constraint ** 2}


def _eval_job_scheduling(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    rule = _choice_index(params["priority_rule"], ["fifo", "sjf", "edf", "critical_path", "random"])
    time_slice = max(1.0, float(params["time_slice"]))
    workers = max(1.0, float(params["workers"]))
    buffer_size = max(1.0, float(params["buffer_size"]))
    retries = max(0.0, float(params["retries"]))
    target = max(1.0, float(params["makespan_target"]))
    rule_cost = [0.25, 0.12, 0.05, 0.0, 0.35][rule]
    makespan = (
        1.0
        + rule_cost
        + 0.20 * abs(math.log2(time_slice / 10.0))
        + 0.35 * math.log2(workers / 4.0 + 1.0)
        - 0.10 * math.log2(buffer_size / 128.0 + 1.0)
        + 0.04 * retries
    )
    makespan *= target / 100.0
    return {"loss": max(0.001, makespan)}


def _eval_molecular_materials(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    electronegativity = float(params["electronegativity"])
    bond_length = max(0.5, float(params["bond_length"]))
    temperature = max(1.0, float(params["temperature"]))
    pressure = max(1e-6, float(params["pressure"]))
    concentration = min(1.0, max(0.001, float(params["concentration"])))
    annealing_steps = max(1.0, float(params["annealing_steps"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    energy = (
        0.40
        + 0.55 * (electronegativity - 2.5) ** 2
        + 0.35 * (bond_length - 1.5) ** 2
        + 0.10 * abs(math.log10(temperature / 300.0))
        + 0.08 * abs(math.log10(pressure))
        + 0.18 * abs(concentration - 0.5)
        + 0.06 / math.sqrt(annealing_steps)
        + 0.10 * lr_gap ** 2
    )
    return {"loss": max(0.005, energy)}


def _eval_bioinformatics(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    hidden = max(4.0, float(params["hidden"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(1.0, float(params["batch_size"]))
    dropout = min(0.9, max(0.0, float(params["dropout"])))
    sequence = max(32.0, float(params["sequence_length"]))
    kmer = max(1.0, float(params["kmer_size"]))
    regularization = max(1e-12, float(params["regularization"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    loss = (
        0.48
        - 0.06 * math.log2(hidden / 64.0)
        + 0.09 * lr_gap ** 2
        + 0.06 / math.sqrt(epochs)
        + 0.03 * abs(math.log2(batch / 32.0))
        + 0.14 * dropout
        + 0.025 * abs(math.log2(sequence / 512.0))
        + 0.02 * abs(kmer - 6.0)
        + 0.10 * math.log10(1.0 + regularization * 1000.0)
    )
    return {"loss": max(0.01, loss)}


def _eval_climate_energy(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    grid = max(8.0, float(params["grid_resolution"]))
    timestep = max(1e-8, float(params["timestep"]))
    diffusion = max(1e-8, float(params["diffusion"]))
    albedo = min(1.0, max(0.0, float(params["albedo"])))
    emissivity = min(1.0, max(0.0, float(params["emissivity"])))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    rmse = (
        1.2
        + 0.55 * abs(math.log2(grid / 64.0))
        + 0.25 * abs(math.log10(timestep / 0.01))
        + 0.30 * abs(math.log10(diffusion / 0.1))
        + 0.45 * abs(albedo - 0.3)
        + 0.35 * abs(emissivity - 0.9)
        + 0.12 * lr_gap ** 2
        + 0.08 / math.sqrt(epochs)
    )
    return {"loss": max(0.01, rmse)}


def _eval_federated_learning(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    clients = max(1.0, float(params["clients"]))
    local_epochs = max(1.0, float(params["local_epochs"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    batch = max(1.0, float(params["batch_size"]))
    dropout = min(0.9, max(0.0, float(params["dropout"])))
    rounds = max(1.0, float(params["aggregation_rounds"]))
    fraction = min(1.0, max(0.001, float(params["client_fraction"])))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    loss = (
        0.72
        - 0.04 * math.log2(local_epochs + 1.0)
        + 0.08 * lr_gap ** 2
        + 0.02 * abs(math.log2(batch / 32.0))
        + 0.12 * dropout
        - 0.10 * math.log2(rounds / 50.0 + 1.0)
        + 0.05 * abs(fraction - 0.1)
        + 0.03 * math.log2(clients / 100.0 + 1.0)
    )
    return {"loss": max(0.01, loss)}


def _eval_feature_selection(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    active = (0, 5, 11, 17, 23)
    targets = (0.9, -0.7, 0.5, -0.3, 0.1)
    threshold = min(1.0, max(0.0, float(params["feature_threshold"])))
    regularization = max(1e-12, float(params["regularization"]))
    loss = 0.0
    for index, target in zip(active, targets):
        loss += (float(params.get(f"x{index}", 0.0)) - target) ** 2
    inactive = [abs(float(params.get(f"x{index}", 0.0))) for index in range(40) if index not in active]
    selected = sum(1 for value in inactive if value > threshold)
    loss += 0.03 * selected
    loss += 0.20 * math.log10(1.0 + regularization * 1000.0)
    loss += 0.05 * abs(threshold - 0.5)
    return {"loss": loss}


def _eval_multi_fidelity(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    fidelity = min(1.0, max(0.01, float(params["fidelity"])))
    budget = max(1.0, float(params["budget"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(1.0, float(params["batch_size"]))
    dropout = min(0.9, max(0.0, float(params["dropout"])))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    loss = (
        0.65
        - 0.30 * math.log10(1.0 + 9.0 * fidelity)
        - 0.08 * math.log2(1.0 + budget / 100.0)
        + 0.08 * lr_gap ** 2
        - 0.04 * math.log2(epochs + 1.0)
        + 0.02 * abs(math.log2(batch / 32.0))
        + 0.10 * dropout
    )
    return {"loss": max(0.01, loss)}


def _eval_uncertainty_quantification(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    samples = max(1.0, float(params["samples"]))
    hidden = max(4.0, float(params["hidden"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    dropout = min(0.9, max(0.0, float(params["dropout"])))
    noise = max(1e-8, float(params["noise_scale"]))
    confidence = min(0.999, max(0.5, float(params["confidence"])))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    calibration = (
        0.30
        + 0.12 / math.sqrt(samples)
        + 0.08 * (32.0 / hidden)
        + 0.06 * lr_gap ** 2
        + 0.05 / math.sqrt(epochs)
        + 0.18 * abs(dropout - noise)
        + 0.20 * abs(confidence - 0.95)
    )
    return {"loss": max(0.005, calibration)}


def _eval_sparse_regression(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    active = (0, 5, 10, 19, 29)
    targets = (0.6, -0.4, 0.3, -0.2, 0.1)
    loss = sum((float(params.get(f"x{index}", 0.0)) - target) ** 2 for index, target in zip(active, targets))
    regularization = max(1e-12, float(params["regularization"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    inactive = sum(abs(float(params.get(f"x{index}", 0.0))) for index in range(30) if index not in active)
    loss += 0.01 * inactive
    loss += 0.15 * math.log10(1.0 + regularization * 1000.0)
    loss += 0.05 * (math.log10(learning_rate) - math.log10(1e-3)) ** 2
    loss += 0.02 / math.sqrt(epochs)
    return {"loss": max(0.001, loss)}


def _eval_rastrigin(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    amplitude = max(1.0, float(params["amplitude"]))
    shift = float(params["shift"])
    values = [float(params[f"x{index}"]) for index in range(8)]
    loss = 10.0 * len(values)
    for value in values:
        shifted = value - shift
        loss += shifted ** 2 - amplitude * math.cos(2.0 * math.pi * shifted)
    return {"loss": loss}


def _eval_ackley(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size
    values = [float(params[f"x{index}"]) for index in range(6)]
    noise_scale = max(0.0, float(params["noise_scale"]))
    first = -20.0 * math.exp(-0.2 * math.sqrt(sum(value ** 2 for value in values) / len(values)))
    second = -math.exp(sum(math.cos(2.0 * math.pi * value) for value in values) / len(values))
    loss = first + second + 20.0 + math.e
    rng = np.random.default_rng(seed)
    return {"loss": loss + float(rng.normal(scale=noise_scale))}


def _eval_zdt1(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    values = [float(params[f"x{index}"]) for index in range(10)]
    first = values[0]
    g = 1.0 + 9.0 * sum(values[1:]) / 9.0
    second = g * (1.0 - math.sqrt(first / g)) if g > 0.0 else 0.0
    return {"loss": first, "distance": second}


def _eval_dtlz2(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    values = [float(params[f"x{index}"]) for index in range(12)]
    g = sum((value - 0.5) ** 2 for value in values[2:])
    angle0 = values[0] * math.pi / 2.0
    angle1 = values[1] * math.pi / 2.0
    factor = 1.0 + g
    first = factor * math.cos(angle0) * math.cos(angle1)
    second = factor * math.cos(angle0) * math.sin(angle1)
    third = factor * math.sin(angle0)
    return {"loss": first, "distance": second, "balance": third}


def _eval_step_landscape(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    x = float(params["x"])
    y = float(params["y"])
    step_size = max(0.01, float(params["step_size"]))
    offset = float(params["offset"])
    x_steps = math.floor((x - 1.0 + offset) / step_size)
    y_steps = math.floor((y + 2.0 - offset) / step_size)
    loss = abs(x_steps) + abs(y_steps)
    return {"loss": float(loss)}


def _eval_streaming_pipeline(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    producers = max(1.0, float(params["producers"]))
    consumers = max(1.0, float(params["consumers"]))
    queue_size = max(1.0, float(params["queue_size"]))
    batch = max(1.0, float(params["batch_size"]))
    compression = _choice_index(params["compression"], ["none", "gzip", "zstd", "lz4"])
    flush = max(1e-6, float(params["flush_interval"]))
    backpressure = min(1.0, max(0.0, float(params["backpressure"])))
    compression_cost = [1.0, 1.25, 1.12, 1.05][compression]
    latency = (
        8.0 / (producers * (1.0 + 0.1 * consumers))
        + 0.001 * batch
        + 0.02 * abs(math.log10(flush / 0.1))
        + 0.15 * backpressure
        - 0.000005 * min(queue_size, 65536.0)
    )
    return {"loss": max(0.01, latency * compression_cost)}


def _eval_reranking_pipeline(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    candidates = max(1.0, float(params["candidates"]))
    top_k = max(1.0, float(params["top_k"]))
    depth = max(1.0, float(params["rerank_depth"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(1.0, float(params["batch_size"]))
    threshold = min(1.0, max(0.0, float(params["score_threshold"])))
    lr_gap = math.log10(learning_rate) - math.log10(2e-4)
    recall = 0.55 + 0.20 * (1.0 - math.exp(-candidates / 200.0))
    recall += 0.15 * (1.0 - math.exp(-depth / 75.0))
    recall -= 0.08 * abs(math.log2(top_k / 10.0))
    recall -= 0.12 * lr_gap ** 2
    recall -= 0.06 / math.sqrt(epochs)
    recall -= 0.03 * abs(math.log2(batch / 32.0))
    recall -= 0.10 * abs(threshold - 0.5)
    return {"loss": max(0.01, 1.0 - max(0.0, min(1.0, recall)))}


def _eval_offline_reinforcement_learning(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    learning_rate = max(1e-12, float(params["learning_rate"]))
    gamma = min(0.9999, max(0.8, float(params["gamma"])))
    batch = max(8.0, float(params["batch_size"]))
    epochs = max(1.0, float(params["epochs"]))
    hidden = max(8.0, float(params["hidden"]))
    target_update = max(1.0, float(params["target_update"]))
    dataset_size = max(100.0, float(params["dataset_size"]))
    lr_gap = math.log10(learning_rate) - math.log10(3e-4)
    reward = (
        1.0
        - 0.7 * (1.0 - gamma)
        - 0.12 * lr_gap ** 2
        + 0.04 * math.log2(batch / 64.0 + 1.0)
        + 0.03 * math.log2(epochs + 1.0)
        + 0.05 * math.log2(hidden / 64.0 + 1.0)
        - 0.02 * abs(math.log2(target_update / 100.0))
        + 0.04 * math.log2(dataset_size / 10000.0 + 1.0)
    )
    return {"loss": -reward}


def _eval_text_to_speech(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(1.0, float(params["batch_size"]))
    mel = max(20.0, float(params["mel_bins"]))
    hidden = max(32.0, float(params["hidden"]))
    dropout = min(0.9, max(0.0, float(params["dropout"])))
    vocoder_steps = max(1.0, float(params["vocoder_steps"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    loss = (
        0.42
        + 0.10 * lr_gap ** 2
        + 0.06 / math.sqrt(epochs)
        + 0.03 / math.sqrt(batch)
        + 0.09 * (80.0 / mel)
        + 0.07 * (256.0 / hidden)
        + 0.12 * dropout
        + 0.04 / math.sqrt(vocoder_steps / 100.0 + 1.0)
    )
    return {"loss": max(0.01, loss)}


def _eval_graph_link_prediction(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    hidden = max(8.0, float(params["hidden"]))
    layers = max(1.0, float(params["layers"]))
    dropout = min(0.9, max(0.0, float(params["dropout"])))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    neighbors = max(1.0, float(params["neighbors"]))
    aggregation = _choice_index(params["aggregation"], ["mean", "sum", "max", "attention"])
    aggregation_gain = [0.0, 0.02, 0.03, 0.08][aggregation]
    loss = (
        0.80
        - 0.10 * math.log2(hidden / 32.0)
        - 0.04 * math.log2(layers + 1.0)
        + 0.18 * dropout
        + 0.09 * abs(math.log10(learning_rate) - math.log10(1e-3))
        - 0.05 * math.log2(neighbors / 5.0)
        - aggregation_gain
        + 0.07 / math.sqrt(epochs)
    )
    return {"loss": max(0.01, loss)}


def _eval_llm_pretraining(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    learning_rate = max(1e-12, float(params["learning_rate"]))
    batch = max(1.0, float(params["batch_size"]))
    warmup = max(0.0, float(params["warmup"]))
    dropout = min(0.9, max(0.0, float(params["dropout"])))
    weight_decay = max(0.0, float(params["weight_decay"]))
    seq_len = max(128.0, float(params["seq_len"]))
    layers = max(1.0, float(params["layers"]))
    tokens = max(1e6, float(params["total_tokens"]))
    checkpointing = _choice_index(params["gradient_checkpointing"], ["on", "off"])
    lr_gap = math.log10(learning_rate) - math.log10(3e-4)
    loss = (
        2.40
        + 0.18 * lr_gap ** 2
        + 0.04 * abs(math.log2(batch / 512.0))
        + 0.02 * (warmup / (warmup + 2000.0))
        + 0.28 * dropout
        + 6.0 * weight_decay
        + 0.00004 * seq_len
        - 0.035 * math.log(layers + 1.0)
        - 0.05 * math.log10(tokens / 1e9 + 1.0)
        + 0.04 * checkpointing
    )
    return {"loss": loss}


def _eval_llm_quantization(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    quantization = _choice_index(params["quantization"], ["none", "int8", "int4", "fp8", "gptq"])
    group_size = max(1.0, float(params["group_size"]))
    calibration = max(1.0, float(params["calibration_samples"]))
    batch_tokens = max(128.0, float(params["max_batch_tokens"]))
    timeout = max(1.0, float(params["request_timeout"]))
    parallel = max(1.0, float(params["tensor_parallel"]))
    memory = min(0.99, max(0.5, float(params["memory_utilization"])))
    compression_gain = [0.0, 0.35, 0.55, 0.45, 0.60][quantization]
    latency = (
        0.12
        + 0.000005 * batch_tokens
        + 0.015 * parallel
        + 0.05 / memory
        + 0.0001 * min(timeout, 120.0)
        - 0.08 * compression_gain
        + 0.01 * abs(math.log2(group_size / 128.0))
        + 0.03 / math.sqrt(calibration)
    )
    return {"loss": max(0.01, latency)}


def _eval_lotka_volterra(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    gamma = float(params["gamma"])
    delta = float(params["delta"])
    timestep = max(1e-8, float(params["timestep"]))
    hidden = max(4.0, float(params["hidden"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    loss = (
        0.32
        + 0.25 * abs(alpha - 1.1)
        + 0.20 * abs(beta - 0.4)
        + 0.20 * abs(gamma - 0.4)
        + 0.15 * abs(delta - 0.1)
        + 0.12 * abs(math.log10(timestep / 0.01))
        + 0.10 * (32.0 / hidden)
        + 0.08 * lr_gap ** 2
        + 0.04 / math.sqrt(epochs)
    )
    return {"loss": max(0.005, loss)}


def _eval_heat_equation(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    values = [float(params[f"x{index}"]) for index in range(12)]
    timestep = max(1e-8, float(params["timestep"]))
    diffusion = max(1e-6, float(params["diffusion"]))
    conductivity = max(0.01, float(params["conductivity"]))
    boundary = _choice_index(params["boundary"], ["dirichlet", "neumann", "periodic"])
    active = (0, 3, 7, 11)
    loss = sum(values[index] ** 2 for index in active)
    loss += 0.12 * abs(math.log10(timestep / 0.001))
    loss += 0.10 * abs(math.log10(diffusion / 0.05))
    loss += 0.08 * abs(math.log10(conductivity))
    loss += 0.05 * boundary
    return {"loss": max(0.001, loss)}


def _eval_click_through_rate(params: Dict[str, Any], size: str, seed: int) -> Dict[str, float]:
    del size, seed
    embedding = max(4.0, float(params["embedding_dim"]))
    learning_rate = max(1e-12, float(params["learning_rate"]))
    epochs = max(1.0, float(params["epochs"]))
    batch = max(1.0, float(params["batch_size"]))
    regularization = max(1e-12, float(params["regularization"]))
    dropout = min(0.9, max(0.0, float(params["dropout"])))
    negatives = max(1.0, float(params["negative_samples"]))
    lr_gap = math.log10(learning_rate) - math.log10(1e-3)
    log_loss = (
        0.080
        - 0.006 * math.log2(embedding / 16.0)
        + 0.010 * lr_gap ** 2
        + 0.004 / math.sqrt(epochs)
        + 0.002 * abs(math.log2(batch / 512.0))
        + 0.040 * math.log10(1.0 + regularization * 1000.0)
        + 0.025 * dropout
        + 0.0015 * math.log2(negatives / 4.0 + 1.0)
    )
    return {"loss": max(0.0, log_loss)}


def _auto_formula(name: str, family: Dict[str, Any]) -> str:
    parameters = family.get("parameters", [])
    return (
        r"\begin{aligned}\min_{\mathbf{p}}\;&\mathcal{L}_{\mathrm{"
        + str(name).replace("_", r"\_")
        + r"}}(\mathbf{p})\\&\mathbf{p}\in\mathbb{R}^{"
        + str(len(parameters))
        + r"}\\&\text{problem: "
        + str(family.get("title", name))
        + r"}\end{aligned}"
    )


def _example_kinds(examples: Sequence[Dict[str, Any]]) -> set[str]:
    return {str(item.get("kind", "")) for item in examples if isinstance(item, dict)}


def _enrich_examples(name: str, family: Dict[str, Any], examples: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    enriched = [dict(item) for item in examples if isinstance(item, dict)]
    kinds = _example_kinds(enriched)
    parameters = family.get("parameters", [])
    parameter_text = ", ".join(str(spec["name"]) for spec in parameters[:8])
    if "text" not in kinds:
        enriched.append({
            "title": "Parameter overview",
            "kind": "text",
            "text": f"{len(parameters)} parameters: {parameter_text}" + (" ..." if len(parameters) > 8 else ""),
        })
    if "dataset" not in kinds:
        enriched.append({
            "title": "Dataset",
            "kind": "dataset",
            "text": f"Synthetic {family.get('title', name)} data generated locally; no external download is required.",
        })
    if "model_summary" not in kinds:
        enriched.append({
            "title": "Model summary",
            "kind": "model_summary",
            "text": f"{family.get('title', name)}\nParameters: {len(parameters)}\nObjective: minimize the reported loss",
        })
    if not ({"image", "plot"} & kinds):
        enriched.append({
            "title": "Landscape preview",
            "kind": "image",
            "url": f"imgs/meta_example_{name}.svg",
        })
    return enriched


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


def _test_docs() -> Dict[str, Dict[str, Any]]:
    return {
        "llm": {
            "description": "Surrogate training loss for a language-model configuration; lower is better.",
            "data": "Synthetic language-model training responses; a small text corpus can use the same interface.",
            "model": "Decoder-only language-model budget with learning rate, batch, warmup, dropout, weight decay, sequence length, layer count and sampling settings.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&2.55+0.18r^2+0.05b^2+0.02\frac{W}{W+200}+0.35d+8\lambda\\&+0.00008S-0.045\ln(L+1)+0.15(T-0.8)^2+0.08(1-p)^2\end{aligned}",
            "formula_symbols": [
                ("\\eta", "learning_rate"), ("B", "batch_size"), ("W", "warmup"),
                ("d", "dropout"), ("\\lambda", "weight_decay"), ("S", "seq_len"),
                ("L", "layers"), ("T", "temperature"), ("p", "top_p"),
                ("r", "log10(learning_rate) - log10(3e-4)"),
                ("b", "log10(batch_size) - log10(64)"),
            ],
        },
        "yolo_detection": {
            "description": "Surrogate YOLO detection loss for a training configuration; lower is better.",
            "data": "Synthetic detection images by default; real YOLO data can be cached and used through the same case.",
            "model": "YOLO detector training with learning rate, epochs, batch, image size, weight decay and mosaic augmentation.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0,\;1.15+0.12r^2+\frac{0.75}{E}+0.025\left(\frac{B-8}{8}\right)^2\right.\\&\left.+0.09\left(\frac{I-320}{320}\right)^2+0.45\lambda+0.05(M-0.55)^2\right)\end{aligned}",
            "formula_symbols": [
                ("\\eta", "learning_rate"), ("E", "epochs"), ("B", "batch_size"),
                ("I", "imgsz"), ("\\lambda", "weight_decay"), ("M", "mosaic"),
                ("r", "log10(learning_rate) - log10(0.003)"),
            ],
        },
        "llm_finetuning": {
            "description": "Surrogate LoRA fine-tuning loss for an adapter configuration; lower is better.",
            "data": "Synthetic instruction/response pairs; a small text corpus is optional.",
            "model": "Frozen base model with low-rank adapters trained on instruction data.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&2.10+0.20r^2+0.025\rho^2+0.25d+0.30\frac{\alpha}{\alpha+R}\\&+0.02\frac{W}{W+100}+0.01\left|\log_2\frac{BG}{8}\right|+0.00005\max(0,S-512)\end{aligned}",
            "formula_symbols": [
                ("\\eta", "learning_rate"), ("R", "lora_rank"), ("\\alpha", "lora_alpha"),
                ("d", "lora_dropout"), ("W", "warmup_steps"), ("B", "micro_batch_size"),
                ("G", "gradient_accumulation"), ("S", "sequence_length"),
                ("r", "log10(learning_rate) - log10(2e-4)"),
                ("\\rho", "log2(lora_rank / 8)"),
            ],
        },
        "graph_learning": {
            "description": "Surrogate node-classification loss for a message-passing graph network; lower is better.",
            "data": "Synthetic attributed graph with node labels and a fixed train/validation split.",
            "model": "Message-passing GNN with configurable hidden width, layers, dropout, neighbors and aggregation rule.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;0.85-0.12\log_2\frac{H}{32}-0.05\log_2(L+1)+0.20d\right.\\&\left.+0.10\left|\log_{10}\eta-\log_{10}10^{-3}\right|-0.06\log_2\frac{N}{5}-g_{\mathrm{agg}}+\frac{0.08}{\sqrt{E}}\right)\end{aligned}",
            "formula_symbols": [
                ("H", "hidden"), ("L", "layers"), ("d", "dropout"),
                ("\\eta", "learning_rate"), ("E", "epochs"), ("N", "neighbors"),
                ("g_{\\mathrm{agg}}", "aggregation gain: mean=0, sum=0.02, max=0.03, attention=0.08"),
            ],
        },
        "time_series_forecasting": {
            "description": "Surrogate forecasting loss driven by window coverage, horizon, seasonality and training budget.",
            "data": "Synthetic seasonal series generated locally; no external download.",
            "model": "Sequence model that maps a context window W to the next H points; S is the seasonal period.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&0.32+0.22\frac{\max(0,H-S)}{S}+0.18\left(1-\min\left(1,\frac{W}{2S}\right)\right)\\&+0.11r^2+0.14d+\frac{0.08\cdot32}{h}+\frac{0.04}{\sqrt{E}}+0.03\left|\log_2\frac{B}{64}\right|\end{aligned}",
            "formula_symbols": [
                ("W", "window_size"), ("H", "horizon"), ("S", "seasonal_period"),
                ("h", "hidden"), ("E", "epochs"), ("d", "dropout"), ("B", "batch_size"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "image_segmentation": {
            "description": "Surrogate segmentation loss combining encoder depth, filters, patch size, learning rate and class count.",
            "data": "Synthetic image/mask pairs generated locally.",
            "model": "Encoder-decoder segmentation network with configurable depth, filters, patch size and output classes.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;0.58-0.045\log_2(D+1)-0.07\log_2\frac{F}{32}\right.\\&\left.+0.04\left|\log_2\frac{P}{16}\right|+0.10r^2+0.13d+\frac{0.05}{\sqrt{E}}+\frac{0.04}{\sqrt{B}}+0.02\log_2 C\right)\end{aligned}",
            "formula_symbols": [
                ("D", "encoder_depth"), ("F", "filters"), ("P", "patch_size"),
                ("E", "epochs"), ("B", "batch_size"), ("d", "dropout"), ("C", "classes"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "generative_modeling": {
            "description": "Surrogate diffusion-model loss (FID-like) driven by latent size, steps, guidance and training budget.",
            "data": "Synthetic image-generation targets generated locally.",
            "model": "Diffusion generator with latent dimension Z, S diffusion steps and guidance scale G.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.5,\;42-5\log_2\frac{Z}{32}-3.5\log_2\frac{S}{100}+0.35(G-7.5)^2\right.\\&\left.+38r^2+22d+\frac{6}{\sqrt{E}}+\frac{4}{\sqrt{B}}\right)\end{aligned}",
            "formula_symbols": [
                ("Z", "latent_dim"), ("S", "diffusion_steps"), ("G", "guidance_scale"),
                ("E", "epochs"), ("B", "batch_size"), ("d", "dropout"),
                ("r", "log10(learning_rate) - log10(2e-4)"),
            ],
        },
        "recommender_systems": {
            "description": "Surrogate ranking loss for an embedding recommender with negative sampling.",
            "data": "Synthetic user-item interactions with implicit feedback.",
            "model": "Matrix-factorization recommender with embedding size D, F factors and N negatives per positive.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;0.62-0.045\log_2\frac{D}{32}-0.03\log_2\frac{F}{16}+0.08r^2\right.\\&\left.+\frac{0.06}{\sqrt{E}}+0.03\left|\log_2\frac{B}{256}\right|+0.18\log_{10}(1+1000\lambda)+0.015\log_2\left(\frac{N}{4}+1\right)\right)\end{aligned}",
            "formula_symbols": [
                ("D", "embedding_dim"), ("F", "factors"), ("E", "epochs"),
                ("B", "batch_size"), ("\\lambda", "regularization"),
                ("N", "negative_samples"), ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "anomaly_detection": {
            "description": "Surrogate anomaly-detection error driven by contamination, ensemble size, features and temporal window.",
            "data": "Synthetic feature stream with labeled anomalies.",
            "model": "Ensemble anomaly detector using contamination C, K estimators and F feature fraction.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.005,\;0.30+0.30|C-0.05|+\frac{0.12}{\sqrt{K}}-0.06\log_2\frac{W}{64}\right.\\&\left.+0.05r^2+\frac{0.07}{\sqrt{E}}+0.04(1-F)\right)\end{aligned}",
            "formula_symbols": [
                ("C", "contamination"), ("K", "n_estimators"), ("F", "max_features"),
                ("W", "window_size"), ("E", "epochs"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "causal_inference": {
            "description": "Surrogate treatment-effect estimation error that penalizes weak overlap, confounding and tree size.",
            "data": "Synthetic observational table with treatment, outcome and confounders.",
            "model": "Causal tree/forest estimator with propensity P, treatment effect T, confounding C, depth D and leaf size L.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.005,\;0.18+0.25|P-0.5|+0.10|T-0.2|+0.20C\right.\\&\left.+0.05\left|\log_2\frac{D}{4}\right|+0.03\log_2\frac{L}{5}+0.06r^2+\frac{0.04}{\sqrt{E}}\right)\end{aligned}",
            "formula_symbols": [
                ("P", "propensity"), ("T", "treatment_effect"), ("C", "confounder_strength"),
                ("D", "max_depth"), ("L", "min_samples_leaf"), ("E", "epochs"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "constrained_optimization": {
            "description": "Quadratic objective with three explicit constraints and a soft penalty.",
            "data": "No dataset; the evaluator is the deterministic constrained objective.",
            "model": "Decision variables x, y, z plus penalty weight lambda and tolerance tau.",
            "formula": r"\begin{aligned}\min_{x,y,z}\;J={}&(x-1)^2+(y+1)^2+(z-0.5)^2\\&+\lambda\left[\max(0,x+y-1)+\max(0,z-0.25)+\max(0,\tau-|x-y|)\right]^2\end{aligned}",
            "formula_symbols": [
                ("x", "x"), ("y", "y"), ("z", "z"),
                ("\\lambda", "penalty_weight"), ("\\tau", "tolerance"),
            ],
        },
        "job_scheduling": {
            "description": "Surrogate makespan for scheduling jobs on W workers under a priority rule.",
            "data": "Synthetic job queue with priorities, durations and retries.",
            "model": "Discrete-event scheduler with priority rule rho, time slice T, W workers, buffer B and R retries.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.001,\left(1+c_\rho+0.20\left|\log_2\frac{T}{10}\right|+0.35\log_2\left(\frac{W}{4}+1\right)\right.\right.\\&\left.\left.-0.10\log_2\left(\frac{B}{128}+1\right)+0.04R\right)\frac{M}{100}\right)\end{aligned}",
            "formula_symbols": [
                ("c_{\\rho}", "rule cost: fifo=.25, sjf=.12, edf=.05, critical_path=0, random=.35"),
                ("T", "time_slice"), ("W", "workers"), ("B", "buffer_size"),
                ("R", "retries"), ("M", "makespan_target"),
            ],
        },
        "molecular_materials": {
            "description": "Surrogate formation energy for a molecular/material design configuration.",
            "data": "Synthetic candidate molecules with element and process descriptors.",
            "model": "Energy model driven by electronegativity, bond length, temperature, pressure and concentration.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.005,\;0.40+0.55(\chi-2.5)^2+0.35(\ell-1.5)^2\right.\\&\left.+0.10\left|\log_{10}\frac{T}{300}\right|+0.08|\log_{10}P|+0.18|C-0.5|+\frac{0.06}{\sqrt{A}}+0.10r^2\right)\end{aligned}",
            "formula_symbols": [
                ("\\chi", "electronegativity"), ("\\ell", "bond_length"), ("T", "temperature"),
                ("P", "pressure"), ("C", "concentration"), ("A", "annealing_steps"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "bioinformatics": {
            "description": "Surrogate sequence-model loss for a bioinformatics classifier.",
            "data": "Synthetic nucleotide sequences with binary labels.",
            "model": "Sequence model with hidden width H, k-mer size K and regularization lambda.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;0.48-0.06\log_2\frac{H}{64}+0.09r^2+\frac{0.06}{\sqrt{E}}\right.\\&\left.+0.03\left|\log_2\frac{B}{32}\right|+0.14d+0.025\left|\log_2\frac{S}{512}\right|+0.02|K-6|+0.10\log_{10}(1+1000\lambda)\right)\end{aligned}",
            "formula_symbols": [
                ("H", "hidden"), ("E", "epochs"), ("B", "batch_size"), ("d", "dropout"),
                ("S", "sequence_length"), ("K", "kmer_size"), ("\\lambda", "regularization"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "climate_energy": {
            "description": "Surrogate climate/energy simulation error driven by grid resolution, timestep, diffusion, albedo and emissivity.",
            "data": "Synthetic grid simulation with fixed initial and boundary conditions.",
            "model": "Finite-difference climate/energy model with grid G, timestep dt, diffusion D, albedo A and emissivity epsilon.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;1.2+0.55\left|\log_2\frac{G}{64}\right|+0.25\left|\log_{10}\frac{dt}{0.01}\right|+0.30\left|\log_{10}\frac{D}{0.1}\right|\right.\\&\left.+0.45|A-0.3|+0.35|\varepsilon-0.9|+0.12r^2+\frac{0.08}{\sqrt{E}}\right)\end{aligned}",
            "formula_symbols": [
                ("G", "grid_resolution"), ("dt", "timestep"), ("D", "diffusion"),
                ("A", "albedo"), ("\\varepsilon", "emissivity"), ("E", "epochs"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "federated_learning": {
            "description": "Surrogate federated-averaging loss driven by clients, local epochs, rounds and participation fraction.",
            "data": "Synthetic non-IID client shards.",
            "model": "Federated averaging with C clients, L local epochs, R rounds and client fraction F.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;0.72-0.04\log_2(L+1)+0.08r^2+0.02\left|\log_2\frac{B}{32}\right|+0.12d\right.\\&\left.-0.10\log_2\left(\frac{R}{50}+1\right)+0.05|F-0.1|+0.03\log_2\left(\frac{C}{100}+1\right)\right)\end{aligned}",
            "formula_symbols": [
                ("C", "clients"), ("L", "local_epochs"), ("B", "batch_size"), ("d", "dropout"),
                ("R", "aggregation_rounds"), ("F", "client_fraction"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "feature_selection": {
            "description": "Sparse feature-selection loss that rewards the five active features and penalizes selecting inactive ones.",
            "data": "Synthetic 40-feature table with five truly active features.",
            "model": "Linear predictor whose 40 coefficients are decision variables; threshold tau selects inactive features.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\sum_{k\in A}(x_k-t_k)^2+0.03N+0.20\log_{10}(1+1000\lambda)+0.05|\tau-0.5|\\&A=\{0,5,11,17,23\},\quad t=(0.9,-0.7,0.5,-0.3,0.1)\end{aligned}",
            "formula_symbols": [
                ("x_k", "x0 ... x39 coefficients"), ("t_k", "true coefficient for active feature k"),
                ("N", "number of inactive coefficients with |x_k| > tau"),
                ("\\tau", "feature_threshold"), ("\\lambda", "regularization"),
                ("A", "active feature index set"),
            ],
        },
        "multi_fidelity": {
            "description": "Surrogate multi-fidelity loss that improves with fidelity and budget but still depends on training settings.",
            "data": "Synthetic low- and high-fidelity evaluations sharing one objective.",
            "model": "Fidelity-aware training curve with fidelity F, budget B, learning rate, epochs and batch Q.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;0.65-0.30\log_{10}(1+9F)-0.08\log_2\left(1+\frac{B}{100}\right)\right.\\&\left.+0.08r^2-0.04\log_2(E+1)+0.02\left|\log_2\frac{Q}{32}\right|+0.10d\right)\end{aligned}",
            "formula_symbols": [
                ("F", "fidelity"), ("B", "budget"), ("E", "epochs"), ("Q", "batch_size"),
                ("d", "dropout"), ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "uncertainty_quantification": {
            "description": "Surrogate calibration error for an uncertainty-aware predictor.",
            "data": "Synthetic regression data with known noise and held-out calibration split.",
            "model": "Predictor with S samples, hidden width H, dropout d, noise scale sigma and confidence c.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.005,\;0.30+\frac{0.12}{\sqrt{S}}+\frac{0.08\cdot32}{H}+0.06r^2+\frac{0.05}{\sqrt{E}}\right.\\&\left.+0.18|d-\sigma|+0.20|c-0.95|\right)\end{aligned}",
            "formula_symbols": [
                ("S", "samples"), ("H", "hidden"), ("E", "epochs"), ("d", "dropout"),
                ("\\sigma", "noise_scale"), ("c", "confidence"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "sparse_regression": {
            "description": "Sparse high-dimensional regression loss with five active coordinates.",
            "data": "Synthetic 30-dimensional regression with five relevant features.",
            "model": "Linear model whose 30 coefficients are decision variables plus regularization and learning-rate budget.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.001,\sum_{k\in A}(x_k-t_k)^2+0.01\sum_{k\notin A}|x_k|+0.15\log_{10}(1+1000\lambda)\right.\\&\left.+0.05(\log_{10}\eta-\log_{10}10^{-3})^2+\frac{0.02}{\sqrt{E}}\right)\\&A=\{0,5,10,19,29\},\quad t=(0.6,-0.4,0.3,-0.2,0.1)\end{aligned}",
            "formula_symbols": [
                ("x_k", "x0 ... x29 coefficients"), ("t_k", "target for active coefficient k"),
                ("A", "active coefficient index set"), ("\\lambda", "regularization"),
                ("\\eta", "learning_rate"), ("E", "epochs"),
            ],
        },
        "rastrigin": {
            "description": "Shifted Rastrigin multimodal benchmark with eight decision coordinates.",
            "data": "No dataset; deterministic analytic function.",
            "model": "Eight coordinates x0 ... x7 with amplitude A and shift s.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&10n+\sum_{k=0}^{n-1}\left[(x_k-s)^2-A\cos\left(2\pi(x_k-s)\right)\right],\quad n=8\end{aligned}",
            "formula_symbols": [
                ("n", "number of coordinates = 8"), ("x_k", "x0 ... x7"),
                ("A", "amplitude"), ("s", "shift"),
            ],
        },
        "ackley": {
            "description": "Noisy Ackley multimodal benchmark with six decision coordinates.",
            "data": "No dataset; deterministic analytic function plus fresh Gaussian noise.",
            "model": "Six coordinates x0 ... x5 with additive noise sigma.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&-20\exp\left(-0.2\sqrt{\frac{1}{n}\sum_{k=0}^{n-1}x_k^2}\right)-\exp\left(\frac{1}{n}\sum_{k=0}^{n-1}\cos(2\pi x_k)\right)+20+e+\varepsilon\\&n=6,\quad \varepsilon\sim\mathcal{N}(0,\sigma^2)\end{aligned}",
            "formula_symbols": [
                ("n", "number of coordinates = 6"), ("x_k", "x0 ... x5"),
                ("\\sigma", "noise_scale"), ("\\varepsilon", "fresh Gaussian noise"),
            ],
        },
        "zdt1": {
            "description": "ZDT1 two-objective benchmark with ten decision coordinates.",
            "data": "No dataset; deterministic analytic benchmark.",
            "model": "Ten coordinates x0 ... x9 produce two conflicting objectives f1 and f2.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;&f_1=x_0,\quad g=1+\frac{9}{n-1}\sum_{k=1}^{n-1}x_k,\quad f_2=g\left(1-\sqrt{\frac{f_1}{g}}\right),\quad n=10\end{aligned}",
            "formula_symbols": [
                ("x_k", "x0 ... x9"), ("f_1", "first objective (loss)"),
                ("f_2", "second objective (distance)"), ("g", "auxiliary spread term"),
                ("n", "number of coordinates = 10"),
            ],
        },
        "dtlz2": {
            "description": "DTLZ2 three-objective benchmark with twelve decision coordinates.",
            "data": "No dataset; deterministic analytic benchmark.",
            "model": "Twelve coordinates x0 ... x11 produce three objectives on a spherical Pareto front.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;&g=\sum_{k=2}^{n-1}(x_k-0.5)^2,\quad a=\frac{\pi x_0}{2},\quad b=\frac{\pi x_1}{2}\\&f_1=(1+g)\cos a\cos b,\quad f_2=(1+g)\cos a\sin b,\quad f_3=(1+g)\sin a,\quad n=12\end{aligned}",
            "formula_symbols": [
                ("x_k", "x0 ... x11"), ("g", "distance from the Pareto front"),
                ("a", "first angle"), ("b", "second angle"),
                ("f_1", "first objective (loss)"), ("f_2", "second objective (distance)"),
                ("f_3", "third objective (balance)"), ("n", "number of coordinates = 12"),
            ],
        },
        "step_landscape": {
            "description": "Piecewise-constant step landscape with two decision coordinates.",
            "data": "No dataset; deterministic analytic function.",
            "model": "Coordinates x and y are rounded by step size s after offset o.",
            "formula": r"\begin{aligned}\min_{x,y}\;J={}&\left|\left\lfloor\frac{x-1+o}{s}\right\rfloor\right|+\left|\left\lfloor\frac{y+2-o}{s}\right\rfloor\right|\end{aligned}",
            "formula_symbols": [("s", "step_size"), ("o", "offset")],
        },
        "streaming_pipeline": {
            "description": "Surrogate streaming-pipeline latency with producers, consumers, queueing and compression.",
            "data": "Synthetic record stream with backpressure and optional compression.",
            "model": "Producer/consumer pipeline with P producers, C consumers, queue Q, batch B, compression kappa and flush interval F.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;c_\kappa\left[\frac{8}{P(1+0.1C)}+0.001B+0.02\left|\log_{10}\frac{F}{0.1}\right|+0.15\beta-0.000005\min(Q,65536)\right]\right)\end{aligned}",
            "formula_symbols": [
                ("P", "producers"), ("C", "consumers"), ("Q", "queue_size"), ("B", "batch_size"),
                ("\\kappa", "compression"), ("F", "flush_interval"), ("\\beta", "backpressure"),
                ("c_{\\kappa}", "compression cost: none=1, gzip=1.25, zstd=1.12, lz4=1.05"),
            ],
        },
        "reranking_pipeline": {
            "description": "Surrogate reranking loss equal to one minus clipped recall.",
            "data": "Synthetic retrieval candidates with graded relevance.",
            "model": "Retriever plus reranker with C candidates, top K, rerank depth D, learning rate, epochs and score threshold tau.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;1-\operatorname{clip}\left(\rho,0,1\right)\right)\\ \rho={}&0.55+0.20(1-e^{-C/200})+0.15(1-e^{-D/75})-0.08\left|\log_2\frac{K}{10}\right|\\&-0.12r^2-\frac{0.06}{\sqrt{E}}-0.03\left|\log_2\frac{B}{32}\right|-0.10|\tau-0.5|\end{aligned}",
            "formula_symbols": [
                ("C", "candidates"), ("K", "top_k"), ("D", "rerank_depth"),
                ("E", "epochs"), ("B", "batch_size"), ("\\tau", "score_threshold"),
                ("\\rho", "raw recall before clipping"),
                ("r", "log10(learning_rate) - log10(2e-4)"),
            ],
        },
        "offline_reinforcement_learning": {
            "description": "Offline reinforcement-learning surrogate loss equal to the negative expected return.",
            "data": "Synthetic offline transitions from a fixed behaviour policy.",
            "model": "Offline Q-learning with learning rate eta, discount gamma, batch B, hidden size H and target update T.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&-\left[1-0.7(1-\gamma)-0.12r^2+0.04\log_2\left(\frac{B}{64}+1\right)+0.03\log_2(E+1)\right.\\&\left.+0.05\log_2\left(\frac{H}{64}+1\right)-0.02\left|\log_2\frac{T}{100}\right|+0.04\log_2\left(\frac{D}{10000}+1\right)\right]\end{aligned}",
            "formula_symbols": [
                ("\\eta", "learning_rate"), ("\\gamma", "gamma"), ("B", "batch_size"),
                ("E", "epochs"), ("H", "hidden"), ("T", "target_update"),
                ("D", "dataset_size"), ("r", "log10(learning_rate) - log10(3e-4)"),
            ],
        },
        "text_to_speech": {
            "description": "Surrogate text-to-speech loss driven by mel resolution, hidden size, vocoder steps and training budget.",
            "data": "Synthetic text/phoneme inputs and spectrogram targets.",
            "model": "Acoustic model plus vocoder with M mel bins, hidden size H and V vocoder steps.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;0.42+0.10r^2+\frac{0.06}{\sqrt{E}}+\frac{0.03}{\sqrt{B}}\right.\\&\left.+\frac{0.09\cdot80}{M}+\frac{0.07\cdot256}{H}+0.12d+\frac{0.04}{\sqrt{V/100+1}}\right)\end{aligned}",
            "formula_symbols": [
                ("E", "epochs"), ("B", "batch_size"), ("M", "mel_bins"), ("H", "hidden"),
                ("d", "dropout"), ("V", "vocoder_steps"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "graph_link_prediction": {
            "description": "Surrogate link-prediction loss for a graph neural network.",
            "data": "Synthetic attributed graph with a held-out edge set.",
            "model": "Message-passing GNN with hidden H, L layers, dropout d, N neighbors and aggregation rule.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;0.80-0.10\log_2\frac{H}{32}-0.04\log_2(L+1)+0.18d\right.\\&\left.+0.09\left|\log_{10}\eta-\log_{10}10^{-3}\right|-0.05\log_2\frac{N}{5}-g_{\mathrm{agg}}+\frac{0.07}{\sqrt{E}}\right)\end{aligned}",
            "formula_symbols": [
                ("H", "hidden"), ("L", "layers"), ("d", "dropout"), ("\\eta", "learning_rate"),
                ("E", "epochs"), ("N", "neighbors"),
                ("g_{\\mathrm{agg}}", "aggregation gain: mean=0, sum=0.02, max=0.03, attention=0.08"),
            ],
        },
        "llm_pretraining": {
            "description": "Surrogate language-model pretraining loss for a compute and optimizer configuration.",
            "data": "Synthetic token stream; the total token budget is a decision variable.",
            "model": "Decoder-only transformer pretraining with learning rate eta, batch B, warmup W, dropout d, weight decay lambda, sequence length S, layers L and T total tokens.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&2.40+0.18r^2+0.04\left|\log_2\frac{B}{512}\right|+0.02\frac{W}{W+2000}+0.28d+6\lambda\\&+0.00004S-0.035\ln(L+1)-0.05\log_{10}\left(\frac{T}{10^9}+1\right)+0.04c\end{aligned}",
            "formula_symbols": [
                ("\\eta", "learning_rate"), ("B", "batch_size"), ("W", "warmup"),
                ("d", "dropout"), ("\\lambda", "weight_decay"), ("S", "seq_len"),
                ("L", "layers"), ("T", "total_tokens"),
                ("c", "gradient checkpointing: on=0, off=1"),
                ("r", "log10(learning_rate) - log10(3e-4)"),
            ],
        },
        "llm_quantization": {
            "description": "Surrogate LLM serving latency after quantization.",
            "data": "Synthetic request stream with a fixed latency target.",
            "model": "Quantized LLM server with group size G, calibration samples C, batch tokens B, tensor parallelism P, memory utilization U and timeout T.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.01,\;0.12+0.000005B+0.015P+\frac{0.05}{U}+0.0001\min(T,120)\right.\\&\left.-0.08g_q+0.01\left|\log_2\frac{G}{128}\right|+\frac{0.03}{\sqrt{C}}\right)\end{aligned}",
            "formula_symbols": [
                ("B", "max_batch_tokens"), ("P", "tensor_parallel"), ("U", "memory_utilization"),
                ("T", "request_timeout"), ("G", "group_size"), ("C", "calibration_samples"),
                ("g_q", "quantization gain: none=0, int8=.35, int4=.55, fp8=.45, gptq=.60"),
            ],
        },
        "lotka_volterra": {
            "description": "Surrogate Lotka-Volterra simulation loss driven by the four system parameters and simulation accuracy.",
            "data": "Synthetic predator-prey trajectory generated by the Lotka-Volterra ODE.",
            "model": "ODE simulation with alpha, beta, gamma, delta, timestep dt and a small MLP with hidden width H.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.005,\;0.32+0.25|\alpha-1.1|+0.20|\beta-0.4|+0.20|\gamma-0.4|+0.15|\delta-0.1|\right.\\&\left.+0.12\left|\log_{10}\frac{dt}{0.01}\right|+\frac{0.10\cdot32}{H}+0.08r^2+\frac{0.04}{\sqrt{E}}\right)\end{aligned}",
            "formula_symbols": [
                ("\\alpha", "alpha"), ("\\beta", "beta"), ("\\gamma", "gamma"), ("\\delta", "delta"),
                ("dt", "timestep"), ("H", "hidden"), ("E", "epochs"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
        "heat_equation": {
            "description": "High-dimensional heat-equation loss with sparse active coordinates and numerical settings.",
            "data": "Synthetic 12-coordinate heat-equation state with fixed initial conditions.",
            "model": "Finite-difference heat solver with timestep dt, diffusion D, conductivity kappa and boundary condition b.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0.001,\sum_{k\in A}x_k^2+0.12\left|\log_{10}\frac{dt}{0.001}\right|+0.10\left|\log_{10}\frac{D}{0.05}\right|\right.\\&\left.+0.08|\log_{10}\kappa|+0.05b\right),\quad A=\{0,3,7,11\}\end{aligned}",
            "formula_symbols": [
                ("x_k", "x0 ... x11"), ("A", "active coordinate set {0,3,7,11}"),
                ("dt", "timestep"), ("D", "diffusion"), ("\\kappa", "conductivity"),
                ("b", "boundary index: dirichlet=0, neumann=1, periodic=2"),
            ],
        },
        "click_through_rate": {
            "description": "Surrogate click-through-rate log-loss for a recommender/ranking model.",
            "data": "Synthetic click events with user, item and negative-sample features.",
            "model": "Embedding click model with size E, learning rate eta, epochs N, batch B, regularization lambda, dropout d and K negatives.",
            "formula": r"\begin{aligned}\min_{\mathbf{p}}\;J={}&\max\left(0,\;0.080-0.006\log_2\frac{E}{16}+0.010r^2+\frac{0.004}{\sqrt{N}}\right.\\&\left.+0.002\left|\log_2\frac{B}{512}\right|+0.040\log_{10}(1+1000\lambda)+0.025d+0.0015\log_2\left(\frac{K}{4}+1\right)\right)\end{aligned}",
            "formula_symbols": [
                ("E", "embedding_dim"), ("N", "epochs"), ("B", "batch_size"),
                ("\\lambda", "regularization"), ("d", "dropout"), ("K", "negative_samples"),
                ("r", "log10(learning_rate) - log10(1e-3)"),
            ],
        },
    }


def _legacy_formula_symbols() -> Dict[str, list[tuple[str, str]]]:
    return {
        "math": [("x", "x"), ("y", "y")],
        "tabular": [
            ("w", "linear weights learned from the tabular data"), ("X", "feature matrix"),
            ("y", "target vector"), ("n", "number of rows"), ("d", "number of features"),
            ("\\eta", "learning_rate"), ("\\lambda", "regularization"),
        ],
        "neural_network": [
            ("\\theta", "all MLP weights and biases"), ("W_1,b_1", "first-layer weights and biases"),
            ("W_2,b_2", "output-layer weights and biases"), ("x_i", "input vector"),
            ("y_i", "regression target"), ("n", "number of training examples"),
            ("\\mathrm{MLP}_\\theta", "the small tanh multilayer perceptron"),
        ],
        "image_classification": [
            ("\\theta", "classifier weights"), ("I_i", "8x8 synthetic image patch"),
            ("y_i", "binary image label"), ("n", "number of images"),
            ("\\mathrm{flatten}", "row-wise flattening of an image"),
            ("\\mathrm{MLP}_\\theta", "the small multilayer perceptron classifier"),
        ],
        "image_generation": [
            ("L", "low-rank image factor"), ("D", "low-rank dictionary factor"),
            ("T", "16-column target image matrix"), ("\\nu", "noise scale used by the generation target"),
            ("\\|\\cdot\\|_F", "Frobenius norm"), ("k", "latent dimension"),
        ],
        "simulation_high_dim": [
            ("x_i", "x0 ... x11 decision coordinates"), ("x_0x_3", "interaction between x0 and x3"),
        ],
        "math_max": [("x", "x"), ("y", "y")],
        "smooth_quadratic_5d": [
            ("x_i", "x0 ... x4"), ("w_i", "fixed positive weight per coordinate"),
            ("t_i", "fixed target per coordinate"),
        ],
        "smooth_quadratic_10d": [
            ("x_i", "x0 ... x9"), ("w_i", "fixed positive weight per coordinate"),
            ("t_i", "fixed target per coordinate"),
        ],
        "smooth_quadratic_20d": [
            ("x_i", "x0 ... x19"), ("w_i", "fixed positive weight per coordinate"),
            ("t_i", "fixed target per coordinate"),
        ],
        "multi_objective": [
            ("x", "x"), ("y", "y"), ("(\\cdot,\\cdot)", "two-objective vector"),
        ],
        "many_objective": [
            ("x", "x"), ("y", "y"), ("z", "z"),
            ("L(x,y,z)", "first objective (loss)"), ("B(x,y,z)", "third objective (balance)"),
        ],
        "noisy": [
            ("x", "x"), ("y", "y"), ("\\varepsilon", "fresh Gaussian noise per evaluation"),
            ("\\mathcal{N}(0,0.35^2)", "normal distribution with mean 0 and standard deviation 0.35"),
        ],
        "plateau": [("x", "x"), ("y", "y"), ("\\lfloor\\cdot\\rfloor", "floor function")],
        "discrete": [
            ("c(\\mathrm{backend})", "fixed backend cost"), ("c(\\mathrm{precision})", "fixed precision cost"),
            ("\\mathrm{worker\\ count}", "workers"),
        ],
        "text_classification": [
            ("\\theta", "classifier weights"), ("\\phi(x_i)", "token embedding features"),
            ("x_i", "12-token input"), ("y_i", "binary label"), ("n", "number of examples"),
            ("\\mathrm{softmax}", "softmax over the two class scores"),
        ],
        "model_summary": [
            ("p", "precision"), ("r", "pruning"), ("d", "distillation"), ("\\ell", "layers"),
            ("s(p,r,\\ell)", "size score"), ("a(d,r)", "accuracy score"),
        ],
        "mnist_cnn": [
            ("\\theta", "CNN weights"), ("I_i", "MNIST image"), ("y_i", "digit label"),
            ("n", "number of images"), ("\\mathrm{CE}", "cross-entropy"),
            ("\\lambda", "weight_decay"), ("f_\\theta", "CNN classifier"),
        ],
        "fashion_mnist_cnn": [
            ("\\theta", "CNN weights"), ("I_i", "Fashion-MNIST image"), ("y_i", "class label"),
            ("n", "number of images"), ("\\mathrm{CE}", "cross-entropy"),
            ("\\lambda", "weight_decay"), ("f_\\theta", "CNN classifier"),
        ],
        "cifar10_cnn": [
            ("\\theta", "CNN weights"), ("I_i", "CIFAR-10 image"), ("y_i", "class label"),
            ("n", "number of images"), ("\\mathrm{CE}", "cross-entropy"),
            ("\\lambda", "weight_decay"), ("f_\\theta", "CNN classifier"),
        ],
        "llm_serving": [
            ("B", "max_batch_tokens"), ("Q", "max_num_seqs"), ("c", "kv_cache_dtype"),
            ("p", "tensor_parallel"), ("u", "gpu_memory_utilization"), ("t", "request_timeout"),
            ("L_{\\mathrm{serve}}", "serving loss from the synthetic request stream and latency target"),
        ],
        "retrieval_embedding": [
            ("d", "embedding_dim"), ("k", "top_k"), ("c", "chunk_size"), ("o", "chunk_overlap"),
            ("\\eta", "learning_rate"), ("E", "epochs"),
            ("\\mathrm{Recall@}k", "fraction of relevant passages found in the top k"),
        ],
        "data_pipeline": [
            ("W", "workers"), ("P", "prefetch"), ("B", "batch_size"), ("S", "shuffle_buffer"),
            ("C", "cache_size_mb"), ("\\kappa", "compression"), ("\\mathrm{seconds/epoch}", "measured pipeline time per epoch"),
        ],
        "reinforcement_learning": [
            ("\\eta", "learning_rate"), ("\\gamma", "gamma"), ("\\lambda", "gae_lambda"),
            ("\\epsilon", "clip_range"), ("H", "rollout_steps"), ("R", "epochs"),
            ("\\mathbb{E}[R]", "expected episodic return"),
        ],
        "speech_recognition": [
            ("\\eta", "learning_rate"), ("E", "epochs"), ("B", "batch_size"), ("M", "mel_bins"),
            ("H", "hidden"), ("d", "dropout"), ("\\mathrm{WER}", "word error rate"),
        ],
    }


def _parameter_lookup(family: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {str(spec["name"]): spec for spec in family.get("parameters", [])}


def _format_symbols(entries: Sequence[Sequence[str]], family: Dict[str, Any]) -> list[Dict[str, str]]:
    lookup = _parameter_lookup(family)
    formatted: list[Dict[str, str]] = []
    for entry in entries:
        symbol, meaning = str(entry[0]), str(entry[1])
        if meaning in lookup:
            spec = lookup[meaning]
            kind = str(spec.get("type") or spec.get("kind") or "")
            if kind == "choice":
                bounds = "choices: " + ", ".join(str(value) for value in spec.get("values", []))
            else:
                bounds = f"{spec.get('low', '')} to {spec.get('high', '')}"
            meaning = f"{meaning} (decision variable; {bounds}; default {spec.get('default', '')})"
        formatted.append({"symbol": symbol, "name": meaning})
    return formatted


def _example_text(examples: Sequence[Dict[str, Any]], kind: str, fallback: str) -> str:
    for item in examples:
        if isinstance(item, dict) and item.get("kind") == kind and str(item.get("text", "")).strip():
            return str(item["text"]).strip()
    return fallback


def _describe() -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    metadata = _formula_examples()
    docs = _test_docs()
    legacy_symbols = _legacy_formula_symbols()
    for name, family in _families().items():
        extra = metadata.get(name, {})
        details = docs.get(name, {})
        examples = _enrich_examples(name, family, extra.get("examples", []))
        title = str(family["title"])
        data_text = str(details.get("data") or _example_text(examples, "dataset", "Synthetic data generated locally."))
        model_text = str(details.get("model") or _example_text(examples, "model_summary", "Deterministic evaluator."))
        for item in examples:
            if not isinstance(item, dict):
                continue
            if item.get("kind") == "dataset" and details.get("data"):
                item["text"] = data_text
            elif item.get("kind") == "model_summary" and details.get("model"):
                item["text"] = model_text
        symbol_rows = details.get("formula_symbols") or legacy_symbols.get(name, [])
        if symbol_rows:
            formula_symbols = _format_symbols(symbol_rows, family)
        else:
            formula_symbols = extra.get("formula_symbols", [])
        result[name] = {
            "title": title,
            "description": str(details.get("description") or f"{title} benchmark case."),
            "auto_groups": family["auto_groups"],
            "parameters": family["parameters"],
            "parameter_defaults": {str(spec["name"]): spec.get("default") for spec in family["parameters"]},
            "formula": details.get("formula") or extra.get("formula", "") or _auto_formula(name, family),
            "formula_symbols": formula_symbols,
            "test_protocol": [
                "Decision vector p = every parameter listed in the table below, with its exact bounds, choices and default.",
                f"Data: {data_text}",
                f"Model / measurement: {model_text}",
                "Score: use the evaluator output exactly as printed. The formula below defines the objective; the matching result name gives the direction (min or max).",
                "Repeat: every optimizer uses the same seed(s), evaluation budget and fixed SOBOL start. AUTO records the running best after every trial and applies the common normalization and ranking rules shown above.",
            ],
            "examples": examples,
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
