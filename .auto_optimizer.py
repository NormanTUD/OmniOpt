"""Runtime measurements and dynamic algorithm selection for OmniOpt.

The module is deliberately self contained: OmniOpt loads it through
``importlib`` just like the other hidden helper modules.  It never changes
existing behaviour unless ``--model AUTO`` is used.

The important idea is that every batch is measured at the same *measurement
site* (same parameter names, kinds and result names).  All metrics are
therefore comparable over the whole run.  The module turns those measurements
into a small number of practical problem groups and ranks the algorithms that
OmniOpt already supports.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_scipy_ndimage: Any
try:  # Optional speed-up; the fallback below is dependency free.
    from scipy import ndimage as _scipy_ndimage_import
    _scipy_ndimage = _scipy_ndimage_import
except Exception:
    _scipy_ndimage = None


AO_VERSION = 1
AO_DEFAULT_TOOLS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), ".tools")
AO_DEFAULTS_FILENAME = "auto_optimizer_defaults.json"
AO_LEARNING_FILENAME = "auto_optimizer_learning.json"
AO_DECISION_FILENAME = "decision" + ".csv"
AO_METRICS_FILENAME = "metrics" + ".json" + "l"
AO_DECISION_JSONL_FILENAME = "decision" + ".json" + "l"

AO_SPECIAL_COLUMNS = {
    "arm_name",
    "generation_method",
    "generation_node",
    "trial_index",
    "trial_status",
    "idxs",
    "start_time",
    "end_time",
    "run_time",
    "exit_code",
    "program_string",
    "signal",
    "hostname",
    "submit_time",
    "queue_time",
    "metric_name",
    "mean",
    "sem",
    "worker_generator_uuid",
    "runtime",
    "status",
}

AO_DEFAULT_GROUPS = [
    "cheap_local",
    "expensive_hpc",
    "high_dimensional",
    "sparse_high_dimensional",
    "smooth_low_dimensional",
    "multi_modal",
    "noisy",
    "discrete_combinatorial",
    "multi_objective",
    "many_objective",
    "llm_hyperparameters",
    "llm_serving",
    "retrieval_embedding",
    "data_pipeline",
    "reinforcement_learning",
    "speech_audio",
    "graph_learning",
    "neural_network_training",
    "simulation_3d",
    "high_dimensional_simulation",
    "near_zero_heavy",
    "plateau_or_stagnation",
    "time_series_forecasting",
    "image_segmentation",
    "generative_modeling",
    "recommender_systems",
    "anomaly_detection",
    "causal_inference",
    "constrained_optimization",
    "scheduling_combinatorial",
    "molecular_materials",
    "bioinformatics",
    "climate_energy",
    "federated_learning",
    "feature_selection",
    "multi_fidelity",
    "uncertainty_quantification",
]

AO_STAGE_BUCKETS = (
    ("0-10", 0.10),
    ("10-30", 0.30),
    ("30-60", 0.60),
    ("60-100", 1.00),
)


@dataclass
class AOObservation:
    """One completed trial with raw parameters and numeric results."""

    params: Dict[str, Any]
    results: Dict[str, float]
    generation_node: str = ""
    run_time: float = 0.0
    queue_time: float = 0.0
    trial_index: int = -1


@dataclass
class AODecision:
    """A fully explainable selection decision for one generation batch."""

    batch_index: int
    timestamp: str
    site_signature: str
    measurement_site: Dict[str, Any]
    n_observations: int
    completed_jobs: int
    fixed_sobol_steps: int
    selected_model: str
    previous_model: str
    top_group: str
    groups: Dict[str, float]
    metrics: Dict[str, Any]
    recommendations: List[Dict[str, Any]]
    explanation: List[str]
    labels: List[str]
    changed_model: bool
    progress_fraction: float = 0.0
    stage: str = ""
    status: str = "ok"


def _ao_state_tools_dir() -> str:
    """Resolve the tools directory lazily so module imports stay side effect free."""
    return auto_get_tools_dir()


@dataclass
class AOState:
    """Small state holder used by the runtime integration and by tests."""

    tools_dir: str = field(default_factory=_ao_state_tools_dir)
    defaults_path: Optional[str] = None
    batch_index: int = 0
    last_decision: Optional[AODecision] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    overrides: Dict[str, Any] = field(default_factory=dict)
    _defaults: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def decide(
        self,
        observations: Sequence[AOObservation],
        result_names: Sequence[str],
        parameter_names: Sequence[str],
        minimize_flags: Optional[Dict[str, bool]] = None,
        completed_jobs: int = 0,
        fixed_sobol_steps: int = 0,
        current_model: str = "",
        progress_fraction: float = 0.0,
    ) -> AODecision:
        """Measure, classify and choose a model for the next batch."""
        defaults = self.get_defaults()
        decision = auto_build_decision(
            observations=observations,
            result_names=result_names,
            parameter_names=parameter_names,
            minimize_flags=minimize_flags,
            completed_jobs=completed_jobs,
            fixed_sobol_steps=fixed_sobol_steps,
            current_model=current_model,
            batch_index=self.batch_index,
            defaults=defaults,
            site_signature=auto_site_signature(observations, result_names, parameter_names),
            progress_fraction=progress_fraction,
        )
        self.last_decision = decision
        self.history.append(asdict(decision))
        self.batch_index += 1
        return decision

    def get_defaults(self) -> Dict[str, Any]:
        """Load the editable defaults once per state object."""
        if self._defaults is None:
            self._defaults = auto_apply_overrides(auto_load_defaults(self.defaults_path), self.overrides)
        return self._defaults

    def set_overrides(self, overrides: Dict[str, Any]) -> None:
        """Replace the per-run overrides and force a fresh defaults load."""
        self.overrides = dict(overrides)
        self._defaults = auto_apply_overrides(auto_load_defaults(self.defaults_path), self.overrides)

    def record(self, decision: AODecision) -> None:
        """Persist a decision and its metrics in the configured output folder."""
        auto_write_decision(decision, self.tools_dir)
        auto_write_metrics(decision, self.tools_dir)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def auto_get_tools_dir(path: Optional[str] = None) -> str:
    """Return the developer directory for defaults, learning and aggregate indexes."""
    if path:
        return path
    return os.environ.get("OMNIOPT_AUTO_OPTIMIZER_TOOLS_DIR", AO_DEFAULT_TOOLS_DIR)


def auto_uses_developer_config(defaults_path: Optional[str] = None) -> bool:
    """Return True when a developer explicitly selects AUTO's decision files."""
    if defaults_path:
        return True
    for name in (
        "OMNIOPT_AUTO_OPTIMIZER_DEFAULTS",
        "OMNIOPT_AUTO_OPTIMIZER_TOOLS_DIR",
        "OMNIOPT_AUTO_OPTIMIZER_LEARNING",
    ):
        if os.environ.get(name):
            return True
    return False


def auto_developer_output_dir(defaults_path: Optional[str] = None) -> str:
    """Return where developer-mode decision files live, next to the chosen config."""
    tools_override = os.environ.get("OMNIOPT_AUTO_OPTIMIZER_TOOLS_DIR")
    if tools_override:
        return tools_override
    selected = defaults_path or os.environ.get("OMNIOPT_AUTO_OPTIMIZER_DEFAULTS")
    if selected:
        return os.path.dirname(os.path.abspath(selected))
    return auto_get_tools_dir()


def auto_defaults_path(path: Optional[str] = None) -> str:
    """Return the defaults JSON path, honoring an optional override."""
    if path:
        return path
    override = os.environ.get("OMNIOPT_AUTO_OPTIMIZER_DEFAULTS")
    if override:
        return override
    return os.path.join(auto_get_tools_dir(), AO_DEFAULTS_FILENAME)


def auto_learning_path(defaults_path: Optional[str] = None) -> str:
    """Return the measured learning file that sits next to the defaults."""
    override = os.environ.get("OMNIOPT_AUTO_OPTIMIZER_LEARNING")
    if override:
        return override
    return os.path.join(os.path.dirname(auto_defaults_path(defaults_path)), AO_LEARNING_FILENAME)


def _ao_merge_learning_defaults(defaults: Dict[str, Any], learning_path: str) -> Dict[str, Any]:
    """Overlay measured group/model scores from explicit benchmark runs."""
    try:
        with open(learning_path, mode="r", encoding="utf-8") as handle:
            learning = json.load(handle)
    except (OSError, ValueError):
        return defaults
    if not isinstance(learning, dict):
        return defaults
    learned_groups = learning.get("groups")
    if not isinstance(learned_groups, dict):
        return defaults
    groups = defaults.setdefault("groups", {})
    if not isinstance(groups, dict):
        return defaults
    for group, model_scores in learned_groups.items():
        if not isinstance(model_scores, dict):
            continue
        target = groups.setdefault(str(group), {})
        if not isinstance(target, dict):
            target = {}
            groups[str(group)] = target
        for model, score in model_scores.items():
            try:
                numeric = float(score)
            except (TypeError, ValueError):
                continue
            if math.isfinite(numeric):
                target[str(model)] = max(0.0, min(1.0, numeric))
    real_scores = learning.get("real_run_group_model_scores")
    if isinstance(real_scores, dict):
        for group, model_stats in real_scores.items():
            target = groups.setdefault(str(group), {})
            if not isinstance(target, dict):
                target = {}
                groups[str(group)] = target
            if not isinstance(model_stats, dict):
                continue
            for model, stats in model_stats.items():
                if not isinstance(stats, dict):
                    continue
                score = stats.get("score")
                if isinstance(score, (int, float)) and math.isfinite(float(score)):
                    numerical_score = max(0.0, min(1.0, float(score)))
                    model_name = str(model)
                    if model_name in target:
                        weight = min(5.0, max(1.0, float(stats.get("count", 1) or 1)))
                        target[model_name] = (target[model_name] * 5.0 + numerical_score * weight) / (5.0 + weight)
                    else:
                        target[model_name] = numerical_score
    defaults["learning"] = {
        "source": learning_path,
        "meta_run_id": learning.get("meta_run_id", ""),
        "meta_run_name": learning.get("meta_run_name", ""),
        "generated_at": learning.get("generated_at", ""),
        "score_mode": learning.get("score_mode", ""),
        "best_model_by_group": learning.get("best_model_by_group", {}),
        "stage_groups": learning.get("stage_groups", {}),
        "stage_best_model_by_group": learning.get("stage_best_model_by_group", {}),
        "difficulty_model_scores": learning.get("difficulty_model_scores", {}),
        "real_run_group_model_scores": learning.get("real_run_group_model_scores", {}),
        "real_run_count": len(learning.get("real_runs", [])) if isinstance(learning.get("real_runs"), list) else 0,
    }
    return defaults


def _ao_safe_float(value: Any) -> Optional[float]:
    """Convert a scalar to float, accepting numeric strings and complex parts."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if math.isfinite(number):
            return number
        return None
    if isinstance(value, str):
        text = value.strip().strip("()")
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _ao_safe_int(value: Any, default: int = -1) -> int:
    """Convert a scalar to int without raising."""
    number = _ao_safe_float(value)
    if number is None:
        return default
    return int(number)


def _ao_mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean or zero for an empty sequence."""
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _ao_std(values: Sequence[float]) -> float:
    """Return the population standard deviation or zero."""
    if len(values) < 2:
        return 0.0
    return float(statistics.pstdev(values))


def _ao_safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide without producing inf or NaN."""
    if denominator == 0 or not math.isfinite(denominator):
        return default
    result = numerator / denominator
    if not math.isfinite(result):
        return default
    return float(result)


def _ao_clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a value into a closed interval."""
    return float(max(low, min(high, value)))


def _ao_replace_nan(value: Any) -> Any:
    """Recursively replace NaN and infinity with JSON safe values."""
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return 0.0
    if isinstance(value, dict):
        return {str(k): _ao_replace_nan(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_ao_replace_nan(v) for v in value]
    return value


def _ao_quantile(values: Sequence[float], quantile: float) -> float:
    """Return a percentile and fall back to zero for empty input."""
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=float), _ao_clamp(quantile)))


def _ao_pearson(x_values: Sequence[float], y_values: Sequence[float]) -> float:
    """Return Pearson correlation, or zero when it is undefined."""
    if len(x_values) < 3 or len(x_values) != len(y_values):
        return 0.0
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return 0.0
    corr = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(corr):
        return 0.0
    return corr


# ---------------------------------------------------------------------------
# Reading observations
# ---------------------------------------------------------------------------


def auto_read_result_names(records: Sequence[Dict[str, Any]], parameter_names: Sequence[str]) -> List[str]:
    """Infer result columns from trial records when no names were supplied."""
    names: List[str] = []
    for record in records:
        for key in record:
            if key in AO_SPECIAL_COLUMNS:
                continue
            if key in parameter_names:
                continue
            if key.startswith("OO_Info_"):
                continue
            if key not in names and _ao_safe_float(record.get(key)) is not None:
                names.append(key)
    return names


def auto_parse_observation_record(
    record: Dict[str, Any],
    result_names: Sequence[str],
    parameter_names: Sequence[str],
) -> Optional[AOObservation]:
    """Turn one dataframe/CSV record into an observation if it is usable."""
    status = str(record.get("trial_status", "") or "").upper()
    if status and status != "COMPLETED":
        return None

    results: Dict[str, float] = {}
    for name in result_names:
        value = _ao_safe_float(record.get(name))
        if value is not None:
            results[name] = value
    if not results:
        return None

    params: Dict[str, Any] = {}
    for name in parameter_names:
        value = record.get(name)
        if value is not None and str(value) != "" and str(value).lower() != "nan":
            params[name] = value
    if not params:
        return None

    return AOObservation(
        params=params,
        results=results,
        generation_node=str(record.get("generation_node", "") or ""),
        run_time=_ao_safe_float(record.get("run_time")) or 0.0,
        queue_time=_ao_safe_float(record.get("queue_time")) or 0.0,
        trial_index=_ao_safe_int(record.get("trial_index"), -1),
    )


def auto_observations_from_records(
    records: Sequence[Dict[str, Any]],
    result_names: Optional[Sequence[str]] = None,
    parameter_names: Optional[Sequence[str]] = None,
) -> List[AOObservation]:
    """Parse a list of records, inferring missing column names if needed."""
    if not records:
        return []
    param_names = list(parameter_names or [])
    if not param_names:
        for key in records[0]:
            if key in AO_SPECIAL_COLUMNS:
                continue
            if key.startswith("OO_Info_"):
                continue
            if _ao_safe_float(records[0].get(key)) is None:
                continue
            param_names.append(key)
    res_names = list(result_names or []) or auto_read_result_names(records, param_names)
    observations: List[AOObservation] = []
    for record in records:
        parsed = auto_parse_observation_record(record, res_names, param_names)
        if parsed is not None:
            observations.append(parsed)
    return observations


def auto_observations_from_csv(
    csv_path: str,
    result_names: Optional[Sequence[str]] = None,
    parameter_names: Optional[Sequence[str]] = None,
) -> List[AOObservation]:
    """Read observations from a results CSV file."""
    if not csv_path or not os.path.exists(csv_path):
        return []
    try:
        with open(csv_path, mode="r", encoding="utf-8", newline="") as handle:
            records = list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return []
    return auto_observations_from_records(records, result_names, parameter_names)


# ---------------------------------------------------------------------------
# Measurement site and design matrix
# ---------------------------------------------------------------------------


def _ao_parameter_values(observations: Sequence[AOObservation], name: str) -> List[Any]:
    """Collect non-empty values for one parameter."""
    values: List[Any] = []
    for observation in observations:
        if name in observation.params:
            value = observation.params[name]
            if value is not None and str(value) != "":
                values.append(value)
    return values


def auto_infer_parameter_kinds(
    observations: Sequence[AOObservation],
    parameter_names: Sequence[str],
) -> Dict[str, str]:
    """Return float, int or choice for every parameter."""
    kinds: Dict[str, str] = {}
    for name in parameter_names:
        values = _ao_parameter_values(observations, name)
        numeric = [_ao_safe_float(value) for value in values]
        if values and all(value is not None for value in numeric):
            integral = all(float(value).is_integer() for value in numeric if value is not None)
            kinds[name] = "int" if integral else "float"
        else:
            kinds[name] = "choice"
    return kinds


def auto_parameter_bounds(
    observations: Sequence[AOObservation],
    parameter_names: Sequence[str],
) -> Dict[str, Any]:
    """Return numeric bounds or the sorted choices for every parameter."""
    bounds: Dict[str, Any] = {}
    for name in parameter_names:
        values = _ao_parameter_values(observations, name)
        numeric = [_ao_safe_float(value) for value in values]
        if values and all(value is not None for value in numeric):
            numbers = [float(value) for value in numeric if value is not None]
            bounds[name] = [min(numbers), max(numbers)]
        else:
            bounds[name] = sorted({str(value) for value in values})
    return bounds


def auto_site_signature(
    observations: Sequence[AOObservation],
    result_names: Sequence[str],
    parameter_names: Sequence[str],
) -> str:
    """Build a stable signature so only identical measurement sites compare."""
    payload = {
        "parameter_names": list(parameter_names),
        "result_names": list(result_names),
        "parameter_kinds": auto_infer_parameter_kinds(observations, parameter_names),
        "parameter_bounds": auto_parameter_bounds(observations, parameter_names),
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:16]


def auto_build_measurement_site(
    observations: Sequence[AOObservation],
    result_names: Sequence[str],
    parameter_names: Sequence[str],
) -> Dict[str, Any]:
    """Return the human and machine readable description of the site."""
    return {
        "signature": auto_site_signature(observations, result_names, parameter_names),
        "parameter_names": list(parameter_names),
        "result_names": list(result_names),
        "parameter_kinds": auto_infer_parameter_kinds(observations, parameter_names),
        "parameter_bounds": auto_parameter_bounds(observations, parameter_names),
        "n_parameters": len(parameter_names),
        "n_objectives": len(result_names),
    }


def _ao_encode_column(values: Sequence[Any]) -> List[float]:
    """Encode numeric values directly and categorical values by rank."""
    numeric = [_ao_safe_float(value) for value in values]
    if all(value is not None for value in numeric):
        return [float(value) for value in numeric if value is not None]
    categories = sorted({str(value) for value in values})
    mapping = {value: index for index, value in enumerate(categories)}
    return [float(mapping.get(str(value), -1.0)) for value in values]


def _ao_design_matrix(
    observations: Sequence[AOObservation],
    parameter_names: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Build a numeric matrix with one column per parameter."""
    columns: List[List[float]] = []
    used_names: List[str] = []
    for name in parameter_names:
        values = _ao_parameter_values(observations, name)
        if len(values) != len(observations):
            continue
        columns.append(_ao_encode_column(values))
        used_names.append(name)
    if not columns:
        return np.zeros((len(observations), 0), dtype=float), []
    return np.asarray(columns, dtype=float).T, used_names


def _ao_standardize(matrix: np.ndarray) -> np.ndarray:
    """Standardize every column and keep zero columns finite."""
    if matrix.size == 0:
        return matrix
    mean = np.nanmean(matrix, axis=0)
    std = np.nanstd(matrix, axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return (matrix - mean) / std


def _ao_objective_values(
    observations: Sequence[AOObservation],
    result_name: str,
    minimize: bool,
) -> List[float]:
    """Return objective values where lower is always better."""
    sign = 1.0 if minimize else -1.0
    values: List[float] = []
    for observation in observations:
        value = observation.results.get(result_name)
        if value is not None:
            values.append(sign * float(value))
    return values


def _ao_cap_rows(
    matrix: np.ndarray,
    values: Sequence[float],
    observations: Sequence[AOObservation],
    cap: int = 400,
) -> Tuple[np.ndarray, List[float], List[AOObservation]]:
    """Deterministically cap very large samples for quadratic analysis."""
    count = matrix.shape[0]
    if count <= cap:
        return matrix, list(values), list(observations)
    indices = np.linspace(0, count - 1, cap).astype(int)
    capped_obs = [observations[int(index)] for index in indices]
    return matrix[indices], [values[int(index)] for index in indices], capped_obs


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _ao_distribution_metrics(values: Sequence[float]) -> Dict[str, float]:
    """Distribution, near-zero mass and outlier statistics for one vector."""
    if not values:
        return {}
    array = np.asarray(values, dtype=float)
    abs_array = np.abs(array)
    scale = float(np.max(abs_array)) if abs_array.size else 0.0
    near_zero_abs = float(np.mean(abs_array <= 1e-9))
    near_zero_rel = float(np.mean(abs_array <= max(1e-9, 1e-6 * scale)))
    spread = float(np.max(array) - np.min(array)) if array.size else 0.0
    near_zero_range = float(np.mean(abs_array <= max(1e-9, 1e-3 * spread)))
    outliers = float(np.mean(np.abs(array - np.mean(array)) > 3.0 * (np.std(array) + 1e-12)))
    unique_ratio = _ao_safe_div(float(len(np.unique(array))), float(array.size))
    return {
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array)),
        "q10": _ao_quantile(array.tolist(), 0.10),
        "q90": _ao_quantile(array.tolist(), 0.90),
        "near_zero_fraction": near_zero_rel,
        "near_zero_absolute_fraction": near_zero_abs,
        "near_zero_range_fraction": near_zero_range,
        "outlier_fraction": outliers,
        "unique_ratio": unique_ratio,
        "coefficient_of_variation": _ao_safe_div(float(np.std(array)), abs(float(np.mean(array)))),
    }


def _ao_parameter_metrics(
    observations: Sequence[AOObservation],
    parameter_names: Sequence[str],
) -> Dict[str, Any]:
    """Per-parameter and aggregate sparsity information."""
    kinds = auto_infer_parameter_kinds(observations, parameter_names)
    per_parameter: Dict[str, Any] = {}
    near_zero_total = 0.0
    unique_total = 0.0
    numeric_count = 0
    for name in parameter_names:
        values = _ao_parameter_values(observations, name)
        numeric = [_ao_safe_float(value) for value in values]
        if values and all(value is not None for value in numeric):
            numbers = [float(value) for value in numeric if value is not None]
            stats = _ao_distribution_metrics(numbers)
            per_parameter[name] = {"kind": kinds[name], **stats}
            near_zero_total += stats.get("near_zero_fraction", 0.0)
            unique_total += stats.get("unique_ratio", 0.0)
            numeric_count += 1
        else:
            unique_ratio = _ao_safe_div(float(len(set(map(str, values)))), float(len(values)))
            per_parameter[name] = {
                "kind": "choice",
                "categories": sorted({str(value) for value in values}),
                "unique_ratio": unique_ratio,
            }
            unique_total += unique_ratio
    total = max(1, len(parameter_names))
    return {
        "kinds": kinds,
        "per_parameter": per_parameter,
        "near_zero_fraction": near_zero_total / total,
        "unique_ratio": unique_total / total,
        "numeric_fraction": numeric_count / total,
        "choice_fraction": 1.0 - (numeric_count / total),
        "integer_fraction": sum(1 for kind in kinds.values() if kind == "int") / total,
    }


def _ao_effective_dimension(matrix: np.ndarray) -> float:
    """Participation ratio of the standardized design matrix spectrum."""
    if matrix.size == 0 or matrix.shape[1] == 0:
        return 0.0
    standardized = _ao_standardize(matrix)
    try:
        singular = np.linalg.svd(standardized, compute_uv=False)
    except np.linalg.LinAlgError:
        return 0.0
    energy = singular ** 2
    denominator = float(np.sum(energy ** 2))
    if denominator == 0.0:
        return 0.0
    return float((float(np.sum(energy)) ** 2) / denominator)


def _ao_pairwise_distances(matrix: np.ndarray) -> np.ndarray:
    """Return the full Euclidean distance matrix."""
    if matrix.shape[0] == 0:
        return np.zeros((0, 0), dtype=float)
    diff = matrix[:, None, :] - matrix[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def _ao_knn(distances: np.ndarray, k: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Return nearest-neighbor indices and distances, excluding self."""
    count = distances.shape[0]
    if count < 2:
        return np.zeros((count, 0), dtype=int), np.zeros((count, 0), dtype=float)
    neighbours = min(k, count - 1)
    working = distances.copy()
    np.fill_diagonal(working, np.inf)
    order = np.argsort(working, axis=1)[:, :neighbours]
    return order, np.take_along_axis(working, order, axis=1)


def _ao_moran_i(values: np.ndarray, distances: np.ndarray, indices: np.ndarray) -> float:
    """Spatial autocorrelation over the k-nearest-neighbor graph."""
    count = values.shape[0]
    if count < 3 or indices.shape[1] == 0:
        return 0.0
    centred = values - float(np.mean(values))
    weights = 1.0 / (distances + 1e-9)
    rows = np.repeat(np.arange(count), indices.shape[1])
    cols = indices.reshape(-1)
    weight_values = weights.reshape(-1)
    numerator = float(np.sum(weight_values * centred[rows] * centred[cols]))
    denominator = float(np.sum(centred ** 2))
    weight_sum = float(np.sum(weight_values))
    if denominator == 0.0 or weight_sum == 0.0:
        return 0.0
    return _ao_clamp((count / weight_sum) * (numerator / denominator), -1.0, 1.0)


def _ao_roughness(values: np.ndarray, distances: np.ndarray, indices: np.ndarray) -> float:
    """Residual size after inverse-distance neighbor smoothing."""
    count = values.shape[0]
    if count < 3 or indices.shape[1] == 0:
        return 0.0
    weights = 1.0 / (distances + 1e-9)
    neighbour_values = values[indices]
    predicted = np.sum(weights * neighbour_values, axis=1) / np.sum(weights, axis=1)
    residual = values - predicted
    return _ao_safe_div(float(np.std(residual)), float(np.std(values)) + 1e-12)


def _ao_local_minima(values: np.ndarray, indices: np.ndarray) -> int:
    """Count points that are better than all of their neighbors."""
    if indices.shape[1] == 0:
        return 0
    neighbour_values = values[indices]
    return int(np.sum(values < np.min(neighbour_values, axis=1)))


def _ao_landscape_metrics(
    matrix: np.ndarray,
    values: Sequence[float],
    knn_neighbors: int = 6,
) -> Dict[str, Any]:
    """Practical smoothness, noise and nearest-neighbor statistics."""
    array = np.asarray(values, dtype=float)
    distances = _ao_pairwise_distances(matrix)
    indices, knn_distances = _ao_knn(distances, max(2, knn_neighbors))
    neighbour_values = array[indices] if indices.size else np.zeros((array.size, 0))
    gaps = np.abs(array[:, None] - neighbour_values) if neighbour_values.size else np.zeros((array.size, 0))
    duplicate_mask = knn_distances <= 1e-12
    duplicate_count = int(np.sum(duplicate_mask))
    duplicate_gap = float(np.mean(gaps[duplicate_mask])) if duplicate_count else 0.0
    positive_distances = knn_distances[knn_distances > 0]
    return {
        "moran_i": _ao_moran_i(array, knn_distances, indices),
        "roughness": _ao_roughness(array, knn_distances, indices),
        "local_minima": _ao_local_minima(array, indices),
        "local_minima_ratio": _ao_safe_div(float(_ao_local_minima(array, indices)), float(array.size)),
        "neighbour_loss_gap": float(np.mean(gaps)) if gaps.size else 0.0,
        "duplicate_fraction": _ao_safe_div(float(duplicate_count), float(max(1, gaps.size))),
        "duplicate_loss_gap": duplicate_gap,
        "median_nn_distance": float(np.median(positive_distances)) if positive_distances.size else 0.0,
        "noise_ratio": _ao_safe_div(duplicate_gap + float(np.mean(gaps)) * 0.1, float(np.std(array)) + 1e-12),
    }


def _ao_label_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Label connected cells in a boolean mask."""
    if _scipy_ndimage is not None:
        labels, count = _scipy_ndimage.label(mask)
        return labels, int(count)
    labels = np.zeros(mask.shape, dtype=int)
    count = 0
    rows, cols = mask.shape
    for row in range(rows):
        for col in range(cols):
            if not mask[row, col] or labels[row, col] != 0:
                continue
            count += 1
            stack = [(row, col)]
            labels[row, col] = count
            while stack:
                current_row, current_col = stack.pop()
                for delta_row, delta_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    next_row = current_row + delta_row
                    next_col = current_col + delta_col
                    if 0 <= next_row < rows and 0 <= next_col < cols:
                        if mask[next_row, next_col] and labels[next_row, next_col] == 0:
                            labels[next_row, next_col] = count
                            stack.append((next_row, next_col))
    return labels, count


def _ao_touches_border(labels: np.ndarray, label: int) -> bool:
    """True if a label occurs on the outer border of the grid."""
    if np.any(labels[0, :] == label):
        return True
    if np.any(labels[-1, :] == label):
        return True
    if np.any(labels[:, 0] == label):
        return True
    if np.any(labels[:, -1] == label):
        return True
    return False


def _ao_count_holes(mask: np.ndarray) -> int:
    """Count enclosed background components (first Betti number in 2D)."""
    if mask.size == 0:
        return 0
    background_labels, count = _ao_label_components(~mask)
    holes = 0
    for label in range(1, count + 1):
        if not _ao_touches_border(background_labels, label):
            holes += 1
    return holes


def _ao_fill_grid(grid_values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill empty grid cells from nearest known neighbors for stable shape metrics."""
    filled = grid_values.astype(float).copy()
    known = valid.copy()
    if not known.any():
        return np.zeros_like(filled)
    fallback = float(np.max(filled[known]))
    for _ in range(max(grid_values.shape)):
        if known.all():
            break
        neighbour_sum = np.zeros_like(filled)
        neighbour_count = np.zeros_like(filled)
        for shift_row, shift_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rolled_known = np.roll(known, (shift_row, shift_col), axis=(0, 1)).astype(float)
            rolled_values = np.roll(filled, (shift_row, shift_col), axis=(0, 1))
            neighbour_sum += rolled_values * rolled_known
            neighbour_count += rolled_known
        update = (~known) & (neighbour_count > 0)
        if not update.any():
            break
        filled[update] = neighbour_sum[update] / neighbour_count[update]
        known[update] = True
    filled[~known] = fallback
    return filled


def _ao_smooth_grid(values: np.ndarray) -> np.ndarray:
    """A small box filter that keeps broad basins but removes single-cell spikes."""
    padded = np.pad(values, 1, mode="edge")
    total = np.zeros_like(values)
    for shift_row in range(3):
        for shift_col in range(3):
            total += padded[shift_row:shift_row + values.shape[0], shift_col:shift_col + values.shape[1]]
    return total / 9.0


def _ao_count_grid_minima(values: np.ndarray) -> int:
    if values.shape[0] < 3 or values.shape[1] < 3:
        return 0
    smoothed = _ao_smooth_grid(values)
    center = smoothed[1:-1, 1:-1]
    lower = np.ones_like(center, dtype=bool)
    for shift_row in (-1, 0, 1):
        for shift_col in (-1, 0, 1):
            if shift_row == 0 and shift_col == 0:
                continue
            neighbour = smoothed[1 + shift_row:smoothed.shape[0] - 1 + shift_row,
                                 1 + shift_col:smoothed.shape[1] - 1 + shift_col]
            lower &= center < neighbour
    return int(np.count_nonzero(lower))


def _ao_topology_metrics(
    matrix: np.ndarray,
    values: Sequence[float],
    resolution: int = 22,
) -> Dict[str, Any]:
    """Approximate component and hole curves on a 2D projection."""
    count = len(values)
    if count < 4:
        return {"betti_curve": [], "max_components": 0, "max_holes": 0, "mean_holes": 0.0}
    array = np.asarray(values, dtype=float)
    projection = _ao_project_2d(matrix)
    grid_values, valid = _ao_grid_projection(projection, array, resolution)
    filled = _ao_fill_grid(grid_values, valid)
    thresholds = [float(np.quantile(array, quantile)) for quantile in (0.1, 0.25, 0.5, 0.75, 0.9)]
    curve: List[Dict[str, float]] = []
    for threshold in thresholds:
        mask = filled <= threshold
        _, components = _ao_label_components(mask)
        holes = _ao_count_holes(mask)
        curve.append(
            {
                "threshold": threshold,
                "components": float(components),
                "holes": float(holes),
            }
        )
    components_values = [entry["components"] for entry in curve]
    holes_values = [entry["holes"] for entry in curve]
    return {
        "betti_curve": curve,
        "max_components": int(max(components_values, default=0)),
        "max_holes": int(max(holes_values, default=0)),
        "mean_holes": _ao_mean(holes_values),
        "mean_components": _ao_mean(components_values),
        "grid_local_minima": _ao_count_grid_minima(filled),
    }


def _ao_project_2d(matrix: np.ndarray) -> np.ndarray:
    """Project the standardized design matrix to two dimensions."""
    if matrix.shape[0] == 0:
        return np.zeros((0, 2), dtype=float)
    standardized = _ao_standardize(matrix)
    if standardized.shape[1] == 0:
        return np.zeros((standardized.shape[0], 2), dtype=float)
    if standardized.shape[1] == 1:
        return np.column_stack([standardized[:, 0], np.zeros(standardized.shape[0])])
    try:
        u_matrix, singular, _ = np.linalg.svd(standardized, full_matrices=False)
        return u_matrix[:, :2] * singular[:2]
    except np.linalg.LinAlgError:
        return standardized[:, :2]


def _ao_grid_projection(
    projection: np.ndarray,
    values: np.ndarray,
    resolution: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bin values on a regular grid, using the minimum per cell."""
    if projection.shape[0] == 0:
        return np.zeros((resolution, resolution)), np.zeros((resolution, resolution), dtype=bool)
    x_values = projection[:, 0]
    y_values = projection[:, 1] if projection.shape[1] > 1 else np.zeros(projection.shape[0])
    x_min, x_max = float(np.min(x_values)), float(np.max(x_values))
    y_min, y_max = float(np.min(y_values)), float(np.max(y_values))
    x_span = x_max - x_min if x_max > x_min else 1.0
    y_span = y_max - y_min if y_max > y_min else 1.0
    x_bins = np.clip(((x_values - x_min) / x_span * (resolution - 1)).astype(int), 0, resolution - 1)
    y_bins = np.clip(((y_values - y_min) / y_span * (resolution - 1)).astype(int), 0, resolution - 1)
    grid_values = np.full((resolution, resolution), np.inf, dtype=float)
    np.minimum.at(grid_values, (y_bins, x_bins), values)
    valid = np.isfinite(grid_values)
    grid_values = np.where(valid, grid_values, float(np.max(values)) + 1.0)
    return grid_values, valid


# ---------------------------------------------------------------------------
# Full metric bundle
# ---------------------------------------------------------------------------


def _ao_algorithm_performance(
    observations: Sequence[AOObservation],
    result_names: Sequence[str],
    minimize_flags: Dict[str, bool],
) -> Dict[str, Any]:
    """Learn which model actually worked best in this run so far."""
    if not observations or not result_names:
        return {}
    primary = result_names[0]
    minimize = minimize_flags.get(primary, True)
    raw = [observation.results.get(primary) for observation in observations]
    numeric = [value for value in raw if value is not None]
    if len(numeric) < 2:
        return {}
    low = min(numeric)
    high = max(numeric)
    span = high - low if high > low else 1.0
    by_model: Dict[str, List[float]] = defaultdict(list)
    for observation in observations:
        value = observation.results.get(primary)
        if value is None:
            continue
        oriented = value if minimize else -value
        low_oriented = low if minimize else -high
        span_oriented = span
        normalized = _ao_clamp((oriented - low_oriented) / span_oriented)
        by_model[observation.generation_node or "unknown"].append(normalized)
    result: Dict[str, Any] = {}
    for model, values in by_model.items():
        result[model] = {
            "count": len(values),
            "mean_norm": _ao_mean(values),
            "best_norm": min(values),
        }
    return result


def _ao_progress_metrics(values: Sequence[float]) -> Dict[str, float]:
    """Progress, plateau length and recent improvement of best-so-far."""
    if not values:
        return {}
    array = np.asarray(values, dtype=float)
    best = np.minimum.accumulate(array)
    initial = float(best[0])
    final = float(best[-1])
    denominator = abs(initial) if abs(initial) > 1e-12 else 1.0
    improvement = _ao_safe_div(initial - final, denominator)
    plateau = 0
    for value in reversed(best.tolist()):
        if value > final + 1e-12:
            break
        plateau += 1
    recent_start = best[max(0, len(best) - 10)]
    recent = _ao_safe_div(float(recent_start) - final, denominator)
    return {
        "best_initial": initial,
        "best_final": final,
        "improvement_ratio": improvement,
        "plateau_length": float(plateau),
        "recent_improvement_ratio": recent,
    }


def _ao_runtime_metrics(observations: Sequence[AOObservation]) -> Dict[str, float]:
    """Runtime and queue statistics, used to guess the cost class."""
    run_times = [observation.run_time for observation in observations if observation.run_time > 0]
    queue_times = [observation.queue_time for observation in observations if observation.queue_time > 0]
    return {
        "mean_run_time": _ao_mean(run_times),
        "median_run_time": float(statistics.median(run_times)) if run_times else 0.0,
        "max_run_time": max(run_times) if run_times else 0.0,
        "mean_queue_time": _ao_mean(queue_times),
        "max_queue_time": max(queue_times) if queue_times else 0.0,
        "runtime_fraction": _ao_safe_div(float(len(run_times)), float(len(observations))),
    }


def _ao_correlation_metrics(
    matrix: np.ndarray,
    values: Sequence[float],
    parameter_names: Sequence[str],
) -> Dict[str, Any]:
    """Correlation of each encoded parameter with the primary objective."""
    if matrix.size == 0:
        return {"max_abs_correlation": 0.0, "mean_abs_correlation": 0.0, "top": []}
    correlations: List[Tuple[str, float]] = []
    for index, name in enumerate(parameter_names):
        correlations.append((name, _ao_pearson(matrix[:, index].tolist(), values)))
    abs_values = [abs(value) for _, value in correlations]
    ordered = sorted(correlations, key=lambda entry: abs(entry[1]), reverse=True)
    return {
        "max_abs_correlation": max(abs_values) if abs_values else 0.0,
        "mean_abs_correlation": _ao_mean(abs_values),
        "top": [{"parameter": name, "correlation": value} for name, value in ordered[:5]],
    }


def auto_compute_metrics(
    observations: Sequence[AOObservation],
    result_names: Sequence[str],
    parameter_names: Sequence[str],
    minimize_flags: Optional[Dict[str, bool]] = None,
    defaults: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute the complete, JSON friendly metric bundle for a batch."""
    thresholds = _ao_thresholds(defaults)
    flags = dict(minimize_flags or {})
    names = list(result_names)
    if not names and observations:
        names = sorted(observations[0].results.keys())
    for name in names:
        flags.setdefault(name, True)

    base: Dict[str, Any] = {
        "n_observations": len(observations),
        "n_parameters": len(parameter_names),
        "n_objectives": len(names),
        "result_names": names,
        "primary_result": names[0] if names else "",
        "minimize_flags": flags,
        "sufficient": False,
    }
    if not observations or not names:
        return _ao_replace_nan(base)

    matrix, used_names = _ao_design_matrix(observations, parameter_names)
    objective = _ao_objective_values(observations, names[0], flags.get(names[0], True))
    row_cap = max(20, int(thresholds.get("max_analysis_rows", 400)))
    matrix, objective, capped = _ao_cap_rows(matrix, objective, observations, row_cap) if matrix.size else (matrix, objective, list(observations))
    runtime = _ao_runtime_metrics(observations)
    parameter_metrics = _ao_parameter_metrics(observations, parameter_names)
    landscape = _ao_landscape_metrics(matrix, objective, int(thresholds.get("knn_neighbors", 6))) if matrix.size else {}
    topology = _ao_topology_metrics(matrix, objective, int(thresholds.get("topology_resolution", 22))) if matrix.size else {}
    effective = _ao_effective_dimension(matrix)
    base.update(
        {
            "sufficient": len(objective) >= 3,
            "parameter_metrics": parameter_metrics,
            "objective_metrics": _ao_distribution_metrics(objective),
            "all_objective_metrics": {
                name: _ao_distribution_metrics(_ao_objective_values(observations, name, flags.get(name, True)))
                for name in names
            },
            "correlation_metrics": _ao_correlation_metrics(matrix, objective, used_names),
            "effective_dimension": effective,
            "effective_dimension_ratio": _ao_safe_div(effective, float(max(1, len(used_names)))),
            "landscape_metrics": landscape,
            "topology_metrics": topology,
            "runtime_metrics": runtime,
            "progress_metrics": _ao_progress_metrics(objective),
            "algorithm_performance": _ao_algorithm_performance(observations, names, flags),
            "capped_observation_count": len(capped),
        }
    )
    return _ao_replace_nan(base)


# ---------------------------------------------------------------------------
# Classification into practical problem groups
# ---------------------------------------------------------------------------


def _ao_name_hints(parameter_names: Sequence[str]) -> Dict[str, float]:
    """Detect domain hints from parameter names, not from theory."""
    text = " ".join(name.lower() for name in parameter_names)
    llm_words = (
        "learning", "lr", "warmup", "dropout", "weight_decay", "seq_", "sequence", "context",
        "vocab_", "vocabulary", "token", "temperature", "top_p", "lora", "rope", "attention",
        "embedding", "transformer", "head", "layer", "batch", "accum_", "accumulation",
        "finetune", "adapter", "window", "passage", "pretrain", "checkpointing", "total_tokens",
    )
    serving_words = (
        "serving", "serve", "latency", "throughput", "concurrency", "request", "timeout",
        "kv_cache", "cache_dtype", "max_num_seqs", "max_model_len", "max_batch_tokens",
        "batch_token", "tensor_parallel", "pipeline_parallel", "gpu_memory", "memory_fraction",
        "quantization", "quant", "calibration", "int8", "int4", "fp8", "gptq", "memory_utilization",
    )
    retrieval_words = (
        "retrieval", "retrieve", "embedding", "vector", "chunk", "passage", "top_k",
        "rerank", "candidate", "ann", "index_", "faiss", "recall", "ndcg",
    )
    pipeline_words = (
        "pipeline", "worker", "prefetch", "shuffle", "cache", "compression", "compress",
        "codec", "partition", "shard", "dataloader", "batch", "stream", "producer",
        "consumer", "queue", "flush", "backpressure", "candidate", "rerank",
    )
    rl_words = (
        "gamma", "gae", "advantage", "clip", "entropy", "rollout", "reward", "episode",
        "discount", "policy", "ppo", "sac", "td3", "lambda_advantage", "offline",
        "target_update", "dataset_size", "conservative", "behavior",
    )
    speech_words = (
        "audio", "speech", "acoustic", "mel", "filterbank", "spectrogram", "sample_rate",
        "asr", "wer", "ctc", "wav", "vocoder", "tts", "text_to_speech",
    )
    graph_words = (
        "graph", "node", "edge", "neighbor", "adjacency", "message_passing", "gnn",
        "sage", "gat", "aggregation",
    )
    nn_words = (
        "hidden", "layer", "neuron", "activation", "dropout", "momentum",
        "optimizer", "batch", "epoch", "learning", "lr", "weight", "decay",
        "kernel", "filter", "stride",
    )
    sim_words = (
        "mesh", "grid", "resolution", "domain", "length", "width", "height",
        "viscosity", "conductivity", "diffusion", "pressure", "velocity",
        "timestep_", "time", "step", "time_step", "cfl", "dx", "dy", "dz_", "source", "boundary",
        "temperature", "density",
    )
    coordinate_words = ("x", "y", "z", "u", "v", "w", "alpha", "beta", "gamma")
    domain_words = {
        "time_series_forecasting": (
            "forecast", "horizon", "seasonal", "season", "window", "lag",
            "autoregressive", "arima", "timeseries", "time_series",
        ),
        "image_segmentation": (
            "segmentation", "segment", "mask", "dice", "iou", "unet", "decoder",
            "encoder_depth", "patch", "upsample",
        ),
        "generative_modeling": (
            "generative", "generation", "diffusion", "latent", "vae", "gan",
            "fid", "guidance", "denoise", "autoencoder", "vocoder", "mel",
            "synthesis", "synthesize",
        ),
        "recommender_systems": (
            "recommend", "user", "item", "rating", "collaborative", "factor",
            "negative_samples", "ctr", "click", "impression", "embedding",
        ),
        "anomaly_detection": (
            "anomaly", "outlier", "contamination", "novelty", "isolation",
            "reconstruction", "n_estimators",
        ),
        "causal_inference": (
            "causal", "treatment", "propensity", "confounder", "instrument",
            "ate", "uplift", "counterfactual",
        ),
        "constrained_optimization": (
            "constraint", "penalty", "feasible", "tolerance", "lagrangian",
            "inequality", "equality",
        ),
        "scheduling_combinatorial": (
            "schedule", "scheduling", "makespan", "job", "machine", "priority",
            "time_slice", "retry", "retries",
        ),
        "molecular_materials": (
            "molecule", "molecular", "atom", "bond", "electronegativity",
            "material", "crystal", "annealing", "pressure", "concentration",
        ),
        "bioinformatics": (
            "gene", "protein", "genome", "kmer", "dna", "rna", "variant",
            "sequence_length", "bioinformatics",
        ),
        "climate_energy": (
            "climate", "weather", "carbon", "emission", "radiation", "albedo",
            "emissivity", "energy", "solar", "wind",
        ),
        "federated_learning": (
            "federated", "client", "aggregation", "privacy", "secure",
            "local_epochs", "rounds", "client_fraction",
        ),
        "feature_selection": (
            "feature", "selection", "lasso", "mutual_information", "importance",
            "feature_threshold",
        ),
        "multi_fidelity": (
            "fidelity", "multi_fidelity", "budget", "continuation", "hyperband",
            "rung", "successive_halving",
        ),
        "uncertainty_quantification": (
            "uncertainty", "calibration", "confidence", "quantile", "interval",
            "posterior", "variance", "noise_scale", "samples",
        ),
    }
    domain_scores = {
        group: _ao_clamp(_ao_safe_div(float(sum(1 for word in words if word in text)), 3.0))
        for group, words in domain_words.items()
    }
    llm_score = _ao_safe_div(float(sum(1 for word in llm_words if word in text)), 6.0)
    nn_score = _ao_safe_div(float(sum(1 for word in nn_words if word in text)), 5.0)
    sim_score = _ao_safe_div(float(sum(1 for word in sim_words if word in text)), 5.0)
    serving_score = _ao_safe_div(float(sum(1 for word in serving_words if word in text)), 4.0)
    retrieval_score = _ao_safe_div(float(sum(1 for word in retrieval_words if word in text)), 4.0)
    pipeline_score = _ao_safe_div(float(sum(1 for word in pipeline_words if word in text)), 4.0)
    rl_score = _ao_safe_div(float(sum(1 for word in rl_words if word in text)), 4.0)
    speech_score = _ao_safe_div(float(sum(1 for word in speech_words if word in text)), 3.0)
    graph_score = _ao_safe_div(float(sum(1 for word in graph_words if word in text)), 3.0)
    coordinate_score = _ao_safe_div(
        float(sum(1 for name in parameter_names if name.lower() in coordinate_words)),
        3.0,
    )
    return {
        "llm": _ao_clamp(llm_score),
        "llm_serving": _ao_clamp(serving_score),
        "retrieval_embedding": _ao_clamp(retrieval_score),
        "data_pipeline": _ao_clamp(pipeline_score),
        "reinforcement_learning": _ao_clamp(rl_score),
        "speech_audio": _ao_clamp(speech_score),
        "graph_learning": _ao_clamp(graph_score),
        "neural_network": _ao_clamp(max(nn_score, llm_score * 0.6, rl_score * 0.5)),
        "simulation": _ao_clamp(max(sim_score, coordinate_score * 0.8)),
        "coordinates": _ao_clamp(coordinate_score),
        **domain_scores,
    }


def _ao_score_cost(
    metrics: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> Tuple[Dict[str, float], List[str]]:
    """Score cheap local versus expensive HPC work."""
    runtime = metrics.get("runtime_metrics", {})
    median = float(runtime.get("median_run_time", 0.0))
    queue = float(runtime.get("mean_queue_time", 0.0))
    very_expensive = float(thresholds.get("very_expensive_runtime_seconds", 600.0))
    expensive = float(thresholds.get("expensive_runtime_seconds", 120.0))
    moderate = float(thresholds.get("moderate_runtime_seconds", 30.0))
    if median <= 0.0 and queue <= 0.0:
        return {"cheap_local": 0.5, "expensive_hpc": 0.2}, ["No runtimes are known yet."]
    if median >= very_expensive or queue >= very_expensive / 2.0:
        return {"cheap_local": 0.05, "expensive_hpc": 1.0}, [
            "Median runtime or queue time is high, so this looks like HPC work."
        ]
    if median >= expensive:
        return {"cheap_local": 0.2, "expensive_hpc": 0.7}, [
            "Median runtime is above the expensive threshold, so trials are costly."
        ]
    if median >= moderate:
        return {"cheap_local": 0.5, "expensive_hpc": 0.3}, [
            "Median runtime is moderate, so both local and HPC use are possible."
        ]
    return {"cheap_local": 1.0, "expensive_hpc": 0.05}, [
        "Trials finish quickly, so cheap exploration is possible."
    ]


def _ao_score_dimensions(
    metrics: Dict[str, Any],
    hints: Dict[str, float],
    thresholds: Dict[str, Any],
) -> Tuple[Dict[str, float], List[str]]:
    """Score plain high-dimensional, sparse and smooth low-dimensional."""
    count = int(metrics.get("n_parameters", 0))
    ratio = float(metrics.get("effective_dimension_ratio", 0.0))
    high_start = max(1.0, float(thresholds.get("high_dimension_parameters", 20)))
    low_end = max(1.0, float(thresholds.get("low_dimension_parameters", 12)))
    count_score = _ao_clamp(count / (high_start * 2.5))
    ratio_score = _ao_clamp((ratio - 0.5) * 2.0) * _ao_clamp(count / low_end)
    high = max(count_score, ratio_score)
    sparse = _ao_clamp(high * (1.0 - ratio) * 1.6)
    low = _ao_clamp((1.0 - _ao_clamp(count / low_end)) * (1.0 - sparse * 0.5))
    evidence = [f"The problem has {count} parameters."]
    if sparse >= 0.5:
        evidence.append("Only a small part of the parameter space seems to matter.")
    return {
        "high_dimensional": high,
        "sparse_high_dimensional": sparse,
        "smooth_low_dimensional": low * max(0.2, hints.get("simulation", 0.4)),
    }, evidence


def _ao_score_shape(
    metrics: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> Tuple[Dict[str, float], List[str]]:
    """Score smooth, multi modal, noisy and plateau-like landscapes."""
    landscape = metrics.get("landscape_metrics", {})
    topology = metrics.get("topology_metrics", {})
    roughness = float(landscape.get("roughness", 0.0))
    moran = float(landscape.get("moran_i", 0.0))
    minima = float(landscape.get("local_minima_ratio", 0.0))
    minima_count = float(landscape.get("local_minima", 0.0))
    grid_minima = float(topology.get("grid_local_minima", 0.0))
    noise = float(landscape.get("noise_ratio", 0.0))
    holes = float(topology.get("mean_holes", 0.0))
    components = float(topology.get("max_components", 0.0))
    plateau = float(metrics.get("progress_metrics", {}).get("plateau_length", 0.0))
    rough_cut = max(0.01, float(thresholds.get("roughness_threshold", 0.5)))
    noise_cut = max(0.01, float(thresholds.get("noise_threshold", 0.4)))
    hole_cut = max(0.1, float(thresholds.get("multimodal_holes", 3.0)))
    plateau_cut = max(1.0, float(thresholds.get("plateau_length", 5)))
    smooth = _ao_clamp((1.0 - min(1.0, roughness / rough_cut)) * max(0.0, moran) * 1.4)
    multi_modal = _ao_clamp(max(
        minima * 3.0,
        minima_count / 6.0,
        grid_minima * 0.15,
        holes / hole_cut,
        roughness / rough_cut,
        components / (hole_cut * 4.0),
    ))
    noisy = _ao_clamp(max(
        noise / noise_cut,
        (roughness / max(0.01, rough_cut * 1.5)),
        float(landscape.get("duplicate_loss_gap", 0.0)) * 4.0,
    ))
    stagnation = _ao_clamp(plateau / plateau_cut)
    evidence: List[str] = []
    if multi_modal >= 0.5:
        evidence.append("The loss surface has several separated good regions or holes.")
    if noisy >= 0.5:
        evidence.append("Nearby points disagree a lot, so the signal is noisy.")
    if smooth >= 0.5:
        evidence.append("The loss surface looks smooth and locally predictable.")
    return {
        "smooth_low_dimensional": smooth,
        "multi_modal": multi_modal,
        "noisy": noisy,
        "plateau_or_stagnation": stagnation,
    }, evidence


def _ao_score_data(
    metrics: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> Tuple[Dict[str, float], List[str]]:
    """Score discrete data, multiple objectives and near-zero mass."""
    params = metrics.get("parameter_metrics", {})
    objective = metrics.get("objective_metrics", {})
    choice = float(params.get("choice_fraction", 0.0))
    integer = float(params.get("integer_fraction", 0.0))
    unique = float(params.get("unique_ratio", 0.0))
    near_zero = float(objective.get("near_zero_fraction", 0.0))
    near_zero_param = float(params.get("near_zero_fraction", 0.0))
    objectives = int(metrics.get("n_objectives", 1))
    unique_cut = max(0.01, float(thresholds.get("discrete_unique_ratio", 0.35)))
    zero_cut = max(1e-9, float(thresholds.get("near_zero_fraction", 0.25)))
    discrete = _ao_clamp(max(choice, integer * 0.7, (1.0 - min(1.0, unique / unique_cut)) * 1.2))
    near_zero_score = _ao_clamp(max(near_zero, near_zero_param) / zero_cut)
    evidence = []
    if near_zero_score >= 0.5:
        evidence.append("Many values are close to zero.")
    if discrete >= 0.5:
        evidence.append("Many parameters are discrete or have few distinct values.")
    return {
        "discrete_combinatorial": discrete,
        "multi_objective": 1.0 if objectives >= 2 else 0.0,
        "many_objective": 1.0 if objectives >= 3 else 0.0,
        "near_zero_heavy": near_zero_score,
    }, evidence


def _ao_score_domains(
    metrics: Dict[str, Any],
    hints: Dict[str, float],
    thresholds: Dict[str, Any],
) -> Tuple[Dict[str, float], List[str]]:
    """Score practical domain groups from parameter-name hints."""
    high_start = max(1.0, float(thresholds.get("high_dimension_parameters", 20)))
    high = max(
        float(metrics.get("n_parameters", 0)) / (high_start * 2.0),
        float(metrics.get("effective_dimension_ratio", 0.0)),
    )
    expensive_cut = max(1.0, float(thresholds.get("expensive_runtime_seconds", 120.0)))
    expensive = 1.0 if float(metrics.get("runtime_metrics", {}).get("median_run_time", 0.0)) >= expensive_cut else 0.4
    simulation = hints.get("simulation", 0.0)
    coordinates = hints.get("coordinates", 0.0)
    evidence: List[str] = []
    if hints.get("llm", 0.0) >= 0.5:
        evidence.append("Parameter names look like language-model training settings.")
    if hints.get("llm_serving", 0.0) >= 0.5:
        evidence.append("Parameter names look like language-model serving or throughput tuning.")
    if hints.get("retrieval_embedding", 0.0) >= 0.5:
        evidence.append("Parameter names look like retrieval or embedding tuning.")
    if hints.get("data_pipeline", 0.0) >= 0.5:
        evidence.append("Parameter names look like data-pipeline or input throughput tuning.")
    if hints.get("reinforcement_learning", 0.0) >= 0.5:
        evidence.append("Parameter names look like reinforcement-learning settings.")
    if hints.get("speech_audio", 0.0) >= 0.5:
        evidence.append("Parameter names look like speech or audio training settings.")
    if hints.get("graph_learning", 0.0) >= 0.5:
        evidence.append("Parameter names look like graph-learning settings.")
    if hints.get("neural_network", 0.0) >= 0.5:
        evidence.append("Parameter names look like neural-network training settings.")
    if simulation >= 0.5:
        evidence.append("Parameter names look like a numerical simulation.")
    domain_labels = {
        "time_series_forecasting": "time-series forecasting settings.",
        "image_segmentation": "image-segmentation settings.",
        "generative_modeling": "generative-model training settings.",
        "recommender_systems": "recommender-system settings.",
        "anomaly_detection": "anomaly-detection settings.",
        "causal_inference": "causal-inference settings.",
        "constrained_optimization": "constrained-optimization settings.",
        "scheduling_combinatorial": "scheduling or combinatorial planning settings.",
        "molecular_materials": "molecular or materials-design settings.",
        "bioinformatics": "bioinformatics sequence-model settings.",
        "climate_energy": "climate or energy simulation settings.",
        "federated_learning": "federated-learning settings.",
        "feature_selection": "feature-selection settings.",
        "multi_fidelity": "multi-fidelity optimization settings.",
        "uncertainty_quantification": "uncertainty-quantification settings.",
    }
    for group, label in domain_labels.items():
        if float(hints.get(group, 0.0)) >= 0.5:
            evidence.append(f"Parameter names look like {label}")
    return {
        "llm_hyperparameters": _ao_clamp(hints.get("llm", 0.0)),
        "llm_serving": _ao_clamp(hints.get("llm_serving", 0.0)),
        "retrieval_embedding": _ao_clamp(hints.get("retrieval_embedding", 0.0)),
        "data_pipeline": _ao_clamp(hints.get("data_pipeline", 0.0)),
        "reinforcement_learning": _ao_clamp(hints.get("reinforcement_learning", 0.0)),
        "speech_audio": _ao_clamp(hints.get("speech_audio", 0.0)),
        "graph_learning": _ao_clamp(hints.get("graph_learning", 0.0)),
        "neural_network_training": _ao_clamp(hints.get("neural_network", 0.0)),
        "simulation_3d": _ao_clamp(simulation * (0.6 + 0.4 * coordinates)),
        "high_dimensional_simulation": _ao_clamp(simulation * high * expensive),
        **{group: _ao_clamp(hints.get(group, 0.0)) for group in domain_labels},
    }, evidence


def auto_classify_problem(
    metrics: Dict[str, Any],
    defaults: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify metrics into practical groups with short evidence lines."""
    thresholds = _ao_thresholds(defaults)
    names = metrics.get("parameter_metrics", {}).get("kinds", {})
    hints = _ao_name_hints(list(names.keys()))
    groups: Dict[str, float] = {group: 0.0 for group in AO_DEFAULT_GROUPS}
    evidence: List[str] = []
    scorers = (
        _ao_score_cost(metrics, thresholds),
        _ao_score_dimensions(metrics, hints, thresholds),
        _ao_score_shape(metrics, thresholds),
        _ao_score_data(metrics, thresholds),
        _ao_score_domains(metrics, hints, thresholds),
    )
    for scores, notes in scorers:
        for group, score in scores.items():
            groups[group] = max(groups.get(group, 0.0), _ao_clamp(score))
        evidence.extend(notes)
    ordered = sorted(groups.items(), key=lambda item: item[1], reverse=True)
    labels = [name for name, score in ordered if score >= 0.5]
    top_group = ordered[0][0] if ordered else "smooth_low_dimensional"
    if not evidence:
        evidence.append("There is not enough evidence yet, so a general default is used.")
    return {
        "groups": {name: round(score, 4) for name, score in groups.items()},
        "top_group": top_group,
        "labels": labels,
        "evidence": evidence,
        "name_hints": hints,
    }


# ---------------------------------------------------------------------------
# Algorithm defaults and ranking
# ---------------------------------------------------------------------------


def _ao_builtin_defaults() -> Dict[str, Any]:
    """Small fallback used when the editable defaults file is unreadable."""
    return {
        "version": AO_VERSION,
        "models": {
            "SOBOL": {"cost": "low", "multi_objective": True, "high_dim": 0.5, "auto_select": False},
            "BOTORCH_MODULAR": {"cost": "medium", "multi_objective": True, "high_dim": 0.8, "auto_select": True},
            "SAASBO": {"cost": "high", "multi_objective": False, "high_dim": 0.95, "auto_select": True},
            "BO_MIXED": {"cost": "medium", "multi_objective": False, "high_dim": 0.6, "auto_select": True},
            "TPE": {"cost": "low", "multi_objective": False, "high_dim": 0.9, "auto_select": True},
            "RANDOMFOREST": {"cost": "low", "multi_objective": False, "high_dim": 0.9, "auto_select": False},
            "OPTUNA_TPE": {"cost": "low", "multi_objective": False, "high_dim": 0.9, "auto_select": True},
            "OPTUNA_CMAES": {"cost": "medium", "multi_objective": False, "high_dim": 0.4, "auto_select": True},
            "OPTUNA_GP": {"cost": "medium", "multi_objective": False, "high_dim": 0.5, "auto_select": True},
            "OPTUNA_RANDOM": {"cost": "low", "multi_objective": True, "high_dim": 0.8, "auto_select": True},
            "OPTUNA_QMC": {"cost": "low", "multi_objective": True, "high_dim": 0.8, "auto_select": True},
            "OPTUNA_NSGAII": {"cost": "medium", "multi_objective": True, "high_dim": 0.7, "auto_select": True},
            "OPTUNA_NSGAIII": {"cost": "medium", "multi_objective": True, "high_dim": 0.7, "auto_select": True},
            "OPTUNA_MOTPE": {"cost": "low", "multi_objective": True, "high_dim": 0.8, "auto_select": True},
            "FACTORIAL": {"cost": "low", "multi_objective": True, "high_dim": 0.1, "auto_select": False},
        },
        "groups": {},
        "default_group_score": 0.3,
        "selection": {
            "min_observations_for_dynamic": 4,
            "performance_bonus": 0.25,
            "exploration_jitter": 0.03,
            "hysteresis_margin": 0.03,
            "fallback_model": "BOTORCH_MODULAR",
        },
        "thresholds": {
            "high_dimension_parameters": 20,
            "low_dimension_parameters": 12,
            "expensive_runtime_seconds": 120.0,
            "very_expensive_runtime_seconds": 600.0,
            "moderate_runtime_seconds": 30.0,
            "near_zero_fraction": 0.25,
            "discrete_unique_ratio": 0.35,
            "multimodal_holes": 3.0,
            "roughness_threshold": 0.5,
            "noise_threshold": 0.4,
            "plateau_length": 5,
            "topology_resolution": 22,
            "knn_neighbors": 6,
            "max_analysis_rows": 400,
        },
    }


def auto_load_defaults(path: Optional[str] = None) -> Dict[str, Any]:
    """Load and normalize the editable defaults JSON."""
    default = _ao_builtin_defaults()
    resolved = auto_defaults_path(path)
    try:
        with open(resolved, mode="r", encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError):
        return default
    if not isinstance(loaded, dict):
        return default
    merged = dict(default)
    for key, value in loaded.items():
        if key == "models" and isinstance(value, dict):
            models = dict(default["models"])
            for model, info in value.items():
                if isinstance(info, dict):
                    merged_info = dict(models.get(model, {}))
                    merged_info.update(info)
                    models[model] = merged_info
            merged["models"] = models
        elif key == "groups" and isinstance(value, dict):
            merged["groups"] = value
        elif key == "selection" and isinstance(value, dict):
            selection = dict(default["selection"])
            selection.update(value)
            merged["selection"] = selection
        elif key == "thresholds" and isinstance(value, dict):
            thresholds = dict(default["thresholds"])
            thresholds.update(value)
            merged["thresholds"] = thresholds
        else:
            merged[key] = value
    return _ao_merge_learning_defaults(merged, auto_learning_path(resolved))


def _ao_thresholds(defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return classification thresholds merged with built-in fallbacks."""
    base = dict(_ao_builtin_defaults()["thresholds"])
    config = defaults or {}
    configured = config.get("thresholds", {})
    if isinstance(configured, dict):
        base.update(configured)
    return base


def auto_apply_overrides(
    defaults: Dict[str, Any],
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply per-run CLI overrides to the central defaults dictionary."""
    if not overrides:
        return defaults
    selection = defaults.setdefault("selection", {})
    thresholds = defaults.setdefault("thresholds", {})
    for key, value in overrides.items():
        if value is None:
            continue
        if key in selection:
            if isinstance(selection[key], bool):
                selection[key] = bool(value)
            elif isinstance(selection[key], int):
                selection[key] = int(value)
            elif isinstance(selection[key], float):
                selection[key] = float(value)
            else:
                selection[key] = value
        elif key in thresholds:
            if isinstance(thresholds[key], int):
                thresholds[key] = int(value)
            elif isinstance(thresholds[key], float):
                thresholds[key] = float(value)
            else:
                thresholds[key] = value
        elif key == "default_group_score":
            defaults[key] = float(value)
    return defaults


def auto_ensure_defaults_file(path: Optional[str] = None) -> str:
    """Create the defaults file with built-in values if it does not exist."""
    resolved = auto_defaults_path(path)
    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    if not os.path.exists(resolved):
        with open(resolved, mode="w", encoding="utf-8") as handle:
            json.dump(_ao_builtin_defaults(), handle, indent=2, sort_keys=True)
            handle.write("\n")
    return resolved


def _ao_group_score(
    model: str,
    groups: Dict[str, float],
    group_map: Dict[str, Any],
    default_score: float,
) -> float:
    """Weighted average of the model strength over all active groups."""
    numerator = 0.0
    denominator = 0.0
    for group, group_score in groups.items():
        if group_score <= 0.0:
            continue
        model_scores = group_map.get(group, {})
        model_score = float(model_scores.get(model, default_score)) if isinstance(model_scores, dict) else default_score
        numerator += group_score * model_score
        denominator += group_score
    return _ao_safe_div(numerator, denominator, default_score)


def _ao_model_adjustments(
    model: str,
    info: Dict[str, Any],
    metrics: Dict[str, Any],
    groups: Dict[str, float],
    settings: Dict[str, Any],
) -> Tuple[float, List[str]]:
    """Apply dimension, cost and observed-performance adjustments."""
    score = 0.0
    reasons: List[str] = []
    count = int(metrics.get("n_parameters", 0))
    expensive = groups.get("expensive_hpc", 0.0)
    sparse = groups.get("sparse_high_dimensional", 0.0)
    cost = str(info.get("cost", "medium"))
    high_dim_capability = float(info.get("high_dim", 0.5))
    if count >= 20:
        score += (high_dim_capability - 0.5) * 0.4
        if high_dim_capability >= 0.8:
            reasons.append(f"{model} is expected to handle many parameters.")
    if sparse >= 0.5 and model == "SAASBO":
        score += 0.25
        reasons.append("SAASBO is designed for sparse high-dimensional data.")
    if expensive >= 0.5:
        if cost == "high":
            score -= 0.15
            reasons.append(f"{model} is computationally expensive, which matters here.")
        elif cost == "low":
            score += 0.05
    performance = metrics.get("algorithm_performance", {}).get(model, {})
    if isinstance(performance, dict) and int(performance.get("count", 0)) >= 2:
        bonus = float(settings.get("performance_bonus", 0.25))
        observed = 1.0 - float(performance.get("mean_norm", 1.0))
        score += bonus * _ao_clamp(observed)
        reasons.append(f"{model} already produced good results in this run.")
    return score, reasons


def _ao_viable(
    model: str,
    info: Dict[str, Any],
    metrics: Dict[str, Any],
) -> bool:
    """Filter models that cannot serve this problem at all."""
    if not bool(info.get("auto_select", True)):
        return False
    objectives = int(metrics.get("n_objectives", 1))
    if objectives > 1 and not bool(info.get("multi_objective", False)):
        return False
    if model == "FACTORIAL" and float(metrics.get("parameter_metrics", {}).get("unique_ratio", 1.0)) > 0.5:
        return False
    return True


def _ao_jitter(model: str, signature: str, batch_index: int, amount: float) -> float:
    """Deterministic tiny jitter so ties do not always pick the same model."""
    seed_text = f"{signature}:{batch_index}:{model}"
    digest = hashlib.sha1(seed_text.encode("utf-8"), usedforsecurity=False).hexdigest()
    generator = random.Random(int(digest[:12], 16))
    return (generator.random() - 0.5) * amount


def auto_stage_label(progress_fraction: float) -> str:
    """Map progress through the evaluation budget to a learned stage bucket."""
    try:
        fraction = max(0.0, min(1.0, float(progress_fraction)))
    except (TypeError, ValueError):
        fraction = 0.0
    for label, upper in AO_STAGE_BUCKETS:
        if fraction <= upper:
            return label
    return AO_STAGE_BUCKETS[-1][0]


def _ao_merge_group_maps(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Overlay learned stage scores on the base group map without losing groups."""
    merged: Dict[str, Any] = {}
    for group, model_scores in base.items():
        merged[str(group)] = dict(model_scores) if isinstance(model_scores, dict) else model_scores
    for group, model_scores in override.items():
        key = str(group)
        if isinstance(model_scores, dict):
            target = merged.get(key)
            target = dict(target) if isinstance(target, dict) else {}
            target.update(model_scores)
            merged[key] = target
        else:
            merged[key] = model_scores
    return merged


def auto_recommend_algorithms(
    metrics: Dict[str, Any],
    classification: Dict[str, Any],
    defaults: Optional[Dict[str, Any]] = None,
    current_model: str = "",
    batch_index: int = 0,
    site_signature: str = "",
    progress_fraction: float = 0.0,
) -> List[Dict[str, Any]]:
    """Rank every viable existing OmniOpt model with explicit reasons."""
    config = defaults or _ao_builtin_defaults()
    models = config.get("models", {})
    group_map = config.get("groups", {})
    stage = auto_stage_label(progress_fraction)
    learning = config.get("learning", {})
    stage_groups = learning.get("stage_groups", {}) if isinstance(learning, dict) else {}
    if isinstance(stage_groups, dict):
        learned_stage_map = stage_groups.get(stage)
        if isinstance(learned_stage_map, dict) and learned_stage_map:
            group_map = _ao_merge_group_maps(group_map, learned_stage_map)
    default_score = float(config.get("default_group_score", 0.3))
    settings = config.get("selection", {})
    amount = float(settings.get("exploration_jitter", 0.03))
    groups = classification.get("groups", {})
    recommendations: List[Dict[str, Any]] = []
    for model, info in models.items():
        if not isinstance(info, dict) or not _ao_viable(model, info, metrics):
            continue
        base = _ao_group_score(model, groups, group_map, default_score)
        adjustment, reasons = _ao_model_adjustments(model, info, metrics, groups, settings)
        jitter = _ao_jitter(model, site_signature, batch_index, amount)
        final = base + adjustment + jitter
        recommendations.append(
            {
                "model": model,
                "score": round(float(final), 6),
                "base_score": round(float(base), 6),
                "is_current": model == current_model,
                "reasons": reasons,
            }
        )
    recommendations.sort(key=lambda entry: float(entry["score"]), reverse=True)
    return recommendations


def auto_pick_recommendation(
    recommendations: Sequence[Dict[str, Any]],
    current_model: str,
    defaults: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Pick the best recommendation, keeping the current model on near ties."""
    config = defaults or _ao_builtin_defaults()
    selection = config.get("selection", {})
    fallback = str(selection.get("fallback_model", "BOTORCH_MODULAR"))
    if not recommendations:
        return {"model": fallback, "score": 0.0, "reasons": ["No viable model was found."]}, [
            f"The safety fallback {fallback} is used."
        ]
    best = recommendations[0]
    margin = float(selection.get("hysteresis_margin", 0.03))
    if current_model:
        for entry in recommendations:
            if entry.get("model") == current_model:
                if float(entry.get("score", 0.0)) >= float(best.get("score", 0.0)) - margin:
                    return entry, [
                        f"{current_model} is still almost as good as the top choice, so it is kept to avoid switching too often."
                    ]
                break
    return best, [f"{best.get('model')} has the highest measured fit score."]


# ---------------------------------------------------------------------------
# Building, rendering and writing decisions
# ---------------------------------------------------------------------------


def _ao_round_groups(groups: Dict[str, float]) -> Dict[str, float]:
    """Round group scores for compact logs."""
    return {name: round(float(score), 4) for name, score in groups.items()}


def auto_build_decision(
    observations: Sequence[AOObservation],
    result_names: Sequence[str],
    parameter_names: Sequence[str],
    minimize_flags: Optional[Dict[str, bool]],
    completed_jobs: int,
    fixed_sobol_steps: int,
    current_model: str,
    batch_index: int,
    defaults: Optional[Dict[str, Any]] = None,
    site_signature: str = "",
    progress_fraction: float = 0.0,
) -> AODecision:
    """Build the full decision record from the current measurements."""
    config = defaults or _ao_builtin_defaults()
    metrics = auto_compute_metrics(observations, result_names, parameter_names, minimize_flags, config)
    classification = auto_classify_problem(metrics, config)
    signature = site_signature or auto_site_signature(observations, result_names, parameter_names)
    recommendations = auto_recommend_algorithms(
        metrics,
        classification,
        config,
        current_model=current_model,
        batch_index=batch_index,
        site_signature=signature,
        progress_fraction=progress_fraction,
    )
    selected, selection_reasons = auto_pick_recommendation(recommendations, current_model, config)
    selected_model = str(selected.get("model", config.get("selection", {}).get("fallback_model", "BOTORCH_MODULAR")))
    selected_reasons = list(selected.get("reasons", [])) + selection_reasons
    explanation = _ao_build_explanation(
        metrics,
        classification,
        selected_model,
        current_model,
        selected_reasons,
        recommendations,
        completed_jobs,
        fixed_sobol_steps,
    )
    return AODecision(
        batch_index=batch_index,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        site_signature=signature,
        measurement_site=auto_build_measurement_site(observations, result_names, parameter_names),
        n_observations=len(observations),
        completed_jobs=completed_jobs,
        fixed_sobol_steps=fixed_sobol_steps,
        selected_model=selected_model,
        previous_model=current_model,
        top_group=str(classification.get("top_group", "smooth_low_dimensional")),
        groups=_ao_round_groups(classification.get("groups", {})),
        metrics=metrics,
        recommendations=recommendations[:8],
        explanation=explanation,
        labels=list(classification.get("labels", [])),
        changed_model=bool(current_model) and selected_model != current_model,
        progress_fraction=float(progress_fraction),
        stage=auto_stage_label(progress_fraction),
    )


def _ao_build_explanation(
    metrics: Dict[str, Any],
    classification: Dict[str, Any],
    selected_model: str,
    current_model: str,
    selected_reasons: Sequence[str],
    recommendations: Sequence[Dict[str, Any]],
    completed_jobs: int,
    fixed_sobol_steps: int,
) -> List[str]:
    """Create the step by step English explanation shown in the log."""
    labels = classification.get("labels", [])
    lines = [
        f"Measured {int(metrics.get('n_observations', 0))} completed trials at the same measurement site.",
        f"The fixed SOBOL start has {fixed_sobol_steps} steps, and {completed_jobs} jobs are already counted.",
        f"The strongest problem groups are: {', '.join(labels) if labels else classification.get('top_group', 'unknown')}.",
    ]
    for note in classification.get("evidence", []):
        lines.append(f"Evidence: {note}")
    if current_model:
        if selected_model == current_model:
            lines.append(f"I keep {selected_model} because it is still the best measured choice.")
        else:
            lines.append(f"I switch from {current_model} to {selected_model} for the next batch.")
    for reason in selected_reasons:
        lines.append(f"Reason: {reason}")
    runners_up = [entry.get("model") for entry in recommendations[1:4] if entry.get("model") != selected_model]
    if runners_up:
        lines.append(f"Other close options were: {', '.join(str(name) for name in runners_up)}.")
    return lines


def auto_render_decision(decision: AODecision) -> str:
    """Render a short switch notice for rich or plain logs."""
    lines = [
        f"[auto] batch {decision.batch_index}: {decision.previous_model or 'none'} -> {decision.selected_model}",
        f"[auto] {decision.n_observations} trials, groups: {', '.join(decision.labels[:4]) or decision.top_group}",
    ]
    lines.extend(f"[auto] {line}" for line in list(decision.explanation)[:3])
    return "\n".join(lines)


def _ao_decision_csv_row(decision: AODecision) -> Dict[str, Any]:
    """Flatten a decision into one CSV friendly row."""
    return {
        "timestamp": decision.timestamp,
        "batch_index": decision.batch_index,
        "site_signature": decision.site_signature,
        "n_observations": decision.n_observations,
        "completed_jobs": decision.completed_jobs,
        "fixed_sobol_steps": decision.fixed_sobol_steps,
        "progress_fraction": decision.progress_fraction,
        "stage": decision.stage,
        "selected_model": decision.selected_model,
        "previous_model": decision.previous_model,
        "changed_model": decision.changed_model,
        "top_group": decision.top_group,
        "labels": ",".join(decision.labels),
        "groups": json.dumps(decision.groups, sort_keys=True),
        "top_recommendations": json.dumps(decision.recommendations[:5], sort_keys=True),
        "explanation": " | ".join(decision.explanation),
        "status": decision.status,
    }


def auto_write_decision(decision: AODecision, tools_dir: Optional[str] = None) -> str:
    """Append a decision to the decision file and the decision record file."""
    directory = auto_get_tools_dir(tools_dir)
    os.makedirs(directory, exist_ok=True)
    csv_path = os.path.join(directory, AO_DECISION_FILENAME)
    jsonl_path = os.path.join(directory, AO_DECISION_JSONL_FILENAME)
    row = _ao_decision_csv_row(decision)
    write_header = not os.path.exists(csv_path)
    try:
        with open(csv_path, mode="a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        with open(jsonl_path, mode="a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(decision), sort_keys=True) + "\n")
    except OSError as error:
        raise RuntimeError(f"Could not write auto optimizer decision files: {error}") from error
    return csv_path


def auto_write_metrics(decision: AODecision, tools_dir: Optional[str] = None) -> str:
    """Append metrics and the measurement site to the metric file."""
    directory = auto_get_tools_dir(tools_dir)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, AO_METRICS_FILENAME)
    payload = {
        "timestamp": decision.timestamp,
        "batch_index": decision.batch_index,
        "site_signature": decision.site_signature,
        "measurement_site": decision.measurement_site,
        "metrics": decision.metrics,
        "top_group": decision.top_group,
        "groups": decision.groups,
    }
    try:
        with open(path, mode="a", encoding="utf-8") as handle:
            handle.write(json.dumps(_ao_replace_nan(payload), sort_keys=True) + "\n")
    except OSError as error:
        raise RuntimeError(f"Could not write auto optimizer metrics file: {error}") from error
    return path


def auto_model_class(model: str) -> str:
    """Return a short human readable optimizer family for a model name."""
    name = str(model or "").upper()
    if name.startswith("BOTORCH") or name in ("BO_MIXED", "SAASBO"):
        return "BoTorch / Bayesian optimization"
    if name in ("OPTUNA_NSGAII", "OPTUNA_NSGAIII", "OPTUNA_MOTPE"):
        return "Optuna multi-objective"
    if name.startswith("OPTUNA_"):
        return "Optuna"
    if name in ("TPE", "RANDOMFOREST"):
        return "Tree-based search / TPE"
    if name in ("FACTORIAL", "OPTUNA_GRID", "OPTUNA_BRUTEFORCE"):
        return "Grid / exhaustive search"
    if name in ("SOBOL", "UNIFORM", "OPTUNA_RANDOM", "OPTUNA_QMC"):
        return "Random / quasi-random search"
    return "OmniOpt model"


def _ao_compact_decision_history(history: Optional[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Keep the last decisions compact enough for the share JSON."""
    compact: List[Dict[str, Any]] = []
    for item in list(history or [])[-20:]:
        if not isinstance(item, dict):
            continue
        selected = str(item.get("selected_model", ""))
        compact.append(
            {
                "batch_index": item.get("batch_index", 0),
                "timestamp": item.get("timestamp", ""),
                "selected_model": selected,
                "selected_model_class": auto_model_class(selected),
                "previous_model": item.get("previous_model", ""),
                "previous_model_class": auto_model_class(str(item.get("previous_model", ""))),
                "changed_model": bool(item.get("changed_model", False)),
                "top_group": item.get("top_group", ""),
                "labels": list(item.get("labels", [])),
                "n_observations": item.get("n_observations", 0),
                "recommendations": list(item.get("recommendations", []))[:3],
                "explanation": list(item.get("explanation", []))[:4],
            }
        )
    return compact


def auto_build_run_manifest(
    decision: Optional[AODecision],
    run_folder: str,
    experiment_name: str,
    history: Optional[Sequence[Dict[str, Any]]] = None,
    defaults: Optional[Dict[str, Any]] = None,
    data_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a GUI and share friendly manifest for one AUTO run."""
    storage_dir = data_dir or run_folder
    manifest: Dict[str, Any] = {
        "version": AO_VERSION,
        "kind": "omniopt_auto_optimizer_run",
        "experiment_name": experiment_name,
        "run_folder": run_folder,
        "decision_file": os.path.join(storage_dir, AO_DECISION_FILENAME),
        "metrics_file": os.path.join(storage_dir, AO_METRICS_FILENAME),
        "selected_model": "",
        "selected_model_class": "",
        "selected_model_description": "",
        "top_group": "",
        "labels": [],
        "suspected_data_type": "unknown",
        "why_selected": "AUTO has not recorded a decision for this run yet.",
        "n_observations": 0,
        "site_signature": "",
        "explanation": ["AUTO has not recorded a decision for this run yet."],
        "metrics": {},
        "recommendations": [],
        "decision_history": _ao_compact_decision_history(history),
        "learning": {},
    }
    if decision is None:
        return manifest
    config = defaults if defaults is not None else auto_load_defaults()
    model_info = config.get("models", {}).get(decision.selected_model, {})
    if not isinstance(model_info, dict):
        model_info = {}
    history_source = list(history or [])
    if not history_source:
        history_source = [asdict(decision)]
    manifest["decision_history"] = _ao_compact_decision_history(history_source)
    manifest.update(
        {
            "selected_model": decision.selected_model,
            "selected_model_class": auto_model_class(decision.selected_model),
            "selected_model_description": str(model_info.get("description", "")),
            "previous_model": decision.previous_model,
            "previous_model_class": auto_model_class(decision.previous_model),
            "changed_model": bool(decision.changed_model),
            "top_group": decision.top_group,
            "labels": decision.labels,
            "suspected_data_type": decision.top_group or (decision.labels[0] if decision.labels else "unknown"),
            "why_selected": " ".join(decision.explanation) if decision.explanation else "AUTO selected this model from the measured groups.",
            "n_observations": decision.n_observations,
            "site_signature": decision.site_signature,
            "measurement_site": decision.measurement_site,
            "groups": decision.groups,
            "metrics": decision.metrics,
            "recommendations": decision.recommendations[:8],
            "explanation": decision.explanation,
            "decision_record": asdict(decision),
            "learning": config.get("learning", {}),
            "batch_index": decision.batch_index,
            "timestamp": decision.timestamp,
        }
    )
    return manifest


def auto_write_run_manifest(
    run_folder: str,
    experiment_name: str,
    decision: Optional[AODecision],
    tools_dir: Optional[str] = None,
    history: Optional[Sequence[Dict[str, Any]]] = None,
    defaults: Optional[Dict[str, Any]] = None,
    data_dir: Optional[str] = None,
) -> str:
    """Write the per-run manifest and optionally a developer meta-run index."""
    if not run_folder:
        return ""
    try:
        os.makedirs(run_folder, exist_ok=True)
        storage_dir = data_dir or (tools_dir if tools_dir else run_folder)
        manifest = auto_build_run_manifest(
            decision,
            run_folder,
            experiment_name,
            history=history,
            defaults=defaults,
            data_dir=storage_dir,
        )
        run_path = os.path.join(run_folder, "auto_optimizer_meta.json")
        with open(run_path, mode="w", encoding="utf-8") as handle:
            json.dump(_ao_replace_nan(manifest), handle, indent=2, sort_keys=True)
            handle.write("\n")
        if tools_dir:
            directory = auto_get_tools_dir(tools_dir)
            os.makedirs(directory, exist_ok=True)
            index_path = os.path.join(directory, "meta_runs.jsonl")
            with open(index_path, mode="a", encoding="utf-8") as handle:
                handle.write(json.dumps(_ao_replace_nan(manifest), sort_keys=True) + "\n")
        return run_path
    except OSError as error:
        raise RuntimeError(f"Could not write the AUTO run manifest: {error}") from error


def auto_summarize_metric_groups(metrics: Dict[str, Any]) -> List[str]:
    """Return short, stable metric highlights for the live log."""
    objective = metrics.get("objective_metrics", {})
    params = metrics.get("parameter_metrics", {})
    landscape = metrics.get("landscape_metrics", {})
    topology = metrics.get("topology_metrics", {})
    return [
        f"near-zero share: {float(objective.get('near_zero_fraction', 0.0)):.3f}",
        f"parameter sparsity: {float(params.get('near_zero_fraction', 0.0)):.3f}",
        f"effective dimension: {float(metrics.get('effective_dimension', 0.0)):.2f}",
        f"surface roughness: {float(landscape.get('roughness', 0.0)):.3f}",
        f"component peaks: {int(topology.get('max_components', 0))}",
        f"hole peaks: {int(topology.get('max_holes', 0))}",
    ]


def auto_should_use_dynamic_selection(
    tool_observations: int,
    fixed_sobol_steps: int,
    defaults: Optional[Dict[str, Any]] = None,
) -> bool:
    """Tell the caller whether enough data exists for a dynamic choice."""
    config = defaults or _ao_builtin_defaults()
    minimum = int(config.get("selection", {}).get("min_observations_for_dynamic", 4))
    return tool_observations >= max(minimum, 1) and tool_observations >= min(fixed_sobol_steps, minimum)


def auto_format_error(context: str, error: BaseException) -> str:
    """Return one clear English error line for OmniOpt logs."""
    return f"Auto optimizer error while {context}: {error}. The run will continue with the current generation strategy."
