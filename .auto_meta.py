"""Meta-run orchestration and publication statistics for OmniOpt AUTO runs.

The module is intentionally independent of Ax and OmniOpt imports so that it
can be tested with a small fake optimizer.  A meta run executes several normal
OmniOpt commands, each with its own run folder and its own ``.tools`` folder,
then writes one combined index and publication friendly statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

META_VERSION = 1
META_RESULTS_FILENAME = "results" + ".csv"
META_RUN_MANIFEST_FILENAME = "auto_optimizer_meta" + ".json"
META_INDEX_FILENAME = "meta_runs" + ".json" + "l"
META_STATS_FILENAME = "meta_run_stats" + ".json"
META_STATS_CSV_FILENAME = "meta_run_stats" + ".csv"
META_LEARNING_FILENAME = "auto_optimizer" + "_learning.json"
META_INDEX_LIMIT = 10000
META_STATS_LIMIT = 100
META_STATS_MAX_ROWS = 500

META_SUPPORTED_MODELS = [
    "SOBOL", "FACTORIAL", "SAASBO", "BOTORCH_MODULAR", "UNIFORM", "BO_MIXED",
    "RANDOMFOREST", "EXTERNAL_GENERATOR", "PSEUDORANDOM", "TPE",
    "OPTUNA_TPE", "OPTUNA_CMAES", "OPTUNA_GP", "OPTUNA_RANDOM", "OPTUNA_GRID",
    "OPTUNA_QMC", "OPTUNA_BruteForce", "OPTUNA_NSGAII", "OPTUNA_NSGAIII",
    "OPTUNA_MOTPE", "AUTO",
]
META_MODEL_BY_UPPER = {str(name).upper(): name for name in META_SUPPORTED_MODELS}
META_SINGLE_OBJECTIVE_ONLY = {
    "RANDOMFOREST", "TPE", "OPTUNA_TPE", "OPTUNA_CMAES", "OPTUNA_GP",
    "OPTUNA_RANDOM", "OPTUNA_GRID", "OPTUNA_QMC", "OPTUNA_BruteForce",
}
META_MULTI_OBJECTIVE_ONLY = {"OPTUNA_NSGAII", "OPTUNA_NSGAIII", "OPTUNA_MOTPE"}

PrintFunction = Callable[[str], None]
RunnerFunction = Callable[..., subprocess.CompletedProcess[str]]


@dataclass
class MetaCase:
    case_id: str
    description: str
    parameters: List[List[str]]
    run_program: str
    result_specs: List[Tuple[str, str]]
    extra_args: List[str] = field(default_factory=list)
    auto_groups: List[str] = field(default_factory=list)
    examples: List[Dict[str, Any]] = field(default_factory=list)
    formula: str = ""


@dataclass
class MetaSetting:
    setting_id: str
    description: str
    extra_args: List[str] = field(default_factory=list)
    model: str = ""


@dataclass
class MetaConfig:
    meta_run_name: str
    meta_run_id: str
    cases: List[MetaCase]
    settings: List[MetaSetting]
    seeds: List[int]
    max_eval: int
    num_random_steps: int
    num_parallel_jobs: int
    model: str
    base_args: List[str]
    output_dir: str
    tools_dir: str
    omniopt_cmd: str
    baseline_setting: str
    dry_run: bool = False
    score_mode: str = "best_so_far"
    profile: str = "full"
    fork_sobol: bool = True


def auto_meta_safe_name(value: str) -> str:
    """Return a filesystem and command friendly version of ``value``."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "meta"


def auto_meta_parse_result_specs(specs: Sequence[str]) -> List[Tuple[str, str]]:
    """Parse result specifications such as a result name with a min or max mode."""
    parsed: List[Tuple[str, str]] = []
    seen: Dict[str, str] = {}
    for spec in specs:
        text = str(spec).strip()
        if not text:
            continue
        if "=" in text:
            name, mode = text.split("=", 1)
            name = name.strip()
            mode = mode.strip().lower()
        else:
            name = text
            mode = "min"
        if not name:
            raise ValueError("A result name must not be empty.")
        if mode not in ("min", "max"):
            raise ValueError(f"Result '{name}' must use min or max, not '{mode}'.")
        if name in seen and seen[name] != mode:
            raise ValueError(f"Result '{name}' is configured with both min and max.")
        seen[name] = mode
        parsed.append((name, mode))
    if not parsed:
        raise ValueError("At least one result name is required, for example RESULT=min.")
    return parsed


def auto_meta_parse_parameters(rows: Sequence[Sequence[str]]) -> List[List[str]]:
    """Validate parameter definitions and keep the raw OmniOpt tokens."""
    parameters: List[List[str]] = []
    for row in rows:
        tokens = [str(token) for token in row]
        if not tokens or not tokens[0].strip():
            raise ValueError("Every parameter needs a name and a definition.")
        parameters.append(tokens)
    return parameters


def auto_meta_encode_program(program: str, already_encoded: bool = False) -> str:
    """Return the base64 form that OmniOpt expects for ``--run_program``."""
    if already_encoded:
        return program
    import base64

    return base64.b64encode(program.encode("utf-8")).decode("ascii")


def auto_meta_create_id(name: str) -> str:
    """Create a stable looking, unique meta run identifier."""
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    return f"{auto_meta_safe_name(name)}_{stamp}_{os.getpid()}"


def auto_meta_json_safe(value: Any) -> Any:
    """Replace non-finite floats with None so every writer stays valid JSON."""
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    if isinstance(value, dict):
        return {str(key): auto_meta_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [auto_meta_json_safe(item) for item in value]
    return value


def auto_meta_write_json(path: str, payload: Any) -> None:
    """Write JSON atomically so readers never see a half written file."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    handle, temp_path = tempfile.mkstemp(prefix=".auto_meta_", dir=directory, text=True)
    try:
        with os.fdopen(handle, mode="w", encoding="utf-8") as stream:
            json.dump(auto_meta_json_safe(payload), stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temp_path, path)
    except OSError:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def auto_meta_load_json(path: str) -> Optional[Any]:
    """Read a JSON document and return None for missing or malformed files."""
    try:
        with open(path, mode="r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def auto_meta_make_case(data: Dict[str, Any]) -> MetaCase:
    """Build and validate one case definition."""
    case_id = auto_meta_safe_name(str(data.get("id") or data.get("case_id") or "case"))
    description = str(data.get("description") or "")
    raw_parameters = data.get("parameters") or []
    if not isinstance(raw_parameters, list):
        raise ValueError(f"Case '{case_id}' needs a parameters list.")
    parameters = auto_meta_parse_parameters(raw_parameters)
    program = str(data.get("run_program") or "")
    encoded = str(data.get("run_program_b64") or "")
    if not program and not encoded:
        raise ValueError(f"Case '{case_id}' needs run_program or run_program_b64.")
    raw_results = data.get("result_names") or data.get("results") or []
    if not isinstance(raw_results, list):
        raise ValueError(f"Case '{case_id}' needs a result_names list.")
    result_specs = auto_meta_parse_result_specs([str(item) for item in raw_results])
    extra_args = [str(item) for item in (data.get("extra_args") or [])]
    raw_groups = data.get("auto_groups") or []
    if not isinstance(raw_groups, list):
        raise ValueError(f"Case '{case_id}' needs an auto_groups list.")
    auto_groups = [str(item) for item in raw_groups if str(item).strip()]
    raw_examples = data.get("examples") or []
    examples = [item for item in raw_examples if isinstance(item, dict)] if isinstance(raw_examples, list) else []
    formula = str(data.get("formula") or data.get("latex") or "")
    return MetaCase(
        case_id=case_id,
        description=description,
        parameters=parameters,
        run_program=encoded if encoded else auto_meta_encode_program(program),
        result_specs=result_specs,
        extra_args=extra_args,
        auto_groups=auto_groups,
        examples=examples,
        formula=formula,
    )


def _auto_meta_model_from_args(arguments: Sequence[str]) -> str:
    try:
        index = arguments.index("--model")
    except ValueError:
        return ""
    if index + 1 >= len(arguments):
        return ""
    return str(arguments[index + 1])


def auto_meta_make_setting(data: Dict[str, Any], index: int) -> MetaSetting:
    """Build and validate one setting definition."""
    setting_id = auto_meta_safe_name(str(data.get("id") or data.get("setting_id") or f"setting_{index}"))
    description = str(data.get("description") or "")
    extra_args = [str(item) for item in (data.get("extra_args") or [])]
    model = auto_meta_canonical_model(str(data.get("model") or _auto_meta_model_from_args(extra_args)))
    return MetaSetting(setting_id=setting_id, description=description, extra_args=extra_args, model=model)


def auto_meta_canonical_model(model: str) -> str:
    """Return the canonical model spelling, or the original text if unknown."""
    text = str(model).strip()
    if not text:
        return text
    return META_MODEL_BY_UPPER.get(text.upper(), text)


def _auto_meta_has_range_parameter(case: MetaCase) -> bool:
    for parameter in case.parameters:
        if len(parameter) > 1 and str(parameter[1]).strip().lower() == "range":
            return True
    return False


def auto_meta_model_skip_reason(
    model: str,
    case: MetaCase,
    extra_args: Sequence[str] = (),
) -> str:
    """Explain why a model/case combination cannot be executed, or return ''."""
    canonical = auto_meta_canonical_model(model)
    if not canonical:
        return "No model was configured."
    if canonical not in META_MODEL_BY_UPPER.values():
        return f"Model '{model}' is not supported by OmniOpt."
    objectives = len(case.result_specs)
    if canonical in META_SINGLE_OBJECTIVE_ONLY and objectives != 1:
        return f"{canonical} only supports one result, but the case has {objectives}."
    if canonical in META_MULTI_OBJECTIVE_ONLY and objectives < 2:
        return f"{canonical} needs at least two results, but the case has {objectives}."
    if canonical == "FACTORIAL" and _auto_meta_has_range_parameter(case):
        if "--gridsearch" not in {str(item) for item in extra_args}:
            return "FACTORIAL cannot run with range parameters without --gridsearch."
    return ""


def auto_meta_parse_seeds(raw: Any) -> List[int]:
    """Parse seeds from a list, a comma separated string or a single integer."""
    if raw is None:
        return [1]
    if isinstance(raw, int):
        return [int(raw)]
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if not parts:
            return [1]
        return [int(part) for part in parts]
    if isinstance(raw, (list, tuple)):
        seeds = [int(item) for item in raw]
        if not seeds:
            return [1]
        return seeds
    raise ValueError("Seeds must be a number or a list of numbers.")


def auto_meta_base_args_from_args(args: argparse.Namespace) -> List[str]:
    """Turn the convenient local and HPC flags into OmniOpt arguments."""
    result: List[str] = []
    pairs = (
        ("run_mode", "--run_mode"),
        ("partition", "--partition"),
        ("gpus", "--gpus"),
        ("mem_gb", "--mem_gb"),
        ("time", "--time"),
        ("worker_timeout", "--worker_timeout"),
        ("cpus_per_task", "--cpus_per_task"),
        ("nodes_per_job", "--nodes_per_job"),
    )
    for attribute, flag in pairs:
        value = getattr(args, attribute, None)
        if value is not None and str(value) != "":
            result.extend([flag, str(value)])
    return result


def _meta_cli_or_data(
    args: argparse.Namespace,
    attribute: str,
    data: Dict[str, Any],
    key: str,
    default: Any,
) -> Any:
    """Return the CLI override, then the config value, then the default."""
    value = getattr(args, attribute, None)
    if value is not None:
        return value
    return data.get(key, default)


def auto_meta_config_from_dict(
    data: Dict[str, Any],
    args: argparse.Namespace,
) -> MetaConfig:
    """Merge a JSON config file with CLI overrides into a meta configuration."""
    name = str(getattr(args, "meta_run_name", None) or data.get("meta_run_name") or "auto_meta")
    meta_run_id = str(getattr(args, "meta_run_id", None) or data.get("meta_run_id") or auto_meta_create_id(name))
    tools_dir_value = getattr(args, "tools_dir", None)
    if not tools_dir_value:
        tools_dir_value = data.get("tools_dir")
    if not tools_dir_value:
        tools_dir_value = os.environ.get("OMNIOPT_AUTO_OPTIMIZER_TOOLS_DIR")
    if not tools_dir_value:
        tools_dir_value = os.path.join(os.path.dirname(os.path.realpath(__file__)), ".tools")
    tools_dir = str(tools_dir_value)
    output_dir_value = getattr(args, "output_dir", None)
    if not output_dir_value:
        output_dir_value = data.get("output_dir")
    if not output_dir_value:
        output_dir_value = os.path.join(tools_dir, "meta_runs", auto_meta_safe_name(meta_run_id))
    output_dir = str(output_dir_value)
    profile = str(getattr(args, "profile", None) or data.get("profile") or "full").lower()
    if profile not in ("quick", "full"):
        raise ValueError("profile must be quick or full.")
    raw_seeds = _meta_cli_or_data(args, "seeds", data, "seeds", None)
    if raw_seeds is None:
        raw_seeds = [1] if profile == "quick" else [1, 2, 3, 4, 5]
    seeds = auto_meta_parse_seeds(raw_seeds)
    max_eval = int(_meta_cli_or_data(args, "max_eval", data, "max_eval", 5))
    random_steps = int(_meta_cli_or_data(args, "num_random_steps", data, "num_random_steps", 2))
    parallel_jobs = int(_meta_cli_or_data(args, "num_parallel_jobs", data, "num_parallel_jobs", 1))
    model = auto_meta_canonical_model(str(getattr(args, "model", None) or data.get("model") or "AUTO"))
    base_args = [str(item) for item in (data.get("base_args") or [])]
    base_args.extend(auto_meta_base_args_from_args(args))
    cli_extra = [str(item) for item in (getattr(args, "extra_arg", None) or [])]
    raw_cases = data.get("cases")
    if not raw_cases:
        raw_program = getattr(args, "run_program", None)
        raw_program_b64 = getattr(args, "run_program_b64", None)
        raw_parameters = getattr(args, "parameter", None) or []
        raw_results = getattr(args, "result_name", None) or []
        if not raw_results:
            raise ValueError("Provide --result-name RESULT=min or a config file with cases.")
        if not raw_program and not raw_program_b64:
            raise ValueError("Provide --run-program, --run-program-b64 or a config file with cases.")
        if not raw_parameters:
            raise ValueError("Provide at least one --parameter or a config file with cases.")
        raw_cases = [
            {
                "id": "case",
                "description": "CLI case",
                "parameters": raw_parameters,
                "run_program": raw_program,
                "run_program_b64": raw_program_b64,
                "result_names": raw_results,
                "extra_args": [],
            }
        ]
    if not isinstance(raw_cases, list):
        raise ValueError("The config needs a cases list.")
    cases = [auto_meta_make_case(case) for case in raw_cases if isinstance(case, dict)]
    if not cases:
        raise ValueError("The config did not contain a usable case.")
    raw_settings = data.get("settings")
    if raw_settings is None:
        raw_settings = [{"id": "default", "description": "Default AUTO settings", "extra_args": []}]
    if not isinstance(raw_settings, list):
        raise ValueError("The config needs a settings list.")
    settings = [
        auto_meta_make_setting(setting, index)
        for index, setting in enumerate(raw_settings)
        if isinstance(setting, dict)
    ]
    if not settings:
        raise ValueError("The config did not contain a usable setting.")
    for setting in settings:
        setting.extra_args.extend(cli_extra)
    baseline_value = getattr(args, "baseline_setting", None)
    if not baseline_value:
        baseline_value = data.get("baseline_setting")
    if not baseline_value:
        baseline_value = settings[0].setting_id
    baseline = str(baseline_value)
    score_mode = str(_meta_cli_or_data(args, "score_mode", data, "score_mode", "best_so_far")).lower()
    if score_mode not in ("final", "best_so_far", "both"):
        raise ValueError("score_mode must be final, best_so_far or both.")
    fork_sobol = bool(_meta_cli_or_data(args, "fork_sobol", data, "fork_sobol", True))
    if fork_sobol and int(max_eval) <= int(random_steps):
        raise ValueError("With SOBOL forking, max_eval must be greater than num_random_steps. Use --no-fork-sobol or increase max_eval.")
    known_settings = {setting.setting_id for setting in settings}
    if baseline not in known_settings:
        raise ValueError(f"Baseline setting '{baseline}' is not one of: {', '.join(sorted(known_settings))}.")
    omniopt_cmd_value = getattr(args, "omniopt_cmd", None)
    if not omniopt_cmd_value:
        omniopt_cmd_value = data.get("omniopt_cmd")
    if not omniopt_cmd_value:
        omniopt_cmd_value = os.environ.get("OMNIOPT_CALL")
    if not omniopt_cmd_value:
        omniopt_cmd_value = os.path.join(os.path.dirname(os.path.realpath(__file__)), "omniopt")
    omniopt_cmd = str(omniopt_cmd_value)
    return MetaConfig(
        meta_run_name=name,
        meta_run_id=meta_run_id,
        cases=cases,
        settings=settings,
        seeds=seeds,
        max_eval=max_eval,
        num_random_steps=random_steps,
        num_parallel_jobs=parallel_jobs,
        model=model,
        base_args=base_args,
        output_dir=os.path.abspath(output_dir),
        tools_dir=os.path.abspath(tools_dir),
        omniopt_cmd=omniopt_cmd,
        baseline_setting=baseline,
        dry_run=bool(getattr(args, "dry_run", False)),
        score_mode=score_mode,
        profile=profile,
        fork_sobol=fork_sobol,
    )


def auto_meta_build_command(
    config: MetaConfig,
    case: MetaCase,
    setting: MetaSetting,
    seed: int,
    experiment_name: str,
) -> List[str]:
    """Build the exact OmniOpt command for one individual run."""
    command = [
        config.omniopt_cmd,
        "--experiment_name", experiment_name,
        "--run_dir", os.path.join(config.output_dir, "runs"),
        "--seed", str(seed),
        "--max_eval", str(config.max_eval),
        "--num_random_steps", str(config.num_random_steps),
        "--num_parallel_jobs", str(config.num_parallel_jobs),
        "--model", setting.model or config.model,
    ]
    command.extend(config.base_args)
    command.extend(case.extra_args)
    command.extend(setting.extra_args)
    command.append("--run_program")
    command.append(case.run_program)
    command.append("--result_names")
    command.extend(f"{result_name}={result_mode}" for result_name, result_mode in case.result_specs)
    for parameter in case.parameters:
        command.append("--parameter")
        command.extend(parameter)
    return command


def auto_meta_build_seed_command(
    config: MetaConfig,
    case: MetaCase,
    seed: int,
    experiment_name: str,
) -> List[str]:
    """Build the shared initial SOBOL run that every optimizer forks from."""
    steps = max(1, int(config.num_random_steps))
    command = [
        config.omniopt_cmd,
        "--experiment_name", experiment_name,
        "--run_dir", os.path.join(config.output_dir, "runs"),
        "--seed", str(seed),
        "--max_eval", str(steps),
        "--num_random_steps", str(steps),
        "--num_parallel_jobs", str(config.num_parallel_jobs),
        "--model", "SOBOL",
    ]
    command.extend(config.base_args)
    command.extend(case.extra_args)
    command.append("--run_program")
    command.append(case.run_program)
    command.append("--result_names")
    command.extend(f"{result_name}={result_mode}" for result_name, result_mode in case.result_specs)
    for parameter in case.parameters:
        command.append("--parameter")
        command.extend(parameter)
    return command


def auto_meta_build_fork_command(
    config: MetaConfig,
    case: MetaCase,
    setting: MetaSetting,
    seed: int,
    experiment_name: str,
    seed_run_folder: str,
) -> List[str]:
    """Continue from the shared SOBOL run with exactly the same start points."""
    remaining = max(1, int(config.max_eval) - int(config.num_random_steps))
    command = [
        config.omniopt_cmd,
        "--experiment_name", experiment_name,
        "--run_dir", os.path.join(config.output_dir, "runs"),
        "--seed", str(seed),
        "--max_eval", str(remaining),
        "--num_random_steps", "0",
        "--num_parallel_jobs", str(config.num_parallel_jobs),
        "--model", setting.model or config.model,
        "--continue_previous_job", seed_run_folder,
    ]
    command.extend(config.base_args)
    command.extend(case.extra_args)
    command.extend(setting.extra_args)
    command.append("--run_program")
    command.append(case.run_program)
    command.append("--result_names")
    command.extend(f"{result_name}={result_mode}" for result_name, result_mode in case.result_specs)
    for parameter in case.parameters:
        command.append("--parameter")
        command.extend(parameter)
    return command


def auto_meta_read_best_values(
    results_path: str,
    result_specs: Sequence[Tuple[str, str]],
) -> Dict[str, float]:
    """Read the best completed value for every configured result."""
    best: Dict[str, float] = {}
    if not os.path.exists(results_path):
        return best
    try:
        with open(results_path, mode="r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                return best
            names = set(reader.fieldnames)
            available = [(name, mode) for name, mode in result_specs if name in names]
            if not available:
                return best
            for row in reader:
                status = str(row.get("trial_status", "COMPLETED")).upper()
                exit_code = str(row.get("exit_code", "0")).strip()
                if status not in ("COMPLETED", "") or (exit_code not in ("0", "")):
                    continue
                for name, mode in available:
                    raw = str(row.get(name, "")).strip()
                    if not raw:
                        continue
                    try:
                        value = float(raw)
                    except ValueError:
                        continue
                    if not math.isfinite(value):
                        continue
                    current = best.get(name)
                    if current is None:
                        best[name] = value
                    elif mode == "min" and value < current:
                        best[name] = value
                    elif mode == "max" and value > current:
                        best[name] = value
    except OSError:
        return best
    return best


META_STAGE_BUCKETS = (
    ("0-10", 0.10),
    ("10-30", 0.30),
    ("30-60", 0.60),
    ("60-100", 1.00),
)


def _auto_meta_is_completed(row: Dict[str, str]) -> bool:
    status = str(row.get("trial_status", "COMPLETED")).upper()
    exit_code = str(row.get("exit_code", "0")).strip()
    return status in ("COMPLETED", "") and exit_code in ("0", "")


def _auto_meta_best_so_far(values: Sequence[float], mode: str) -> List[float]:
    best: List[float] = []
    current: Optional[float] = None
    for value in values:
        if current is None:
            current = value
        elif mode == "min":
            current = min(current, value)
        else:
            current = max(current, value)
        best.append(float(current))
    return best


def _auto_meta_distribution(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {}
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {}
    absolute = [abs(value) for value in finite]
    return {
        "count": len(finite),
        "min": min(finite),
        "max": max(finite),
        "mean": statistics.mean(finite),
        "median": statistics.median(finite),
        "std": statistics.pstdev(finite) if len(finite) > 1 else 0.0,
        "span": max(finite) - min(finite),
        "abs_max": max(absolute),
        "abs_median": statistics.median(absolute),
        "near_zero_fraction": sum(1 for value in finite if abs(value) <= 1e-9) / len(finite),
        "negative_fraction": sum(1 for value in finite if value < 0.0) / len(finite),
        "positive_fraction": sum(1 for value in finite if value > 0.0) / len(finite),
        "unique_ratio": len(set(finite)) / len(finite),
    }


def _auto_meta_stage_best(best_so_far: Sequence[float]) -> Dict[str, float]:
    stages: Dict[str, float] = {}
    if not best_so_far:
        return stages
    for label, fraction in META_STAGE_BUCKETS:
        index = max(0, min(len(best_so_far) - 1, math.ceil(len(best_so_far) * fraction) - 1))
        stages[label] = float(best_so_far[index])
    return stages


def auto_meta_read_measurements(
    results_path: str,
    result_specs: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    """Read objective curves and convergence behavior from a results file.

    The learning file intentionally does not need the result names. Each
    configured result becomes one positional entry with its min/max mode and
    numeric shape, so the same measurement works for loss, accuracy or any
    other black-box output.
    """
    if not os.path.exists(results_path):
        return {"n_observations": 0, "completed": 0, "failed": 0, "results": [], "stages": {}}
    rows: List[Dict[str, str]] = []
    try:
        with open(results_path, mode="r", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except OSError:
        return {"n_observations": 0, "completed": 0, "failed": 0, "results": [], "stages": {}}
    if not rows:
        return {"n_observations": 0, "completed": 0, "failed": 0, "results": [], "stages": {}}
    fieldnames = set(rows[0].keys())
    available = [(name, mode) for name, mode in result_specs if name in fieldnames]
    completed_rows = [row for row in rows if _auto_meta_is_completed(row)]
    results: List[Dict[str, Any]] = []
    stage_accumulator: Dict[str, Dict[str, List[float]]] = {label: {} for label, _ in META_STAGE_BUCKETS}
    for name, mode in available:
        values: List[float] = []
        for row in completed_rows:
            raw = str(row.get(name, "")).strip()
            if not raw:
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            if math.isfinite(value):
                values.append(value)
        if not values:
            continue
        best_so_far = _auto_meta_best_so_far(values, mode)
        shape = _auto_meta_distribution(values)
        entry = {
            "mode": mode,
            "values": values,
            "best_so_far": best_so_far,
            "initial": values[0],
            "final_best": best_so_far[-1],
            "auc": statistics.mean(best_so_far),
            "improvement": abs(values[0] - best_so_far[-1]),
            "shape": shape,
            "stages": _auto_meta_stage_best(best_so_far),
        }
        results.append(entry)
        for label, value in entry["stages"].items():
            stage_accumulator[label].setdefault(str(len(results) - 1), []).append(value)
    stage_means: Dict[str, Dict[str, float]] = {}
    for label, per_result in stage_accumulator.items():
        if not per_result:
            continue
        stage_means[label] = {
            index: statistics.mean(values)
            for index, values in per_result.items()
            if values
        }
    return {
        "n_observations": len(rows),
        "completed": len(completed_rows),
        "failed": len(rows) - len(completed_rows),
        "results": results,
        "stages": stage_means,
    }


def auto_meta_parameter_features(case: MetaCase) -> Dict[str, Any]:
    """Summarize the black-box parameter space without domain assumptions."""
    kinds: Dict[str, int] = {}
    parameters: List[Dict[str, Any]] = []
    range_count = 0
    choice_count = 0
    log_scale_count = 0
    integer_count = 0
    for tokens in case.parameters:
        name = str(tokens[0]) if tokens else ""
        kind = str(tokens[1]).strip().lower() if len(tokens) > 1 else "unknown"
        kinds[kind] = kinds.get(kind, 0) + 1
        parameter: Dict[str, Any] = {"name": name, "kind": kind}
        if kind == "range":
            range_count += 1
            if len(tokens) >= 4:
                try:
                    parameter["lower"] = float(tokens[2])
                    parameter["upper"] = float(tokens[3])
                except ValueError:
                    pass
            value_type = str(tokens[4]).lower() if len(tokens) > 4 else "float"
            parameter["value_type"] = value_type
            if value_type == "int":
                integer_count += 1
            if len(tokens) > 5:
                parameter["log_scale"] = str(tokens[5]).lower() == "true"
                if parameter["log_scale"]:
                    log_scale_count += 1
        elif kind == "choice":
            choice_count += 1
            parameter["value_count"] = max(0, len(tokens) - 2)
        parameters.append(parameter)
    return {
        "n_parameters": len(case.parameters),
        "kinds": kinds,
        "range_count": range_count,
        "choice_count": choice_count,
        "integer_count": integer_count,
        "log_scale_count": log_scale_count,
        "parameters": parameters,
    }


def auto_meta_difficulty(features: Dict[str, Any], runtime_seconds: float = 0.0) -> str:
    """Return a small, human readable difficulty class from shape and cost."""
    count = int(features.get("n_parameters", 0))
    if count <= 3:
        label = "tiny"
    elif count <= 8:
        label = "small"
    elif count <= 20:
        label = "medium"
    elif count <= 50:
        label = "large"
    else:
        label = "very_large"
    if runtime_seconds >= 600 and label in ("tiny", "small"):
        return "expensive"
    if runtime_seconds >= 120 and label in ("tiny", "small", "medium"):
        return "costly"
    return label


def auto_meta_result_behavior(measurements: Dict[str, Any]) -> Dict[str, Any]:
    """Describe result directions and numeric behavior without result names."""
    results = measurements.get("results") if isinstance(measurements.get("results"), list) else []
    modes = [str(item.get("mode", "min")) for item in results if isinstance(item, dict)]
    shapes = [item.get("shape", {}) for item in results if isinstance(item, dict)]
    return {
        "n_objectives": len(results),
        "modes": modes,
        "all_min": bool(modes) and all(mode == "min" for mode in modes),
        "all_max": bool(modes) and all(mode == "max" for mode in modes),
        "mixed_min_max": "min" in modes and "max" in modes,
        "shapes": shapes,
    }


def auto_meta_find_run_folder(run_root: str, experiment_name: str) -> str:
    """Find the newest numbered run folder for an experiment."""
    base = os.path.join(run_root, experiment_name)
    if not os.path.isdir(base):
        return ""
    candidates: List[Tuple[int, str]] = []
    for entry in os.listdir(base):
        if not entry.isdigit():
            continue
        candidate = os.path.join(base, entry)
        if os.path.isdir(candidate):
            candidates.append((int(entry), candidate))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def auto_meta_stream_command(
    command: Sequence[str],
    env: Dict[str, str],
    log_path: str,
    printer: PrintFunction,
) -> Tuple[int, str]:
    """Run a command and stream its combined output into the console and a log."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    lines: List[str] = []
    try:
        with open(log_path, mode="w", encoding="utf-8") as log_stream:
            process = subprocess.Popen(
                list(command),
                cwd=os.path.dirname(os.path.abspath(__file__)),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            if process.stdout is None:
                return 1, "The optimizer produced no output stream."
            for line in process.stdout:
                text = line.rstrip("\n")
                lines.append(text)
                log_stream.write(line)
                log_stream.flush()
                printer(text)
            return_code = process.wait()
    except OSError as error:
        message = f"Could not start the optimizer: {error}"
        printer(message)
        return 1, message
    return return_code, "\n".join(lines)


def auto_meta_write_index(index_path: str, entries: Sequence[Dict[str, Any]]) -> str:
    """Insert or update meta run entries in the shared index without duplicates."""
    os.makedirs(os.path.dirname(os.path.abspath(index_path)), exist_ok=True)
    existing: List[Dict[str, Any]] = []
    if os.path.exists(index_path):
        try:
            with open(index_path, mode="r", encoding="utf-8") as stream:
                for line in stream:
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        value = json.loads(text)
                    except ValueError:
                        continue
                    if isinstance(value, dict):
                        existing.append(value)
        except OSError:
            existing = []
    by_key: Dict[str, Dict[str, Any]] = {}
    for entry in existing:
        key = str(entry.get("run_folder") or "")
        if not key:
            key = "|".join(
                str(entry.get(part, ""))
                for part in ("meta_run_id", "case_id", "setting_id", "seed", "run_index")
            )
        by_key[key] = entry
    for entry in entries:
        key = str(entry.get("run_folder") or "")
        if not key:
            key = "|".join(
                str(entry.get(part, ""))
                for part in ("meta_run_id", "case_id", "setting_id", "seed", "run_index")
            )
        by_key[key] = entry
    values = list(by_key.values())[-META_INDEX_LIMIT:]
    handle, temp_path = tempfile.mkstemp(prefix=".meta_index_", dir=os.path.dirname(os.path.abspath(index_path)), text=True)
    try:
        with os.fdopen(handle, mode="w", encoding="utf-8") as stream:
            for entry in values:
                stream.write(json.dumps(auto_meta_json_safe(entry), sort_keys=True) + "\n")
        os.replace(temp_path, index_path)
    except OSError:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise
    return index_path


def _summary(values: Sequence[float], mode: str) -> Dict[str, Any]:
    count = len(values)
    if count == 0:
        return {
            "count": 0, "mean": None, "median": None, "std": None,
            "stderr": None, "ci95": None, "min": None, "max": None, "best": None,
        }
    mean_value = statistics.mean(values)
    median_value = statistics.median(values)
    std_value = statistics.stdev(values) if count > 1 else 0.0
    stderr_value = std_value / math.sqrt(count)
    return {
        "count": count,
        "mean": mean_value,
        "median": median_value,
        "std": std_value,
        "stderr": stderr_value,
        "ci95": 1.96 * stderr_value,
        "min": min(values),
        "max": max(values),
        "best": min(values) if mode == "min" else max(values),
    }


def _entry_value(entry: Dict[str, Any], result_name: str) -> Optional[float]:
    if not entry.get("success"):
        return None
    values = entry.get("best_values")
    if not isinstance(values, dict):
        return None
    raw = values.get(result_name)
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def auto_meta_compute_stats(
    entries: Sequence[Dict[str, Any]],
    config: MetaConfig,
) -> Dict[str, Any]:
    """Compute publication friendly statistics per case and setting."""
    result_modes: Dict[str, str] = {}
    for case in config.cases:
        for name, mode in case.result_specs:
            result_modes[name] = mode
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for entry in entries:
        key = (str(entry.get("case_id", "")), str(entry.get("setting_id", "")))
        grouped.setdefault(key, []).append(entry)
    groups: List[Dict[str, Any]] = []
    comparisons: List[Dict[str, Any]] = []
    best_by_case: Dict[str, Dict[str, Any]] = {}
    baseline_by_seed: Dict[Tuple[str, str, int], float] = {}
    for entry in entries:
        if str(entry.get("setting_id")) != config.baseline_setting:
            continue
        seed = int(entry.get("seed", 0))
        case_id = str(entry.get("case_id", ""))
        for result_name in result_modes:
            value = _entry_value(entry, result_name)
            if value is not None:
                baseline_by_seed[(case_id, result_name, seed)] = value
    for (case_id, setting_id), group_entries in sorted(grouped.items()):
        successes = [entry for entry in group_entries if entry.get("success")]
        group: Dict[str, Any] = {
            "case_id": case_id,
            "setting_id": setting_id,
            "total": len(group_entries),
            "success_count": len(successes),
            "success_rate": (len(successes) / len(group_entries)) if group_entries else 0.0,
            "results": {},
        }
        for result_name, mode in result_modes.items():
            values = [
                value for value in (_entry_value(entry, result_name) for entry in group_entries)
                if value is not None
            ]
            result_stats = _summary(values, mode)
            baseline_values = [
                baseline_by_seed.get((case_id, result_name, int(entry.get("seed", 0))))
                for entry in group_entries
                if str(entry.get("setting_id")) == setting_id
            ]
            paired: List[float] = []
            for entry in group_entries:
                seed = int(entry.get("seed", 0))
                baseline = baseline_by_seed.get((case_id, result_name, seed))
                value = _entry_value(entry, result_name)
                if baseline is None or value is None:
                    continue
                paired.append(baseline - value if mode == "min" else value - baseline)
            paired_summary = _summary(paired, "max")
            baseline_mean = None
            valid_baseline = [value for value in baseline_values if value is not None]
            if valid_baseline:
                baseline_mean = statistics.mean(valid_baseline)
            improvement = paired_summary["mean"]
            relative = None
            if baseline_mean is not None and abs(baseline_mean) > 1e-12 and improvement is not None:
                relative = improvement / abs(baseline_mean) * 100.0
            result_stats.update(
                {
                    "mode": mode,
                    "baseline_mean": baseline_mean,
                    "improvement": improvement,
                    "improvement_ci95": paired_summary["ci95"],
                    "paired_count": paired_summary["count"],
                    "relative_improvement_pct": relative,
                }
            )
            group["results"][result_name] = result_stats
            comparisons.append(
                {
                    "case_id": case_id,
                    "setting_id": setting_id,
                    "result_name": result_name,
                    "mode": mode,
                    "baseline_setting": config.baseline_setting,
                    "baseline_mean": baseline_mean,
                    "improvement": improvement,
                    "improvement_ci95": paired_summary["ci95"],
                    "relative_improvement_pct": relative,
                    "paired_count": paired_summary["count"],
                }
            )
            if setting_id != config.baseline_setting and improvement is not None:
                current_best = best_by_case.get(result_name)
                if current_best is None or improvement > float(current_best.get("improvement", -math.inf)):
                    best_by_case[result_name] = {
                        "case_id": case_id,
                        "setting_id": setting_id,
                        "improvement": improvement,
                        "relative_improvement_pct": relative,
                        "mean": result_stats["mean"],
                    }
        groups.append(group)
    return {
        "version": META_VERSION,
        "meta_run_id": config.meta_run_id,
        "meta_run_name": config.meta_run_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "output_dir": config.output_dir,
        "baseline_setting": config.baseline_setting,
        "counts": {
            "cases": len(config.cases),
            "settings": len(config.settings),
            "seeds": len(config.seeds),
            "individual_runs": len(entries),
            "successful_runs": sum(1 for entry in entries if entry.get("success")),
        },
        "groups": groups,
        "comparisons": comparisons,
        "best_by_case": best_by_case,
    }


def auto_meta_write_stats(
    stats: Dict[str, Any],
    output_dir: str,
    tools_dir: str,
) -> Tuple[str, str, str]:
    """Write local JSON/CSV stats and insert or update the global GUI stats file."""
    json_path = os.path.join(output_dir, META_STATS_FILENAME)
    csv_path = os.path.join(output_dir, META_STATS_CSV_FILENAME)
    auto_meta_write_json(json_path, stats)
    os.makedirs(output_dir, exist_ok=True)
    fieldnames = [
        "meta_run_id", "meta_run_name", "case_id", "setting_id", "result_name",
        "mode", "count", "mean", "median", "std", "stderr", "ci95", "min", "max",
        "best", "baseline_mean", "improvement", "improvement_ci95",
        "relative_improvement_pct", "paired_count",
    ]
    with open(csv_path, mode="w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for group in stats.get("groups", []):
            for result_name, result_stats in (group.get("results") or {}).items():
                row = {
                    "meta_run_id": stats.get("meta_run_id"),
                    "meta_run_name": stats.get("meta_run_name"),
                    "case_id": group.get("case_id"),
                    "setting_id": group.get("setting_id"),
                    "result_name": result_name,
                }
                for key in fieldnames[5:]:
                    row[key] = result_stats.get(key)
                writer.writerow(row)
    global_path = os.path.join(tools_dir, META_STATS_FILENAME)
    existing = auto_meta_load_json(global_path)
    if not isinstance(existing, dict):
        existing = {"version": META_VERSION, "meta_runs": []}
    runs = existing.get("meta_runs")
    if not isinstance(runs, list):
        runs = []
    summary = {
        "version": stats.get("version"),
        "meta_run_id": stats.get("meta_run_id"),
        "meta_run_name": stats.get("meta_run_name"),
        "generated_at": stats.get("generated_at"),
        "output_dir": stats.get("output_dir"),
        "baseline_setting": stats.get("baseline_setting"),
        "counts": stats.get("counts"),
        "groups": stats.get("groups"),
        "best_by_case": stats.get("best_by_case"),
    }
    runs = [run for run in runs if not (isinstance(run, dict) and run.get("meta_run_id") == summary["meta_run_id"])]
    runs.append(summary)
    existing["meta_runs"] = runs[-META_STATS_LIMIT:]
    auto_meta_write_json(global_path, existing)
    return json_path, csv_path, global_path


def _auto_meta_result_series(entry: Dict[str, Any], specs: Sequence[Tuple[str, str]]) -> List[Dict[str, Any]]:
    """Return positional result series for one run, with a best-value fallback."""
    measurements = entry.get("measurements")
    if isinstance(measurements, dict) and isinstance(measurements.get("results"), list):
        results = measurements["results"]
        if len(results) == len(specs):
            return [item for item in results if isinstance(item, dict)]
    fallback: List[Dict[str, Any]] = []
    best_values = entry.get("best_values") if isinstance(entry.get("best_values"), dict) else {}
    for name, mode in specs:
        value = best_values.get(name)
        if value is None:
            continue
        number = float(value)
        fallback.append({
            "mode": mode,
            "values": [number],
            "best_so_far": [number],
            "initial": number,
            "final_best": number,
            "auc": number,
            "improvement": 0.0,
            "shape": {},
            "stages": {label: number for label, _fraction in META_STAGE_BUCKETS},
        })
    return fallback


def _auto_meta_normalize(values_by_model: Dict[str, float], mode: str) -> Dict[str, float]:
    if not values_by_model:
        return {}
    best = min(values_by_model.values()) if mode == "min" else max(values_by_model.values())
    worst = max(values_by_model.values()) if mode == "min" else min(values_by_model.values())
    scores: Dict[str, float] = {}
    for model, value in values_by_model.items():
        if abs(best - worst) <= 1e-15:
            scores[model] = 0.5
        elif mode == "min":
            scores[model] = (worst - value) / (worst - best)
        else:
            scores[model] = (value - worst) / (best - worst)
        scores[model] = max(0.0, min(1.0, scores[model]))
    return scores


def _auto_meta_group_scores(
    case_scores: Dict[str, Dict[str, float]],
    case_groups: Dict[str, List[str]],
) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, Dict[str, List[float]]] = {}
    for case_id, model_scores in case_scores.items():
        for group in case_groups.get(case_id, []):
            for model, score in model_scores.items():
                grouped.setdefault(group, {}).setdefault(model, []).append(score)
    return {
        group: {
            model: round(statistics.mean(series), 4)
            for model, series in sorted(model_values.items())
        }
        for group, model_values in sorted(grouped.items())
    }


def _auto_meta_best_by_group(groups: Dict[str, Dict[str, float]]) -> Dict[str, str]:
    return {
        group: max(model_values.items(), key=lambda item: item[1])[0]
        for group, model_values in groups.items()
        if model_values
    }


def _auto_meta_case_scores(
    raw: Dict[str, Dict[str, Dict[str, List[float]]]],
    case_specs: Dict[str, List[Tuple[str, str]]],
    metric: str,
) -> Dict[str, Dict[str, float]]:
    case_scores: Dict[str, Dict[str, float]] = {}
    for case_id, model_values in raw.items():
        modes = dict(case_specs.get(case_id, []))
        per_result: Dict[int, Dict[str, float]] = {}
        for model, result_map in model_values.items():
            for index, series in result_map.items():
                if not series:
                    continue
                per_result.setdefault(index, {})[model] = (
                    statistics.mean(series)
                )
        if not per_result:
            continue
        combined: Dict[str, List[float]] = {}
        for index_key, means in per_result.items():
            index = int(index_key)
            specs = case_specs.get(case_id, [])
            mode = specs[index][1] if index < len(specs) else "min"
            for model, score in _auto_meta_normalize(means, mode).items():
                combined.setdefault(model, []).append(score)
        case_scores[case_id] = {
            model: statistics.mean(scores) for model, scores in combined.items()
        }
    return case_scores


def auto_meta_build_learning(
    entries: Sequence[Dict[str, Any]],
    config: MetaConfig,
) -> Dict[str, Any]:
    """Turn explicit model benchmark runs into AUTO group/model measurements."""
    case_specs = {case.case_id: case.result_specs for case in config.cases}
    case_groups = {case.case_id: list(case.auto_groups) for case in config.cases}
    case_by_id = {case.case_id: case for case in config.cases}
    settings_models = {auto_meta_canonical_model(setting.model) for setting in config.settings if setting.model}
    final_values: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    auc_values: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    stage_values: Dict[str, Dict[str, Dict[str, Dict[str, List[float]]]]] = {
        label: {} for label, _fraction in META_STAGE_BUCKETS
    }
    case_models: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        if not entry.get("success"):
            continue
        case_id = str(entry.get("case_id", ""))
        model = auto_meta_canonical_model(str(entry.get("model", "")))
        if not case_id or not model:
            continue
        if not case_groups.get(case_id) and isinstance(entry.get("auto_groups"), list):
            case_groups[case_id] = [str(item) for item in entry["auto_groups"]]
        specs = case_specs.get(case_id, [])
        series = _auto_meta_result_series(entry, specs)
        if not series:
            continue
        for index, result in enumerate(series):
            mode = str(result.get("mode", specs[index][1] if index < len(specs) else "min"))
            final = result.get("final_best")
            auc = result.get("auc")
            if final is not None:
                final_values.setdefault(case_id, {}).setdefault(model, {}).setdefault(str(index), []).append(float(final))
            if auc is not None:
                auc_values.setdefault(case_id, {}).setdefault(model, {}).setdefault(str(index), []).append(float(auc))
            stages = result.get("stages") if isinstance(result.get("stages"), dict) else {}
            for label in stage_values:
                value = stages.get(label)
                if value is not None:
                    stage_values[label].setdefault(case_id, {}).setdefault(model, {}).setdefault(str(index), []).append(float(value))
        model_summary = case_models.setdefault(case_id, {}).setdefault(model, {
            "seeds": [],
            "runs": [],
            "final": [],
            "auc": [],
            "stages": {},
            "curves": [],
            "result_modes": [mode for _name, mode in specs],
        })
        model_summary["seeds"].append(entry.get("seed"))
        model_summary["runs"].append({
            "seed": entry.get("seed"),
            "run_folder": entry.get("run_folder", ""),
            "runtime_seconds": entry.get("runtime_seconds"),
            "success": bool(entry.get("success")),
        })
        model_summary["final"].append([result.get("final_best") for result in series])
        model_summary["auc"].append([result.get("auc") for result in series])
        model_summary["curves"].append([
            {
                "mode": result.get("mode"),
                "values": result.get("values", []),
                "best_so_far": result.get("best_so_far", []),
                "auc": result.get("auc"),
                "final_best": result.get("final_best"),
                "improvement": result.get("improvement"),
                "stages": result.get("stages", {}),
                "shape": result.get("shape", {}),
            }
            for result in series
        ])
        for label in stage_values:
            model_summary["stages"].setdefault(label, []).append(
                [result.get("stages", {}).get(label) for result in series]
            )
    case_scores = _auto_meta_case_scores(final_values, case_specs, "final")
    case_auc_scores = _auto_meta_case_scores(auc_values, case_specs, "auc")
    case_stage_scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    for label, values in stage_values.items():
        scores = _auto_meta_case_scores(values, case_specs, label)
        if scores:
            case_stage_scores[label] = scores
    groups_final = _auto_meta_group_scores(case_scores, case_groups)
    groups_auc = _auto_meta_group_scores(case_auc_scores, case_groups)
    groups_combined: Dict[str, Dict[str, List[float]]] = {}
    for source in (groups_final, groups_auc):
        for group, model_values in source.items():
            for model, score in model_values.items():
                groups_combined.setdefault(group, {}).setdefault(model, []).append(score)
    groups_combined_scores = {
        group: {
            model: round(statistics.mean(series), 4)
            for model, series in sorted(model_values.items())
        }
        for group, model_values in sorted(groups_combined.items())
    }
    score_mode = str(getattr(config, "score_mode", "best_so_far") or "best_so_far").lower()
    if score_mode == "final":
        groups = groups_final
    elif score_mode == "both":
        groups = groups_combined_scores
    else:
        groups = groups_auc
    best_by_group = _auto_meta_best_by_group(groups)
    stage_groups: Dict[str, Dict[str, Dict[str, float]]] = {}
    stage_best: Dict[str, Dict[str, str]] = {}
    for label, scores in case_stage_scores.items():
        grouped = _auto_meta_group_scores(scores, case_groups)
        if grouped:
            stage_groups[label] = grouped
            stage_best[label] = _auto_meta_best_by_group(grouped)
    provenance_cases: List[Dict[str, Any]] = []
    difficulty_scores: Dict[str, Dict[str, List[float]]] = {}
    for case in config.cases:
        measurements = case_models.get(case.case_id, {})
        features = auto_meta_parameter_features(case)
        runtimes = [
            float(run.get("runtime_seconds") or 0.0)
            for model_info in measurements.values()
            for run in model_info.get("runs", [])
        ]
        average_runtime = statistics.mean(runtimes) if runtimes else 0.0
        difficulty = auto_meta_difficulty(features, average_runtime)
        for model, score in case_scores.get(case.case_id, {}).items():
            difficulty_scores.setdefault(difficulty, {}).setdefault(model, []).append(score)
        provenance_cases.append({
            "case_id": case.case_id,
            "description": case.description,
            "auto_groups": list(case.auto_groups),
            "formula": case.formula,
            "difficulty": difficulty,
            "average_runtime_seconds": average_runtime,
            "parameter_features": features,
            "result_behavior": {
                "n_objectives": len(case.result_specs),
                "modes": [mode for _name, mode in case.result_specs],
            },
            "models": measurements,
            "examples": getattr(case, "examples", []),
        })
    difficulty_model_scores = {
        difficulty: {
            model: round(statistics.mean(series), 4)
            for model, series in sorted(model_values.items())
        }
        for difficulty, model_values in sorted(difficulty_scores.items())
    }
    group_evidence: Dict[str, Dict[str, int]] = {}
    for case_id, models in case_models.items():
        for model, info in models.items():
            count = len(info.get("seeds", []))
            for group in case_groups.get(case_id, []):
                group_evidence.setdefault(group, {})
                group_evidence[group][model] = group_evidence[group].get(model, 0) + count
    return {
        "version": META_VERSION,
        "kind": "omniopt_auto_optimizer_learning",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta_run_id": config.meta_run_id,
        "meta_run_name": config.meta_run_name,
        "seeds": list(config.seeds),
        "score_mode": score_mode,
        "models": sorted(model for model in settings_models if model),
        "groups": groups,
        "groups_by_metric": {
            "final": groups_final,
            "best_so_far": groups_auc,
            "combined": groups_combined_scores,
        },
        "best_model_by_group": best_by_group,
        "group_evidence": group_evidence,
        "stage_groups": stage_groups,
        "stage_best_model_by_group": stage_best,
        "case_scores": case_scores,
        "case_auc_scores": case_auc_scores,
        "case_stage_scores": case_stage_scores,
        "difficulty_model_scores": difficulty_model_scores,
        "provenance": {
            "output_dir": config.output_dir,
            "baseline_setting": config.baseline_setting,
            "score_mode": score_mode,
            "cases": provenance_cases,
        },
    }


def _auto_meta_result_quality(measurements: Dict[str, Any]) -> float:
    """Return a bounded relative-improvement quality for cross-run summaries."""
    values: List[float] = []
    for result in measurements.get("results", []) if isinstance(measurements.get("results"), list) else []:
        initial = result.get("initial")
        final = result.get("final_best")
        if initial is None or final is None:
            continue
        scale = max(abs(float(initial)), abs(float(final)), 1e-12)
        relative = abs(float(initial) - float(final)) / scale
        values.append(1.0 - math.exp(-max(0.0, relative)))
    return statistics.mean(values) if values else 0.0


def auto_meta_record_real_run(
    learning_path: str,
    run_folder: str,
    result_specs: Sequence[Tuple[str, str]],
    model: str,
    selected_model: str,
    labels: Sequence[str],
    groups: Dict[str, Any],
    n_observations: int,
    parameter_features: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
    examples: Optional[Sequence[Dict[str, Any]]] = None,
    max_real_runs: int = 2000,
) -> Dict[str, Any]:
    """Append or replace one real AUTO run in the shared learning file.

    This only touches measurement data. It never changes the current run's
    optimizer choice, so runs with fixed non-AUTO models behave exactly as
    before.
    """
    learning = auto_meta_load_json(learning_path)
    if not isinstance(learning, dict):
        learning = {
            "version": META_VERSION,
            "kind": "omniopt_auto_optimizer_learning",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "groups": {},
            "best_model_by_group": {},
            "real_runs": [],
            "real_run_group_model_scores": {},
        }
    results_path = os.path.join(run_folder, META_RESULTS_FILENAME)
    measurements = auto_meta_read_measurements(results_path, result_specs)
    features = dict(parameter_features or {})
    runtime_metrics = metrics.get("runtime_metrics", {}) if isinstance(metrics, dict) else {}
    average_runtime = float(runtime_metrics.get("median_run_time", 0.0) or 0.0)
    difficulty = auto_meta_difficulty(features, average_runtime)
    quality = _auto_meta_result_quality(measurements)
    record = {
        "run_folder": os.path.abspath(run_folder),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": auto_meta_canonical_model(model),
        "selected_model": auto_meta_canonical_model(selected_model),
        "seed": seed,
        "labels": list(labels),
        "groups": groups,
        "n_observations": int(n_observations),
        "parameter_features": features,
        "result_behavior": auto_meta_result_behavior(measurements),
        "measurements": measurements,
        "difficulty": difficulty,
        "quality": quality,
        "examples": [item for item in (examples or []) if isinstance(item, dict)],
    }
    real_runs = learning.get("real_runs")
    if not isinstance(real_runs, list):
        real_runs = []
    real_runs = [
        run for run in real_runs
        if not (isinstance(run, dict) and run.get("run_folder") == record["run_folder"])
    ]
    real_runs.append(record)
    learning["real_runs"] = real_runs[-max_real_runs:]
    learning["generated_at"] = record["updated_at"]
    grouped_quality: Dict[str, Dict[str, List[float]]] = {}
    for run in learning["real_runs"]:
        if not isinstance(run, dict):
            continue
        run_model = str(run.get("selected_model") or "")
        run_quality = float(run.get("quality", 0.0) or 0.0)
        for group in run.get("labels", []) if isinstance(run.get("labels"), list) else []:
            grouped_quality.setdefault(str(group), {}).setdefault(run_model, []).append(run_quality)
    learning["real_run_group_model_scores"] = {
        group: {
            model: {"count": len(series), "score": round(statistics.mean(series), 6)}
            for model, series in sorted(model_values.items())
            if series
        }
        for group, model_values in sorted(grouped_quality.items())
    }
    auto_meta_write_json(learning_path, learning)
    return record


def _auto_meta_group_evidence(learning: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    evidence = learning.get("group_evidence")
    if isinstance(evidence, dict):
        return {
            str(group): {
                str(model): int(count)
                for model, count in model_counts.items()
                if isinstance(count, (int, float))
            }
            for group, model_counts in evidence.items()
            if isinstance(model_counts, dict)
        }
    inferred: Dict[str, Dict[str, int]] = {}
    cases = learning.get("provenance", {}).get("cases", [])
    if not isinstance(cases, list):
        return inferred
    for case in cases:
        if not isinstance(case, dict):
            continue
        groups = case.get("auto_groups", []) if isinstance(case.get("auto_groups"), list) else []
        models = case.get("models", {}) if isinstance(case.get("models"), dict) else {}
        for model, info in models.items():
            count = len(info.get("seeds", [])) if isinstance(info, dict) else 0
            for group in groups:
                inferred.setdefault(str(group), {})
                inferred[str(group)][str(model)] = inferred[str(group)].get(str(model), 0) + count
    return inferred


def _auto_meta_merge_learning(existing: Any, new: Dict[str, Any]) -> Dict[str, Any]:
    """Merge weighted group evidence while preserving real-run measurements."""
    if not isinstance(existing, dict) or not existing:
        return new
    if str(existing.get("meta_run_id", "")) == str(new.get("meta_run_id", "")):
        merged = dict(new)
        for key in ("real_runs", "real_run_group_model_scores"):
            if key in existing:
                merged[key] = existing[key]
        return merged
    old_groups = existing.get("groups")
    new_groups = new.get("groups")
    if not isinstance(old_groups, dict) or not isinstance(new_groups, dict):
        merged = dict(new)
        if isinstance(existing.get("real_runs"), list):
            merged["real_runs"] = existing["real_runs"]
        if isinstance(existing.get("real_run_group_model_scores"), dict):
            merged["real_run_group_model_scores"] = existing["real_run_group_model_scores"]
        return merged
    old_evidence = _auto_meta_group_evidence(existing)
    new_evidence = _auto_meta_group_evidence(new)
    merged_groups: Dict[str, Dict[str, float]] = {}
    for group in sorted(set(old_groups) | set(new_groups)):
        old_scores = old_groups.get(group, {}) if isinstance(old_groups.get(group), dict) else {}
        new_scores = new_groups.get(group, {}) if isinstance(new_groups.get(group), dict) else {}
        merged_models: Dict[str, float] = {}
        for model in sorted(set(old_scores) | set(new_scores)):
            old_score = old_scores.get(model, new_scores.get(model))
            new_score = new_scores.get(model, old_scores.get(model))
            if not isinstance(old_score, (int, float)) or not isinstance(new_score, (int, float)):
                continue
            old_count = old_evidence.get(group, {}).get(model, 1)
            new_count = new_evidence.get(group, {}).get(model, 1)
            total = max(1, old_count + new_count)
            merged_models[model] = round((float(old_score) * old_count + float(new_score) * new_count) / total, 6)
        if merged_models:
            merged_groups[group] = merged_models
    merged = dict(new)
    merged["groups"] = merged_groups
    merged["best_model_by_group"] = _auto_meta_best_by_group(merged_groups)
    merged["group_evidence"] = {
        group: {
            model: old_evidence.get(group, {}).get(model, 0) + new_evidence.get(group, {}).get(model, 0)
            for model in set(old_evidence.get(group, {})) | set(new_evidence.get(group, {}))
        }
        for group in set(old_evidence) | set(new_evidence)
    }
    for key in ("real_runs", "real_run_group_model_scores"):
        if key in existing:
            merged[key] = existing[key]
    return merged


def auto_meta_write_learning(
    learning: Dict[str, Any],
    output_dir: str,
    tools_dir: str,
) -> Tuple[str, str]:
    """Write learned scores locally and merge them into the shared learning file."""
    if not learning.get("groups"):
        return "", ""
    local_path = os.path.join(output_dir, META_LEARNING_FILENAME)
    global_path = os.path.join(tools_dir, META_LEARNING_FILENAME)
    existing = auto_meta_load_json(global_path)
    merged = _auto_meta_merge_learning(existing, learning)
    auto_meta_write_json(local_path, merged)
    auto_meta_write_json(global_path, merged)
    return local_path, global_path


def auto_meta_write_progress(
    tools_dir: str,
    output_dir: str,
    meta_run_id: str,
    meta_run_name: str,
    case_id: str,
    setting_id: str,
    result_name: str,
    values: Sequence[float],
    total: int,
    success_count: int,
) -> Tuple[str, str, str]:
    """Write a live statistics snapshot while the outer optimization is running."""
    result_stats = _summary(values, "min")
    result_stats.update(
        {
            "mode": "min",
            "baseline_mean": None,
            "improvement": None,
            "improvement_ci95": None,
            "paired_count": 0,
            "relative_improvement_pct": None,
        }
    )
    stats: Dict[str, Any] = {
        "version": META_VERSION,
        "meta_run_id": meta_run_id,
        "meta_run_name": meta_run_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "output_dir": output_dir,
        "baseline_setting": "",
        "counts": {
            "cases": 1,
            "settings": 1,
            "seeds": total,
            "individual_runs": total,
            "successful_runs": success_count,
        },
        "groups": [
            {
                "case_id": case_id,
                "setting_id": setting_id,
                "total": total,
                "success_count": success_count,
                "success_rate": (success_count / total) if total else 0.0,
                "results": {result_name: result_stats},
            }
        ],
        "comparisons": [],
        "best_by_case": {},
    }
    return auto_meta_write_stats(stats, output_dir, tools_dir)


def auto_meta_run(
    config: MetaConfig,
    printer: PrintFunction = print,
) -> Dict[str, Any]:
    """Execute every case, setting and seed and return the run summary."""
    os.makedirs(config.output_dir, exist_ok=True)
    run_root = os.path.join(config.output_dir, "runs")
    log_root = os.path.join(config.output_dir, "logs")
    os.makedirs(run_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    total = len(config.cases) * len(config.settings) * len(config.seeds)
    index = 0
    seed_cache: Dict[Tuple[str, int], str] = {}
    for case in config.cases:
        for seed in config.seeds:
            seed_folder = ""
            if config.fork_sobol and int(config.num_random_steps) > 0:
                seed_name = auto_meta_safe_name(
                    f"{config.meta_run_id}_{case.case_id}_s{seed}_sobol_seed"
                )
                seed_command = auto_meta_build_seed_command(config, case, seed, seed_name)
                if config.dry_run:
                    printer("[auto-meta] dry run seed: " + " ".join(shlex.quote(part) for part in seed_command))
                    seed_folder = "<dry-run-seed>"
                else:
                    seed_tools = os.path.join(config.output_dir, "run_tools", seed_name)
                    os.makedirs(seed_tools, exist_ok=True)
                    seed_env = os.environ.copy()
                    seed_env["OMNIOPT_AUTO_OPTIMIZER_TOOLS_DIR"] = seed_tools
                    seed_env["DONT_SHOW_DONT_INSTALL_MESSAGE"] = "1"
                    seed_log = os.path.join(log_root, seed_name + ".log")
                    printer(f"[auto-meta] seed SOBOL case={case.case_id} seed={seed}")
                    seed_rc, _seed_output = auto_meta_stream_command(seed_command, seed_env, seed_log, printer)
                    if seed_rc == 0:
                        seed_folder = auto_meta_find_run_folder(run_root, seed_name)
                    if not seed_folder:
                        printer(
                            f"[auto-meta] seed run failed for case={case.case_id} seed={seed}; "
                            "falling back to independent runs for this case/seed."
                        )
                seed_cache[(case.case_id, seed)] = seed_folder
            for setting in config.settings:
                skip_reason = auto_meta_model_skip_reason(
                    setting.model or config.model,
                    case,
                    [*config.base_args, *case.extra_args, *setting.extra_args],
                )
                index += 1
                experiment_name = auto_meta_safe_name(
                    f"{config.meta_run_id}_{case.case_id}_{setting.setting_id}_s{seed}"
                )
                if skip_reason:
                    skipped_entry = {
                        "version": META_VERSION,
                        "kind": "omniopt_auto_optimizer_meta_run_skipped",
                        "meta_run_id": config.meta_run_id,
                        "meta_run_name": config.meta_run_name,
                        "case_id": case.case_id,
                        "setting_id": setting.setting_id,
                        "model": setting.model or config.model,
                        "seed": seed,
                        "reason": skip_reason,
                    }
                    skipped.append(skipped_entry)
                    auto_meta_write_index(os.path.join(config.tools_dir, META_INDEX_FILENAME), [skipped_entry])
                    printer(
                        f"[auto-meta] {index}/{total} skip case={case.case_id} "
                        f"setting={setting.setting_id} model={setting.model or config.model}: {skip_reason}"
                    )
                    continue
                seed_folder = seed_cache.get((case.case_id, seed), "")
                if seed_folder:
                    command = auto_meta_build_fork_command(
                        config, case, setting, seed, experiment_name, seed_folder
                    )
                    fork_mode = "exact_sobol"
                else:
                    command = auto_meta_build_command(config, case, setting, seed, experiment_name)
                    fork_mode = "independent"
                printer(
                    f"[auto-meta] {index}/{total} case={case.case_id} "
                    f"setting={setting.setting_id} seed={seed} fork={fork_mode}"
                )
                if config.dry_run:
                    printer("[auto-meta] dry run: " + " ".join(shlex.quote(part) for part in command))
                    continue
                per_run_tools = os.path.join(config.output_dir, "run_tools", experiment_name)
                os.makedirs(per_run_tools, exist_ok=True)
                env = os.environ.copy()
                env["OMNIOPT_AUTO_OPTIMIZER_TOOLS_DIR"] = per_run_tools
                env["DONT_SHOW_DONT_INSTALL_MESSAGE"] = "1"
                log_path = os.path.join(log_root, experiment_name + ".log")
                started = time.time()
                return_code, output_text = auto_meta_stream_command(command, env, log_path, printer)
                elapsed = time.time() - started
                run_folder = auto_meta_find_run_folder(run_root, experiment_name)
                results_path = os.path.join(run_folder, META_RESULTS_FILENAME) if run_folder else ""
                best_values = auto_meta_read_best_values(
                    results_path,
                    case.result_specs,
                ) if run_folder else {}
                measurements = auto_meta_read_measurements(results_path, case.result_specs) if run_folder else {}
                parameter_features = auto_meta_parameter_features(case)
                result_behavior = auto_meta_result_behavior(measurements)
                success = return_code == 0 and bool(best_values)
                run_manifest = auto_meta_load_json(
                    os.path.join(run_folder, META_RUN_MANIFEST_FILENAME)
                ) if run_folder else None
                if not isinstance(run_manifest, dict):
                    run_manifest = {}
                error = ""
                if not run_folder:
                    error = "No OmniOpt run folder was created."
                elif not best_values:
                    error = "No completed result was found in the result file."
                elif return_code != 0:
                    error = f"OmniOpt exited with code {return_code}."
                entry = {
                    "version": META_VERSION,
                    "kind": "omniopt_auto_optimizer_meta_run_instance",
                    "meta_run_id": config.meta_run_id,
                    "meta_run_name": config.meta_run_name,
                    "case_id": case.case_id,
                    "case_description": case.description,
                    "auto_groups": list(case.auto_groups),
                    "setting_id": setting.setting_id,
                    "setting_description": setting.description,
                    "model": setting.model or config.model,
                    "seed": seed,
                    "fork_mode": fork_mode,
                    "seed_run_folder": seed_folder,
                    "run_index": index,
                    "run_folder": os.path.abspath(run_folder) if run_folder else "",
                    "output_dir": config.output_dir,
                    "tools_dir": per_run_tools,
                    "log_path": log_path,
                    "command": " ".join(shlex.quote(part) for part in command),
                    "exit_code": return_code,
                    "success": success,
                    "runtime_seconds": elapsed,
                    "best_values": best_values,
                    "result_modes": [mode for _, mode in case.result_specs],
                    "measurements": measurements,
                    "parameter_features": parameter_features,
                    "result_behavior": result_behavior,
                    "selected_model": run_manifest.get("selected_model", ""),
                    "labels": run_manifest.get("labels", []),
                    "n_observations": run_manifest.get("n_observations", 0),
                    "explanation": run_manifest.get("explanation", []),
                    "error": error,
                    "output_tail": output_text.splitlines()[-20:],
                }
                entries.append(entry)
                auto_meta_write_index(os.path.join(config.tools_dir, META_INDEX_FILENAME), entries[-1:])
                live_stats = auto_meta_compute_stats(entries, config)
                auto_meta_write_stats(live_stats, config.output_dir, config.tools_dir)
                auto_meta_write_learning(
                    auto_meta_build_learning(entries, config),
                    config.output_dir,
                    config.tools_dir,
                )
    manifest = {
        "version": META_VERSION,
        "kind": "omniopt_auto_optimizer_meta_run",
        "meta_run_id": config.meta_run_id,
        "meta_run_name": config.meta_run_name,
        "output_dir": config.output_dir,
        "tools_dir": config.tools_dir,
        "model": config.model,
        "seeds": config.seeds,
        "profile": config.profile,
        "score_mode": config.score_mode,
        "fork_sobol": config.fork_sobol,
        "cases": [case.case_id for case in config.cases],
        "settings": [setting.setting_id for setting in config.settings],
        "dry_run": config.dry_run,
        "entries": entries,
        "skipped": skipped,
    }
    auto_meta_write_json(os.path.join(config.output_dir, "manifest.json"), manifest)
    if not config.dry_run:
        auto_meta_write_index(os.path.join(config.tools_dir, META_INDEX_FILENAME), entries)
        stats = auto_meta_compute_stats(entries, config)
        json_path, csv_path, global_path = auto_meta_write_stats(stats, config.output_dir, config.tools_dir)
        learning_path, global_learning_path = auto_meta_write_learning(
            auto_meta_build_learning(entries, config),
            config.output_dir,
            config.tools_dir,
        )
        manifest["stats_json"] = json_path
        manifest["stats_csv"] = csv_path
        manifest["global_stats_json"] = global_path
        manifest["learning_json"] = learning_path
        manifest["global_learning_json"] = global_learning_path
        auto_meta_write_json(os.path.join(config.output_dir, "manifest.json"), manifest)
    return manifest


def auto_meta_build_parser() -> argparse.ArgumentParser:
    """Build the command line parser for ``omniopt_auto_meta``."""
    parser = argparse.ArgumentParser(
        description="Run several OmniOpt AUTO configurations and write publication statistics."
    )
    parser.add_argument("--config", help="JSON file with cases and AUTO settings.")
    parser.add_argument("--meta-run-name", default=None, help="Human readable meta run name.")
    parser.add_argument("--meta-run-id", default=None, help="Explicit unique meta run id.")
    parser.add_argument("--output-dir", default=None, help="Folder for run folders and statistics.")
    parser.add_argument("--tools-dir", default=None, help="Folder that receives the shared meta index.")
    parser.add_argument("--omniopt-cmd", default=None, help="Path to the omniopt executable.")
    parser.add_argument("--model", default=None, help="OmniOpt model, normally AUTO.")
    parser.add_argument("--profile", choices=("quick", "full"), default=None, help="quick=1 seed, full=5 seeds when --seeds is not given.")
    parser.add_argument("--seeds", default=None, help="Comma separated seeds, for example 1,2,3.")
    parser.add_argument("--max-eval", type=int, default=None, help="Completed evaluations per run.")
    parser.add_argument("--num-random-steps", type=int, default=None, help="Fixed SOBOL steps per run.")
    parser.add_argument("--num-parallel-jobs", type=int, default=None, help="Parallel workers per run.")
    parser.add_argument("--run-mode", choices=("local", "slurm"), default=None, help="Where to execute each run.")
    parser.add_argument("--partition", default=None, help="Slurm partition for HPC runs.")
    parser.add_argument("--gpus", default=None, help="GPUs per worker.")
    parser.add_argument("--mem-gb", dest="mem_gb", default=None, help="Memory per worker in GB.")
    parser.add_argument("--time", default=None, help="Wall time per worker.")
    parser.add_argument("--worker-timeout", dest="worker_timeout", default=None, help="Worker timeout.")
    parser.add_argument("--cpus-per-task", dest="cpus_per_task", default=None, help="CPUs per task.")
    parser.add_argument("--nodes-per-job", dest="nodes_per_job", default=None, help="Nodes per job.")
    parser.add_argument("--parameter", action="append", nargs="+", default=None, help="One OmniOpt parameter definition.")
    parser.add_argument("--run-program", default=None, help="Plain shell command used by the worker.")
    parser.add_argument("--run-program-b64", default=None, help="Base64 encoded worker command.")
    parser.add_argument("--result-name", action="append", default=None, help="Result name and mode, for example loss" + "=" + "min.")
    parser.add_argument("--extra-arg", action="append", default=None, help="Extra OmniOpt flag added to every setting.")
    parser.add_argument("--baseline-setting", default=None, help="Setting used for paired comparisons.")
    parser.add_argument("--score-mode", choices=("final", "best_so_far", "both"), default=None, help="Optimizer comparison metric: final best, best-so-far AUC, or both.")
    parser.add_argument("--no-fork-sobol", dest="fork_sobol", action="store_false", default=None, help="Run every setting independently instead of forking the same initial SOBOL points.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--debug", action="store_true", help="Show a traceback for unexpected errors.")
    return parser


def _auto_meta_normalize_extra_args(argv: Sequence[str]) -> List[str]:
    """Allow ``--extra-arg --flag`` without argparse eating the flag as an option."""
    normalized: List[str] = []
    index = 0
    while index < len(argv):
        token = str(argv[index])
        if token == "--extra-arg" and index + 1 < len(argv):
            normalized.append("--extra-arg=" + str(argv[index + 1]))
            index += 2
            continue
        normalized.append(token)
        index += 1
    return normalized


def auto_meta_main(argv: Optional[Sequence[str]] = None, printer: PrintFunction = print) -> int:
    """CLI entry point used by the root ``omniopt_auto_meta`` script."""
    parser = auto_meta_build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_auto_meta_normalize_extra_args(raw_argv))
    try:
        data: Dict[str, Any] = {}
        if args.config:
            loaded = auto_meta_load_json(args.config)
            if not isinstance(loaded, dict):
                printer(f"[auto-meta] Could not read a JSON object from {args.config}.")
                return 2
            data = loaded
        config = auto_meta_config_from_dict(data, args)
        printer(f"[auto-meta] meta run: {config.meta_run_id}")
        printer(f"[auto-meta] output:   {config.output_dir}")
        printer(f"[auto-meta] cases:    {', '.join(case.case_id for case in config.cases)}")
        printer(f"[auto-meta] settings: {', '.join(setting.setting_id for setting in config.settings)}")
        printer(f"[auto-meta] profile:  {config.profile}")
        printer(f"[auto-meta] seeds:    {', '.join(str(seed) for seed in config.seeds)}")
        manifest = auto_meta_run(config, printer=printer)
        if config.dry_run:
            printer("[auto-meta] dry run finished.")
            return 0
        success = sum(1 for entry in manifest["entries"] if entry.get("success"))
        total = len(manifest["entries"])
        printer(f"[auto-meta] finished: {success}/{total} individual runs successful")
        printer(f"[auto-meta] stats:    {manifest.get('stats_json', '')}")
        printer(f"[auto-meta] csv:      {manifest.get('stats_csv', '')}")
        printer(f"[auto-meta] learning: {manifest.get('global_learning_json', '')}")
        printer(f"[auto-meta] index:    {os.path.join(config.tools_dir, META_INDEX_FILENAME)}")
        printer("[auto-meta] GUI:      .gui/auto_optimizer.php")
        return 0 if success == total else 1
    except (OSError, ValueError, KeyError) as error:
        printer(f"[auto-meta] Error: {error}")
        printer("[auto-meta] Check the config file, the seeds, the parameter definitions and the result names.")
        if args.debug:
            import traceback

            traceback.print_exc()
        return 2
    except Exception as error:
        printer(f"[auto-meta] Unexpected error: {error}")
        printer("[auto-meta] Re-run with --debug for a traceback, or use a smaller --max-eval.")
        if args.debug:
            import traceback

            traceback.print_exc()
        return 3
