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
    return MetaCase(
        case_id=case_id,
        description=description,
        parameters=parameters,
        run_program=encoded if encoded else auto_meta_encode_program(program),
        result_specs=result_specs,
        extra_args=extra_args,
        auto_groups=auto_groups,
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
    model = str(data.get("model") or _auto_meta_model_from_args(extra_args))
    return MetaSetting(setting_id=setting_id, description=description, extra_args=extra_args, model=model)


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
    seeds = auto_meta_parse_seeds(_meta_cli_or_data(args, "seeds", data, "seeds", None))
    max_eval = int(_meta_cli_or_data(args, "max_eval", data, "max_eval", 5))
    random_steps = int(_meta_cli_or_data(args, "num_random_steps", data, "num_random_steps", 2))
    parallel_jobs = int(_meta_cli_or_data(args, "num_parallel_jobs", data, "num_parallel_jobs", 1))
    model = str(getattr(args, "model", None) or data.get("model") or "AUTO")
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


def auto_meta_build_learning(
    entries: Sequence[Dict[str, Any]],
    config: MetaConfig,
) -> Dict[str, Any]:
    """Turn explicit model benchmark runs into AUTO group/model scores."""
    case_specs = {case.case_id: case.result_specs for case in config.cases}
    case_groups = {case.case_id: list(case.auto_groups) for case in config.cases}
    settings_models = {setting.model for setting in config.settings if setting.model}
    values: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for entry in entries:
        if not entry.get("success"):
            continue
        case_id = str(entry.get("case_id", ""))
        model = str(entry.get("model", ""))
        if not case_id or not model:
            continue
        if not case_groups.get(case_id) and isinstance(entry.get("auto_groups"), list):
            case_groups[case_id] = [str(item) for item in entry["auto_groups"]]
        for result_name, _mode in case_specs.get(case_id, []):
            value = _entry_value(entry, result_name)
            if value is None:
                continue
            values.setdefault(case_id, {}).setdefault(model, {}).setdefault(result_name, []).append(value)
    case_scores: Dict[str, Dict[str, float]] = {}
    for case_id, model_values in values.items():
        result_modes = dict(case_specs[case_id])
        per_result: Dict[str, Dict[str, float]] = {}
        for result_name, mode in result_modes.items():
            means = {
                model: statistics.mean(series)
                for model, result_values in model_values.items()
                if (series := result_values.get(result_name))
            }
            if not means:
                continue
            best = min(means.values()) if mode == "min" else max(means.values())
            worst = max(means.values()) if mode == "min" else min(means.values())
            for model, mean_value in means.items():
                if abs(best - worst) <= 1e-15:
                    score = 0.5
                elif mode == "min":
                    score = (worst - mean_value) / (worst - best)
                else:
                    score = (mean_value - worst) / (best - worst)
                per_result.setdefault(result_name, {})[model] = max(0.0, min(1.0, score))
        if per_result:
            all_models = sorted({model for scores in per_result.values() for model in scores})
            case_scores[case_id] = {
                model: statistics.mean(
                    scores[model] for scores in per_result.values() if model in scores
                )
                for model in all_models
            }
    grouped: Dict[str, Dict[str, List[float]]] = {}
    for case_id, model_scores in case_scores.items():
        for group in case_groups.get(case_id, []):
            for model, score in model_scores.items():
                grouped.setdefault(group, {}).setdefault(model, []).append(score)
    groups = {
        group: {
            model: round(statistics.mean(series), 4)
            for model, series in sorted(model_values.items())
        }
        for group, model_values in sorted(grouped.items())
    }
    best_by_group = {
        group: max(model_values.items(), key=lambda item: item[1])[0]
        for group, model_values in groups.items()
        if model_values
    }
    return {
        "version": META_VERSION,
        "kind": "omniopt_auto_optimizer_learning",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta_run_id": config.meta_run_id,
        "meta_run_name": config.meta_run_name,
        "seeds": list(config.seeds),
        "models": sorted(settings_models),
        "groups": groups,
        "best_model_by_group": best_by_group,
        "case_scores": case_scores,
        "provenance": {
            "output_dir": config.output_dir,
            "baseline_setting": config.baseline_setting,
            "cases": [
                {
                    "case_id": case.case_id,
                    "description": case.description,
                    "auto_groups": list(case.auto_groups),
                    "result_names": [f"{name}={mode}" for name, mode in case.result_specs],
                }
                for case in config.cases
            ],
        },
    }


def auto_meta_write_learning(
    learning: Dict[str, Any],
    output_dir: str,
    tools_dir: str,
) -> Tuple[str, str]:
    """Write the learned AUTO scores locally and into the shared .tools folder."""
    if not learning.get("groups"):
        return "", ""
    local_path = os.path.join(output_dir, META_LEARNING_FILENAME)
    global_path = os.path.join(tools_dir, META_LEARNING_FILENAME)
    auto_meta_write_json(local_path, learning)
    auto_meta_write_json(global_path, learning)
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
    total = len(config.cases) * len(config.settings) * len(config.seeds)
    index = 0
    for case in config.cases:
        for setting in config.settings:
            for seed in config.seeds:
                index += 1
                experiment_name = auto_meta_safe_name(
                    f"{config.meta_run_id}_{case.case_id}_{setting.setting_id}_s{seed}"
                )
                command = auto_meta_build_command(config, case, setting, seed, experiment_name)
                printer(
                    f"[auto-meta] {index}/{total} case={case.case_id} "
                    f"setting={setting.setting_id} seed={seed}"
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
                best_values = auto_meta_read_best_values(
                    os.path.join(run_folder, META_RESULTS_FILENAME),
                    case.result_specs,
                ) if run_folder else {}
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
                    "result_names": [name for name, _ in case.result_specs],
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
        "cases": [case.case_id for case in config.cases],
        "settings": [setting.setting_id for setting in config.settings],
        "dry_run": config.dry_run,
        "entries": entries,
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
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--debug", action="store_true", help="Show a traceback for unexpected errors.")
    return parser


def auto_meta_main(argv: Optional[Sequence[str]] = None, printer: PrintFunction = print) -> int:
    """CLI entry point used by the root ``omniopt_auto_meta`` script."""
    parser = auto_meta_build_parser()
    args = parser.parse_args(argv)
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
