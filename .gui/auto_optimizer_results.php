<?php
	require __DIR__ . "/auto_optimizer_security.php";

	header("Content-Type: application/json; charset=utf-8");
	header("Cache-Control: no-store");

	function ao_results_error(string $message, int $status = 400): void {
		http_response_code($status);
		$flags = JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE;
		if (defined("JSON_INVALID_UTF8_SUBSTITUTE")) {
			$flags |= constant("JSON_INVALID_UTF8_SUBSTITUTE");
		}
		echo json_encode(array("ok" => false, "error" => $message), $flags);
		exit;
	}

	function ao_results_result_specs(array $entry): array {
		$specs = array();
		$names = isset($entry["result_names"]) && is_array($entry["result_names"]) ? $entry["result_names"] : array();
		foreach ($names as $name) {
			$text = trim((string)$name);
			if ($text === "") {
				continue;
			}
			$parts = explode("=", $text, 2);
			$result_name = trim($parts[0]);
			$mode = isset($parts[1]) ? strtolower(trim($parts[1])) : "min";
			if ($result_name !== "" && !in_array($result_name, array_column($specs, "name"), true)) {
				$specs[] = array("name" => $result_name, "mode" => $mode === "max" ? "max" : "min");
			}
		}
		return $specs;
	}

	$requested = isset($_GET["run"]) && is_string($_GET["run"]) ? trim($_GET["run"]) : "";
	if ($requested === "" || strpos($requested, "\0") !== false) {
		ao_results_error("Missing or invalid run folder.");
	}

	$tools_dir = __DIR__ . "/../.tools";
	$allowed = array();

	$meta_file = ao_safe_tools_file("meta_runs.jsonl", $tools_dir, 8388608);
	if ($meta_file !== null) {
		$handle = fopen($meta_file, "r");
		if ($handle) {
			$line_count = 0;
			while (($line = fgets($handle, 16384)) !== false) {
				$line_count += 1;
				if ($line_count > 5000) {
					break;
				}
				$line = trim($line);
				if ($line === "") {
					continue;
				}
				$entry = json_decode($line, true);
				if (!is_array($entry)) {
					continue;
				}
				$folder = isset($entry["run_folder"]) && is_string($entry["run_folder"]) ? trim($entry["run_folder"]) : "";
				if ($folder !== "" && !isset($allowed[$folder])) {
					$allowed[$folder] = $entry;
				}
			}
			fclose($handle);
		}
	}

	$learning_file = ao_safe_tools_file("auto_optimizer_learning.json", $tools_dir, 67108864);
	$learning = ao_read_json_file($learning_file, 67108864);
	if (is_array($learning)) {
		$cases = isset($learning["provenance"]["cases"]) && is_array($learning["provenance"]["cases"]) ? $learning["provenance"]["cases"] : array();
		foreach ($cases as $case) {
			if (!is_array($case) || !isset($case["models"]) || !is_array($case["models"])) {
				continue;
			}
			foreach ($case["models"] as $model => $model_info) {
				if (!is_array($model_info) || !isset($model_info["runs"]) || !is_array($model_info["runs"])) {
					continue;
				}
				foreach ($model_info["runs"] as $run) {
					if (!is_array($run)) {
						continue;
					}
					$folder = isset($run["run_folder"]) && is_string($run["run_folder"]) ? trim($run["run_folder"]) : "";
					if ($folder !== "" && !isset($allowed[$folder])) {
						$allowed[$folder] = array(
							"run_folder" => $folder,
							"selected_model" => (string)$model,
							"case_id" => isset($case["case_id"]) ? (string)$case["case_id"] : "",
							"result_names" => array(),
						);
					}
				}
			}
		}
		$real_runs = isset($learning["real_runs"]) && is_array($learning["real_runs"]) ? $learning["real_runs"] : array();
		foreach ($real_runs as $run) {
			if (!is_array($run)) {
				continue;
			}
			$folder = isset($run["run_folder"]) && is_string($run["run_folder"]) ? trim($run["run_folder"]) : "";
			if ($folder !== "" && !isset($allowed[$folder])) {
				$allowed[$folder] = $run;
			}
		}
	}

	if (!isset($allowed[$requested])) {
		ao_results_error("This run is not in the AUTO experiment index.", 404);
	}
	$entry = $allowed[$requested];

	$folder_real = realpath($requested);
	if ($folder_real === false || !is_dir($folder_real)) {
		ao_results_error("The run folder is not available on this host.", 404);
	}

	$candidates = array(
		$folder_real . DIRECTORY_SEPARATOR . "results.csv",
		$folder_real . DIRECTORY_SEPARATOR . "0" . DIRECTORY_SEPARATOR . "results.csv",
	);
	$csv_path = null;
	$csv_root = null;
	foreach ($candidates as $candidate) {
		if (is_link($candidate) || !is_file($candidate)) {
			continue;
		}
		$real = realpath($candidate);
		$root = realpath(dirname($candidate));
		if ($real === false || $root === false) {
			continue;
		}
		$prefix = rtrim($root, DIRECTORY_SEPARATOR) . DIRECTORY_SEPARATOR;
		if (strpos($real, $prefix) !== 0) {
			continue;
		}
		$size = filesize($real);
		if ($size === false || $size > 32 * 1024 * 1024) {
			continue;
		}
		$csv_path = $real;
		$csv_root = $root;
		break;
	}
	if ($csv_path === null) {
		ao_results_error("results.csv is missing for this run on this host.", 404);
	}

	$handle = fopen($csv_path, "r");
	if (!$handle) {
		ao_results_error("results.csv could not be opened.", 500);
	}
	$header = fgetcsv($handle);
	if (!is_array($header) || !count($header)) {
		fclose($handle);
		ao_results_error("results.csv has no header.", 500);
	}
	$header = array_map(function ($value) {
		return trim((string)$value);
	}, $header);
	if (isset($header[0])) {
		$header[0] = preg_replace('/^\xEF\xBB\xBF/', '', $header[0]);
	}

	$meta_columns = array(
		"trial_index", "submit_time", "queue_time", "worker_generator_uuid",
		"start_time", "end_time", "run_time", "program_string", "exit_code",
		"signal", "hostname", "arm_name", "trial_status", "generation_node",
		"name", "job_id", "OO_Info_SLURM_JOB_ID",
	);
	$specs = ao_results_result_specs($entry);
	if (!count($specs)) {
		foreach ($header as $column) {
			if (strcasecmp($column, "RESULT") === 0) {
				$specs[] = array("name" => "RESULT", "mode" => "min");
			}
		}
	}
	$result_lookup = array();
	foreach ($specs as $spec) {
		$result_lookup[$spec["name"]] = $spec["mode"];
	}

	$parameter_columns = array();
	$info_columns = array();
	foreach ($header as $column) {
		if (strpos($column, "OO_Info_") === 0) {
			$label = substr($column, strlen("OO_Info_"));
			if ($label !== "" && !isset($result_lookup[$label])) {
				$info_columns[$column] = $label;
			}
		}
	}
	if (count($info_columns)) {
		foreach ($info_columns as $column => $label) {
			$parameter_columns[$column] = $label;
		}
	} else {
		$parameter_names = array();
		if (isset($entry["command"]) && is_string($entry["command"])) {
			if (preg_match_all('/--parameter\s+([A-Za-z_][A-Za-z0-9_]*)/', $entry["command"], $matches)) {
				foreach ($matches[1] as $name) {
					$parameter_names[$name] = true;
				}
			}
		}
		foreach ($header as $column) {
			if (isset($parameter_names[$column]) && !isset($result_lookup[$column])) {
				$parameter_columns[$column] = $column;
			}
		}
		if (!count($parameter_columns) && count($specs)) {
			foreach ($header as $column) {
				if (in_array($column, $meta_columns, true) || isset($result_lookup[$column]) || $column === "") {
					continue;
				}
				if (strpos($column, "OO_Info_") === 0) {
					continue;
				}
				$parameter_columns[$column] = $column;
			}
		}
	}

	if (!count($specs)) {
		$parameter_labels = array_values($parameter_columns);
		foreach ($header as $column) {
			if ($column === "" || in_array($column, $meta_columns, true)) {
				continue;
			}
			if (isset($parameter_columns[$column]) || in_array($column, $parameter_labels, true)) {
				continue;
			}
			if (strpos($column, "OO_Info_") === 0) {
				continue;
			}
			$specs[] = array("name" => $column, "mode" => "min");
		}
	}
	if (!count($specs)) {
		fclose($handle);
		ao_results_error("No result column is known for this run.", 422);
	}
	$result_lookup = array();
	foreach ($specs as $spec) {
		$result_lookup[$spec["name"]] = $spec["mode"];
	}
	if (!count($parameter_columns)) {
		foreach ($header as $column) {
			if ($column === "" || in_array($column, $meta_columns, true) || isset($result_lookup[$column])) {
				continue;
			}
			if (strpos($column, "OO_Info_") === 0) {
				continue;
			}
			$parameter_columns[$column] = $column;
		}
	}

	$columns = array();
	foreach ($parameter_columns as $column => $label) {
		$columns[] = array("key" => $column, "label" => $label, "kind" => "parameter", "mode" => "");
	}
	foreach ($specs as $spec) {
		$result_name = $spec["name"];
		if (!in_array($result_name, $header, true)) {
			continue;
		}
		$columns[] = array("key" => $result_name, "label" => $result_name, "kind" => "result", "mode" => $spec["mode"]);
	}
	foreach (array("trial_index", "run_time", "trial_status", "generation_node") as $meta_column) {
		if (in_array($meta_column, $header, true)) {
			$columns[] = array("key" => $meta_column, "label" => $meta_column, "kind" => "meta", "mode" => "");
		}
	}
	if (!count($columns)) {
		fclose($handle);
		ao_results_error("No usable columns were found in results.csv.", 422);
	}

	$max_rows = 1000;
	$rows = array();
	$truncated = false;
	while (($row = fgetcsv($handle)) !== false) {
		if (count($rows) >= $max_rows) {
			$truncated = true;
			break;
		}
		$record = array();
		foreach ($columns as $column) {
			$key = $column["key"];
			$index = array_search($key, $header, true);
			$record[$key] = $index === false ? "" : (isset($row[$index]) ? (string)$row[$index] : "");
		}
		$rows[] = $record;
	}
	fclose($handle);

	$best_index = null;
	$best_value = null;
	$first_result = null;
	foreach ($columns as $column) {
		if ($column["kind"] === "result") {
			$first_result = $column;
			break;
		}
	}
	if ($first_result !== null) {
		foreach ($rows as $index => $row) {
			$raw = isset($row[$first_result["key"]]) ? trim((string)$row[$first_result["key"]]) : "";
			if ($raw === "" || !is_numeric($raw)) {
				continue;
			}
			$value = (float)$raw;
			if ($best_value === null || ($first_result["mode"] === "max" ? $value > $best_value : $value < $best_value)) {
				$best_value = $value;
				$best_index = $index;
			}
		}
	}

	$explanation = "";
	if (isset($entry["explanation"])) {
		$explanation = is_array($entry["explanation"]) ? implode(" ", array_map("strval", $entry["explanation"])) : (string)$entry["explanation"];
	}

	$payload = array(
		"ok" => true,
		"run_folder" => $requested,
		"csv_path" => $csv_path,
		"csv_folder" => $csv_root,
		"case_id" => isset($entry["case_id"]) ? (string)$entry["case_id"] : "",
		"model" => isset($entry["selected_model"]) ? (string)$entry["selected_model"] : (isset($entry["model"]) ? (string)$entry["model"] : ""),
		"seed" => isset($entry["seed"]) ? $entry["seed"] : null,
		"result_specs" => $specs,
		"columns" => $columns,
		"rows" => $rows,
		"row_count" => count($rows),
		"truncated" => $truncated,
		"best_index" => $best_index,
		"best_value" => $best_value,
		"explanation" => $explanation,
	);
	$flags = JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE;
	if (defined("JSON_INVALID_UTF8_SUBSTITUTE")) {
		$flags |= constant("JSON_INVALID_UTF8_SUBSTITUTE");
	}
	echo json_encode($payload, $flags);
