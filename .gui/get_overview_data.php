<?php
	header('Content-Type: application/json; charset=utf-8');
	header('X-Content-Type-Options: nosniff');
	header('Cache-Control: no-store, max-age=0');

	function get_csv_status_summary($filePath) {
		if (!file_exists($filePath) || !is_readable($filePath)) {
			return json_encode(["error" => "File not found or not readable"], JSON_PRETTY_PRINT);
		}

		$statuses = [
			"failed" => 0,
			"succeeded" => 0,
			"running" => 0,
			"total" => 0
		];

		$k = 0;
		$status_index = 2;

		if (($handle = fopen($filePath, "r")) !== false) {
			while (($data = fgetcsv($handle, 0, ",", "\"", "\\")) !== false) {
				if (!is_array($data) || count($data) < 1) continue;

				if ($k === 0) {
					$found = array_search("trial_status", $data, true);
					$status_index = $found === false ? 2 : $found;
					$k++;
					continue;
				}

				if (!isset($data[$status_index])) continue;
				$status = strtolower(trim((string)$data[$status_index]));
				$statuses["total"]++;

				if ($status === "completed") {
					$statuses["succeeded"]++;
				} elseif ($status === "failed") {
					$statuses["failed"]++;
				} elseif ($status === "running") {
					$statuses["running"]++;
				}
				$k++;
			}
			fclose($handle);
		}

		return json_encode($statuses, JSON_PRETTY_PRINT);
	}

	error_reporting(E_ALL);
	set_error_handler(
		function ($severity, $message, $file, $line) {
			throw new \ErrorException($message, $severity, $severity, $file, $line);
		}
	);

	ini_set('display_errors', 0);

	include_once "_functions.php";
	include_once "share_functions.php";

	$sharesPath = "./shares/";

	$run_nr = get_or_env("run_nr");
	$user_id = get_or_env("user_id");
	$experiment_name = get_or_env("experiment_name");
	$environment_share_path = getenv("share_path");

	if(is_string($environment_share_path) && $environment_share_path !== "" && is_dir($environment_share_path) && !preg_match("/\.\./", $environment_share_path)) {
		$sharesPath = rtrim($environment_share_path, "/") . "/";
	}

	if(!preg_match("/^\d+$/", $run_nr)) {
		print json_encode(array("error" => "Invalid run_nr"));
		exit(0);
	}

	if(!preg_match("/^[a-zA-Z0-9_-]+$/", $experiment_name)) {
		print json_encode(array("error" => "Invalid experiment_name"));
		exit(0);
	}

	if(!preg_match("/^[a-zA-Z0-9_]+$/", $user_id)) {
		print json_encode(array("error" => "Invalid user_id"));
		exit(0);
	}

	$run_folder_without_shares = "$user_id/$experiment_name/$run_nr/";

	$run_folder = "$sharesPath/$run_folder_without_shares";

	if(!is_dir($run_folder) || is_link(rtrim($run_folder, "/")) || !share_path_is_within($run_folder, $sharesPath)) {
		print json_encode(array("error" => "Run folder not found"));
		exit(1);
	}

	if (!share_authenticate_run($run_folder, get_get("password"))) {
		respond_with_password_required();
	}

	// Fallback: unpack a bundle.zip on disk if results.csv is missing
	// (server may have been missing the PHP zip extension at upload time).
	if (!file_exists("$run_folder/results.csv")) {
		ensure_share_bundle_extracted($run_folder);
	}

	if(file_exists("$run_folder/results.csv")) {
		if (is_link("$run_folder/results.csv") || !share_path_is_within("$run_folder/results.csv", $run_folder)) {
			print json_encode(array("error" => "Invalid results file"));
			exit(0);
		}
		print(get_csv_status_summary("$run_folder/results.csv"));
	} else {
		$statuses = [
			"failed" => 0,
			"succeeded" => 0,
			"running" => 0,
			"total" => 0
		];

		print(json_encode($statuses, JSON_PRETTY_PRINT));
	}
?>
