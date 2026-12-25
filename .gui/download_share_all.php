<?php
	header('Content-Type: text/plain; charset=utf-8');
	header('X-Content-Type-Options: nosniff');
	header('Cache-Control: no-store, max-age=0');

	include_once "_functions.php";
	include_once "share_functions.php";

	$sharesPath = './shares/';
	$env_share_path = getenv("share_path");
	$requested_share_path = get_get("share_path");

	if (is_string($env_share_path) && $env_share_path !== "") {
		$sharesPath = rtrim($env_share_path, "/") . "/";
	} elseif ($requested_share_path !== null && $requested_share_path !== "") {
		if (!is_string($requested_share_path)
			|| preg_match('#^[\\/]#', $requested_share_path)
			|| strpos($requested_share_path, "..") !== false
			|| !preg_match('#^[A-Za-z0-9._/-]+$#', $requested_share_path)) {
			print("Invalid share_path.\n");
			exit(4);
		}
		$sharesPath = "./" . trim($requested_share_path, "/") . "/";
	}

	if (!is_dir($sharesPath)) {
		print("Share dir could not be found!\n");
		exit(3);
	}

	if (getenv("share_path") || $requested_share_path) {
		print("Using sharesPath $sharesPath\n");
	}

	$user_id = get_or_env("user_id");

	$experiment_name = get_or_env('experiment_name');

	$run_nr = get_or_env("run_nr");

	$errors = 0;

	if ($user_id === null || $user_id == "" || !preg_match("/^[\w\d_]+$/", $user_id)) {
		echo "Error: user_id is null or empty or invalid\n";
		$errors++;
	}

	if ($experiment_name === null || $experiment_name == "" || !preg_match("/^[\w\d_]+$/", $experiment_name)) {
		echo "Error: experiment_name is null or empty or invalid\n";
		$errors++;
	}

	if ($run_nr === null || $run_nr == "" || !preg_match("/^\d++$/", $run_nr)) {
		echo "Error: run_nr is null or empty or invalid\n";
		$errors++;
	}

	$dir = "$sharesPath/$user_id/$experiment_name/$run_nr";

	$zip_file_path = "$dir/everything_but_singleruns_zip";

	$dir_real = null;

	if($errors == 0) {
		$shares_real = realpath($sharesPath);
		$dir_real = realpath($dir);
		if ($shares_real === false || $dir_real === false || is_link($dir) || !is_dir($dir_real) || !share_path_is_within($dir_real, $shares_real)) {
			echo "Run folder is not available.\n";
			$errors++;
		}
	}

	if($errors == 0) {
		if (!share_authenticate_run($dir_real, get_get("password"))) {
			http_response_code(403);
			header('Content-Type: text/plain; charset=utf-8');
			header('X-Content-Type-Options: nosniff');
			echo "Password required.\n";
			exit(1);
		}
		if (is_link($zip_file_path) || !is_file($zip_file_path)) {
			echo "Archive could not be found.\n";
			$errors++;
		}
	}

	if($errors == 0) {
		$zip_real = realpath($zip_file_path);
		if ($zip_real === false || !share_path_is_within($zip_real, $dir_real) || !is_valid_zip_file($zip_real)) {
			echo "Archive is not a valid zip file.\n";
			$errors++;
		} else {
			$zip_file_path = $zip_real;
		}
	}

	if($errors) {
		echo "download_share_all: $errors errors in total\n";
		exit(1);
	}

	header('Content-Type: application/zip');
	header('Content-Disposition: attachment; filename="' . basename($zip_file_path) . '"');
	header('Content-Length: ' . filesize($zip_file_path));

	readfile($zip_file_path);
	exit(0);
?>
