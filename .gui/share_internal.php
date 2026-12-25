<?php
	header("Content-Type: text/plain; charset=utf-8");
	header("Cache-Control: no-store, max-age=0");

	include("globals.php");

	ini_set('memory_limit', '512M');

	include_once "_functions.php";
	include_once "share_functions.php";

	$port = $_SERVER["SERVER_PORT"] ?? 80;
	$port = is_scalar($port) ? (string)$port : "80";
	if (!preg_match('/^[0-9]{1,5}$/', $port)) {
		$port = "80";
	}
	$scheme = ($port === "443") ? "https" : "http";
	$host = $_SERVER["SERVER_NAME"] ?? "localhost";
	if (!is_string($host) || !preg_match('/^[A-Za-z0-9.-]+$/', $host)) {
		$host = "localhost";
	}
	$portPart = ($port !== "80" && $port !== "443") ? ":$port" : "";
	$script = $_SERVER["SCRIPT_NAME"] ?? "/share_internal.php";
	if (!is_string($script) || !preg_match('#^/[A-Za-z0-9_./-]*$#', $script)) {
		$script = "/share_internal.php";
	}

	$BASEURL = dirname("$scheme://$host$portPart$script");

	try {
		delete_old_shares();
	} catch (\Throwable $e) {
		fwrite(STDERR, strval($e));
	}

	$user_id = get_or_env("user_id");

	$experiment_name = get_or_env('experiment_name');

	$acceptable_file_names = [
		"best_result.txt",
		"job_infos.csv",
		"parameters.txt",
		"results.csv",
		"ui_url.txt",
		"Constraints.txt",
		"cpu_ram_usage.csv",
		"get_next_trials.csv",
		"global_vars.json",
		"run_uuid",
		"outfile.txt",
		"oo_errors.txt",
		"evaluation_errors.log",
		"continue_from_run_uuid",
		"pareto_idxs.json",
		"outfile",
		"log",
		"install_errors",
		"progressbar",
		"trial_index_to_params",
		"worker_usage.csv",
		"arm_evals_results.csv",
		"job_start_time.txt",
		"pareto_front_table.txt",
		"pareto_front_data.json",
		"everything_but_singleruns.zip",
		"everything_but_singleruns_zip",
		"everything.zip",
		"args_overview.txt",
		"experiment_overview.txt",
		"eval_nodes_cpu_ram_logs.txt",
		"verbose_log.txt",
		"result_names.txt",
		"result_min_max.txt",
		"result_min_max",
		"job_submit_durations.txt",
		"generation_times.txt",
		"git_version",
		"formula.txt",
		"formula_pretty.txt",
		"formula_underbraces.txt",
		"formula_params.json",
		"auto_optimizer_meta.json",
		"meta_optimizer_meta.json",
		"meta_job_summary.json",
		"meta_trials.csv"
	];

	$acceptable_files = array_map(function($file) {
		try {
			// 1. Use pathinfo - it's safer and avoids the JIT memory allocation issue
			$name = pathinfo($file, PATHINFO_FILENAME);

			if (empty($name) && !empty($file)) {
				// Fallback if pathinfo fails for strange filenames
				return explode('.', $file)[0];
			}

			return $name;
		} catch (Throwable $t) {
			// 2. Catch and explain the environmental failure
			echo "### Runtime Security Error\n";
			echo "Failed to process filename: " . htmlspecialchars($file) . "\n";
			echo "Reason: " . $t->getMessage() . "\n\n";

			echo "### Suggested Fixes:\n";
			echo "1. **Disable PCRE JIT:** Set `pcre.jit=0` in your php.ini.\n";
			echo "2. **Check Systemd:** Your service may have `MemoryDenyWriteExecute=yes`.\n";
			exit(1);
		}
	}, $acceptable_file_names);

	$update_uuid = get_get("update_uuid");
	$uuid_folder = null;

	$num_offered_files = 0;

	$offered_files_i = get_offered_files($acceptable_files, $acceptable_file_names, 0);

	$offered_files = $offered_files_i[0];
	$i = $offered_files_i[1];

	// ---------------------------------------------------------------------
	// New JSON-Manifest + ZIP protocol (omniopt_share >= 0.97)
	// ---------------------------------------------------------------------
	//
	// A client that uses the new protocol sends exactly two multipart
	// parts:
	//
	//   * ``manifest``  - application/json, the manifest produced by
	//                    ``omniopt_share.build_manifest``
	//   * ``bundle``    - application/zip, the ``bundle.zip`` containing
	//                    the actual file contents
	//
	// Every file is described in the manifest (path inside the zip, size,
	// sha256).  The PHP side verifies each entry against the zip and
	// rejects anything that doesn't match.  This lets the server evolve
	// independently of the client (adding new fields, new file types, ...)
	// without touching the transport.
	//
	// The legacy multipart-fields protocol below is kept for
	// backwards compatibility with old clients.
	// ---------------------------------------------------------------------
	$OO_MANIFEST_SCHEMA_VERSION = "1.0";
	$OO_MAX_FILE_SIZE = 1 << 30; // 1 GiB
	$OO_MAX_TOTAL_SIZE = 2 * (1 << 30); // 2 GiB per upload
	$OO_MAX_MANIFEST_BYTES = 16 * 1024 * 1024;

	$manifest = null;
	// is_uploaded_file() requires PHP CGI/FPM SAPI; PHP's built-in dev
	// server reports false even for legitimate uploads, so we fall back
	// to a plain file_exists() check that works under both.  Also accept
	// the manifest via $_POST (the test-only router puts parts without a
	// ``filename=`` field there; mod_php always uses $_FILES).
	$manifest_tmp = $_FILES["manifest"]["tmp_name"] ?? null;
	$manifest_post = $_POST["manifest"] ?? null;
	if ((is_string($manifest_tmp) && $manifest_tmp !== "" && file_exists($manifest_tmp)) || is_string($manifest_post)) {
		if (!class_exists("ZipArchive")) {
			print("Error: server is missing the PHP zip extension; manifest protocol unavailable.\n");
			exit(1);
		}
		if (is_string($manifest_tmp) && $manifest_tmp !== "" && file_exists($manifest_tmp)) {
			if (filesize($manifest_tmp) > $OO_MAX_MANIFEST_BYTES) {
				print("Error: manifest is too large.\n");
				exit(1);
			}
			$manifest_raw = file_get_contents($manifest_tmp);
		} else {
			$manifest_raw = $manifest_post;
			if (strlen($manifest_raw) > $OO_MAX_MANIFEST_BYTES) {
				print("Error: manifest is too large.\n");
				exit(1);
			}
		}
		$manifest = is_string($manifest_raw) ? json_decode($manifest_raw, true) : null;
		if (!is_array($manifest)) {
			print("Error: manifest is not valid JSON.\n");
			exit(1);
		}
		// Basic validation - mirrors omniopt_share.verify_manifest.
		$required = ["schema_version", "user_id", "experiment_name", "update", "update_uuid", "password", "files"];
		foreach ($required as $k) {
			if (!array_key_exists($k, $manifest)) {
				print("Error: manifest missing key $k\n");
				exit(1);
			}
		}
		if (!is_string($manifest["schema_version"]) || $manifest["schema_version"] !== $OO_MANIFEST_SCHEMA_VERSION) {
			print("Error: unsupported manifest schema_version\n");
			exit(1);
		}
		// The manifest may override user_id / experiment_name / update / password
		// sent via GET.  This makes the URL strictly informational.
		if (is_string($manifest["user_id"]) && $manifest["user_id"] !== "") {
			$user_id = $manifest["user_id"];
		}
		if (is_string($manifest["experiment_name"]) && $manifest["experiment_name"] !== "") {
			$experiment_name = $manifest["experiment_name"];
		}
		if (array_key_exists("update_uuid", $manifest)) {
			// The manifest is authoritative: a missing/null UUID means "no
			// UUID", even when a stale one was appended to the URL.  Only a
			// non-empty string identifies an existing job.
			$update_uuid = is_string($manifest["update_uuid"])
				? trim($manifest["update_uuid"])
				: "";
		}
		if (array_key_exists("update", $manifest)) {
			if (!empty($manifest["update"])) {
				$_GET["update"] = "1";
			} else {
				unset($_GET["update"]);
			}
		}
		// Never fall back to the latest existing run here.  A manifest
		// upload without a UUID (or with an unknown UUID) is a new job and
		// must get a new folder.  Otherwise a new local run could be mixed
		// into an unrelated old share.
		$_GET["password"] = is_string($manifest["password"] ?? null) ? $manifest["password"] : "";

		$bundle_tmp = $_FILES["bundle"]["tmp_name"] ?? null;
		if (!is_string($bundle_tmp) || $bundle_tmp === "" || !file_exists($bundle_tmp)) {
			print("Error: manifest present but bundle.zip missing\n");
			exit(1);
		}
		if (!is_array($manifest["files"]) || count($manifest["files"]) === 0) {
			print("Error: manifest has no files (nothing to share)\n");
			exit(1);
		}
		if (count($manifest["files"]) > 10000) {
			print("Error: manifest has too many files\n");
			exit(1);
		}
		$bundle_path = $bundle_tmp;
		$zip = new ZipArchive();
		if ($zip->open($bundle_path) !== true) {
			print("Error: bundle is not a valid zip file\n");
			exit(1);
		}
		if ($zip->numFiles > 20000) {
			$zip->close();
			print("Error: bundle has too many entries\n");
			exit(1);
		}

		$tmp_extract = sys_get_temp_dir() . "/oo_share_extract_" . bin2hex(random_bytes(8));
		if (!@mkdir($tmp_extract, 0700, true)) {
			$zip->close();
			print("Error: could not create extraction directory\n");
			exit(1);
		}
		$GLOBALS["oo_share_tmp_extract"] = $tmp_extract;
		register_shutdown_function(function () {
			$dir = isset($GLOBALS["oo_share_tmp_extract"]) ? $GLOBALS["oo_share_tmp_extract"] : null;
			if (!is_string($dir) || $dir === "" || !is_dir($dir)) {
				return;
			}
			try {
				$iterator = new RecursiveIteratorIterator(
					new RecursiveDirectoryIterator($dir, FilesystemIterator::SKIP_DOTS),
					RecursiveIteratorIterator::CHILD_FIRST
				);
				foreach ($iterator as $f) {
					$f->isDir() ? @rmdir($f->getRealPath()) : @unlink($f->getRealPath());
				}
				@rmdir($dir);
			} catch (Throwable $e) {
			}
		});

		$valid_names = [];
		$seen_names = [];
		$seen_archive_paths = [];
		$total_declared_size = 0;
		foreach ($manifest["files"] as $entry) {
			if (!is_array($entry)) {
				print("Error: invalid file entry\n");
				exit(1);
			}
			$archive_path = $entry["archive_path"] ?? "";
			$size = $entry["size"] ?? -1;
			$sha256 = $entry["sha256"] ?? "";
			$name = $entry["name"] ?? "";

			$safe_archive_path = share_validate_relative_path($archive_path);
			if ($safe_archive_path === null || $safe_archive_path !== $archive_path) {
				print("Error: unsafe archive_path\n");
				exit(1);
			}
			$safe_name = share_validate_relative_path($name);
			if ($safe_name === null || $safe_name !== $name) {
				print("Error: unsafe file name\n");
				exit(1);
			}
			if (share_is_blocked_upload_filename($safe_archive_path) || share_is_blocked_upload_filename($safe_name)) {
				print("Error: file type is not allowed\n");
				exit(1);
			}
			if (isset($seen_names[$safe_name]) || isset($seen_archive_paths[$safe_archive_path])) {
				print("Error: duplicate file entry\n");
				exit(1);
			}
			$seen_names[$safe_name] = true;
			$seen_archive_paths[$safe_archive_path] = true;
			if (!is_int($size) || $size < 0 || $size > $OO_MAX_FILE_SIZE || $total_declared_size + $size > $OO_MAX_TOTAL_SIZE) {
				print("Error: bad size for file entry\n");
				exit(1);
			}
			$total_declared_size += $size;
			if (!is_string($sha256) || !preg_match('/^[a-f0-9]{64}$/', $sha256)) {
				print("Error: bad sha256 for $archive_path\n");
				exit(1);
			}

			$stream = $zip->getStream($archive_path);
			if (!$stream) {
				print("Error: archive_path $archive_path not in bundle\n");
				exit(1);
			}
			$extracted = $tmp_extract . "/" . $safe_archive_path;
			$parent = dirname($extracted);
			if (!is_dir($parent) && !@mkdir($parent, 0700, true)) {
				fclose($stream);
				print("Error: could not create extraction subdirectory\n");
				exit(1);
			}
			$out = @fopen($extracted, "wb");
			if (!$out) {
				fclose($stream);
				print("Error: could not write extracted file\n");
				exit(1);
			}
			$hash = hash_init("sha256");
			$written = 0;
			while (!feof($stream)) {
				$chunk = fread($stream, 1 << 20);
				if ($chunk === false) {
					break;
				}
				$written += strlen($chunk);
				if ($written > $size || $written > $OO_MAX_FILE_SIZE) {
					fclose($out);
					fclose($stream);
					print("Error: size mismatch for $archive_path\n");
					exit(1);
				}
				hash_update($hash, $chunk);
				if (fwrite($out, $chunk) === false) {
					fclose($out);
					fclose($stream);
					print("Error: could not write extracted file\n");
					exit(1);
				}
			}
			fclose($out);
			fclose($stream);
			if ($written !== $size) {
				print("Error: size mismatch for $archive_path\n");
				exit(1);
			}
			if (!hash_equals($sha256, hash_final($hash))) {
				print("Error: sha256 mismatch for $archive_path\n");
				exit(1);
			}

			// Re-inject into the legacy $offered_files structure so the
			// rest of the pipeline doesn't need to know about manifests.
			$valid_names[$safe_name] = [
				"file" => $extracted,
				"filename" => $safe_archive_path,
				"file_size" => $size,
				"is_temp" => true,
			];
			$num_offered_files++;
		}
		$zip->close();
		$offered_files = $valid_names;
	}

	// Resolve the target folder only after the manifest had the chance to
	// override user_id / experiment_name / update_uuid.  An existing UUID
	// selects exactly one run folder; any other UUID (or no UUID) creates a
	// new folder.  This is the single source of truth for the
	// "new UUID => new job, old UUID => update same job" rule.
	if ($user_id !== null && $experiment_name !== null) {
		if (!is_string($user_id) || !is_string($experiment_name)
			|| !is_valid_user_or_experiment_name($user_id)
			|| !is_valid_user_or_experiment_name($experiment_name)) {
			print("Error: invalid user_id or experiment_name.\n");
			exit(1);
		}
	}
	$update_uuid = is_string($update_uuid) ? trim($update_uuid) : "";
	$uuid_folder = null;
	if ($user_id !== null && $experiment_name !== null) {
		$uuid_folder = resolve_share_target_folder(
			$update_uuid,
			$user_id,
			$experiment_name
		);
	}

	if ($uuid_folder && file_exists("$uuid_folder/password.sha256")) {
		$password_file = "$uuid_folder/password.sha256";
		$password_size = @filesize($password_file);
		$stored_hash = ($password_size !== false && $password_size <= 256) ? trim((string) file_get_contents($password_file)) : "";
		if ($stored_hash === "" || !share_password_hash_matches($stored_hash, (string) get_get("password"))) {
			print("Error: The password you provided does not match the password of this job. Even for updating job on live-share, the password is required.");
			exit(1);
		}
	}

	foreach ($_FILES as $_file) {
		if (!is_array($_file)) {
			continue;
		}
		$file_name = $_file["name"] ?? "";
		$file_error = $_file["error"] ?? null;
		$tmp_name = $_file["tmp_name"] ?? null;

		// Skip the parts we already processed in the manifest path above.
		if (is_string($file_name) && in_array($file_name, ["manifest", "bundle"], true)) {
			continue;
		}

		if (is_string($tmp_name) && $tmp_name !== "" && is_string($file_name) && file_exists($tmp_name)) {
			$safe_name = share_validate_relative_path($file_name);
			if ($safe_name === null) {
				print("Error: invalid file name\n");
				exit(1);
			}
			$contents = file_get_contents($tmp_name);

			if($contents) {
				$file_size = strlen($contents);
				$file_without_ending = pathinfo($safe_name, PATHINFO_FILENAME);

				if($file_size > 0) {
					$num_offered_files++;
					$offered_files[$file_without_ending] = array(
						"file" => $tmp_name,
						"filename" => $safe_name,
						"file_size" => $file_size
					);
				}
			}
		}
	}

	if ($user_id !== null && $experiment_name !== null && $num_offered_files > 0) {
		foreach ($offered_files as $offered_file) {
			if (!is_array($offered_file)) {
				continue;
			}
			$check_file = $offered_file["file"] ?? null;
			$check_name = $offered_file["filename"] ?? null;
			if (!is_string($check_file) || !$check_file || !file_exists($check_file) || !filesize($check_file)
				|| !is_string($check_name) || $check_name === "") {
				continue;
			}
			$safe_check_name = share_validate_relative_path($check_name);
			if ($safe_check_name === null) {
				print("Error sharing the job. Invalid file name.\n");
				exit(1);
			}
			if (preg_match("/\.svg$/i", $safe_check_name)) {
				$safe_check_name = "profile_svg";
			}
			if (share_is_blocked_upload_filename($safe_check_name)) {
				print("Error sharing the job. This file type is not allowed.\n");
				exit(1);
			}
		}
		$userFolder = get_user_folder($uuid_folder, $user_id, $experiment_name);
		if(!$userFolder) {
			die("Could not create user folder");
		}

		$run_nr = preg_replace("/.*\//", "", $userFolder);

		if($run_nr != "" && getenv("run_nr") && preg_match("/^\d+$/", getenv("run_dir"))) {
			$env_run_nr = get_or_env("run_nr");
			if (is_string($env_run_nr) && preg_match("/^\d+$/", $env_run_nr)) {
				$run_nr = $env_run_nr;
			}
		}

		// Hash incrementally: concatenating all uploaded contents into one
		// string blows the PHP memory limit for large shares (many single-run
		// logs or snapshots).
		$md5_ctx = hash_init("md5");

		foreach ($offered_files as $offered_file) {
			$filename = $offered_file["filename"];
			$file = $offered_file["file"];
			if ($file) {
				hash_update($md5_ctx, "$filename=");
				$fh = @fopen($file, "rb");
				if ($fh) {
					while (!feof($fh)) {
						$chunk = fread($fh, 1 << 20);
						if ($chunk === false) {
							break;
						}
						hash_update($md5_ctx, $chunk);
					}
					fclose($fh);
				}
				$num_offered_files++;
			}
		}
		$project_md5 = hash_final($md5_ctx);

		if ($num_offered_files == 0 && !isset($_GET["update"])) {
			print("Error sharing job. No offered files could be found.");
			exit(1);
		}

		if($num_offered_files) {
			if (warn_if_low_disk_space($userFolder)) {
				echo "Warning: The disk space is almost full. This may lead to error messages and you not being able to push jobs. If you want to see results anyway, check https://imageseg.scads.de/omniax/tutorials?tutorial=oo_share#run-locally-in-docker on how to install it locally (with docker). If you run on HPC, you may want to install this into a Research Cloud at the TU Dresden.\n";
			}

			move_files_if_not_already_there($project_md5, $update_uuid, $BASEURL, $user_id, $experiment_name, $run_nr, $offered_files, $userFolder, $uuid_folder);

			// Clean up extracted bundle directory if we used the new protocol.
			if (isset($tmp_extract) && is_dir($tmp_extract)) {
				$rii = new RecursiveIteratorIterator(
					new RecursiveDirectoryIterator($tmp_extract, FilesystemIterator::SKIP_DOTS),
					RecursiveIteratorIterator::CHILD_FIRST
				);
				foreach ($rii as $f) {
					$f->isDir() ? @rmdir($f->getRealPath()) : @unlink($f->getRealPath());
				}
				@rmdir($tmp_extract);
				unset($GLOBALS["oo_share_tmp_extract"]);
			}

			exit(0);
		}
	}
?>
