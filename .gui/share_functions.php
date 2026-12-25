<?php
	include("globals.php");

	require_once 'libs/AnsiConverter/Theme/Theme.php';
	require_once 'libs/AnsiConverter/AnsiToHtmlConverter.php';
	require_once '_functions.php';
	require_once 'results_analyzer.php';

	if(!function_exists("error_log_if_wanted")) {
		function error_log_if_wanted($str) {
			if(getenv("IS_RUNNING_UNIT_TESTS") != "1")  {
				error_log($str);
			}
		}
	}

	function respond_with_error($error_message) {
		header("HTTP/1.1 500 Internal Server Error");
		header('Content-Type: application/json');

		print json_encode(array("error" => $error_message));
		exit(1);
	}

	function share_value_to_string($value): string {
		if (is_string($value)) {
			return $value;
		}
		if (is_int($value) || is_float($value)) {
			return (string)$value;
		}
		if (is_bool($value)) {
			return $value ? "1" : "";
		}
		if ($value === null) {
			return "";
		}
		$encoded = json_encode($value, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
		return is_string($encoded) ? $encoded : "";
	}

	/*
	 * Persistent share cache.
	 *
	 * All entries are validated against the current file mtime/size (or a
	 * recursive run-directory fingerprint).  A changed file therefore always
	 * invalidates its cache entry, so the GUI stays up to date while avoiding
	 * repeated multi-second CSV/log parsing.
	 */
	function share_cache_base_dir() {
		static $dir = null;

		if ($dir !== null) {
			return $dir;
		}

		$candidates = [];
		$env_dir = getenv("share_cache_path");
		if (is_string($env_dir) && $env_dir !== "") {
			$candidates[] = rtrim($env_dir, "/");
		}

		$uid = function_exists("posix_geteuid") ? posix_geteuid() : "user";
		$candidates[] = rtrim(sys_get_temp_dir(), "/") . "/omniopt-share-cache-" . $uid;

		foreach ($candidates as $candidate) {
			try {
				if (!is_dir($candidate)) {
					@mkdir($candidate, 0700, true);
				}
				if (is_dir($candidate) && is_writable($candidate)) {
					$dir = $candidate;
					return $dir;
				}
			} catch (\Throwable $e) {
				// Try the next candidate.
			}
		}

		$dir = "";
		return $dir;
	}

	function share_cache_namespace_dir($namespace) {
		$base = share_cache_base_dir();
		if ($base === "" || !preg_match('/^[a-zA-Z0-9_-]+$/', $namespace)) {
			return null;
		}

		$dir = $base . "/" . $namespace;

		try {
			if (!is_dir($dir)) {
				@mkdir($dir, 0700, true);
			}
			if (is_dir($dir) && is_writable($dir)) {
				return $dir;
			}
		} catch (\Throwable $e) {
			// Fall through.
		}

		return null;
	}

	function share_cache_read_blob($namespace, $key, $extension = "cache") {
		if (!preg_match('/^[a-f0-9]+$/', $key)) {
			return null;
		}

		$dir = share_cache_namespace_dir($namespace);
		if ($dir === null) {
			return null;
		}

		$path = "$dir/$key.$extension";
		if (!is_file($path)) {
			return null;
		}

		try {
			$raw = @file_get_contents($path);
			if ($raw === false) {
				return null;
			}
			$decoded = @gzdecode($raw);
			return $decoded === false ? null : $decoded;
		} catch (\Throwable $e) {
			return null;
		}
	}

	function share_cache_write_blob($namespace, $key, $data, $extension = "cache") {
		if (!preg_match('/^[a-f0-9]+$/', $key) || !is_string($data)) {
			return false;
		}

		$dir = share_cache_namespace_dir($namespace);
		if ($dir === null) {
			return false;
		}

		$path = "$dir/$key.$extension";

		try {
			$tmp = @tempnam($dir, "tmp-");
			if ($tmp === false) {
				return false;
			}

			$encoded = @gzencode($data, 6);
			if ($encoded === false || @file_put_contents($tmp, $encoded, LOCK_EX) === false) {
				@unlink($tmp);
				return false;
			}

			@chmod($tmp, 0600);
			if (!@rename($tmp, $path)) {
				@unlink($tmp);
				return false;
			}
			return true;
		} catch (\Throwable $e) {
			return false;
		}
	}

	function share_cache_read_serialized($namespace, $key) {
		$blob = share_cache_read_blob($namespace, $key);
		if ($blob === null) {
			return null;
		}

		try {
			$value = @unserialize($blob, ["allowed_classes" => false]);
		} catch (\Throwable $e) {
			return null;
		}

		return $value === false && $blob !== serialize(false) ? null : $value;
	}

	function share_cache_write_serialized($namespace, $key, $value) {
		try {
			return share_cache_write_blob($namespace, $key, serialize($value));
		} catch (\Throwable $e) {
			return false;
		}
	}

	function share_cache_code_version() {
		static $version = null;

		if ($version !== null) {
			return $version;
		}

		$files = [
			"share.php",
			"share_functions.php",
			"_header_base.php",
			"_functions.php",
			"results_analyzer.php",
			"footer.php",
			"share.js",
			"js/share_functions.js",
		];

		$parts = ["share-cache-v1"];
		foreach ($files as $file) {
			$path = __DIR__ . "/" . $file;
			if (is_file($path)) {
				$parts[] = $file . ":" . (int)@filemtime($path) . ":" . (int)@filesize($path);
			}
		}

		return $version = sha1(implode("|", $parts));
	}

	function share_run_fingerprint($run_dir) {
		static $fingerprints = [];

		$key = realpath($run_dir) ?: $run_dir;
		if (array_key_exists($key, $fingerprints)) {
			return $fingerprints[$key];
		}

		$entries = [];

		try {
			$iterator = new RecursiveIteratorIterator(
				new RecursiveDirectoryIterator($run_dir, FilesystemIterator::SKIP_DOTS),
				RecursiveIteratorIterator::SELF_FIRST
			);

			foreach ($iterator as $fileInfo) {
				if (!$fileInfo->isFile()) {
					continue;
				}
				$relative = substr($fileInfo->getPathname(), strlen($run_dir) + 1);
				$entries[$relative] = $fileInfo->getMTime() . ":" . $fileInfo->getSize();
			}
		} catch (\Throwable $e) {
			return $fingerprints[$key] = null;
		}

		ksort($entries);

		$parts = [];
		foreach ($entries as $relative => $meta) {
			$parts[] = $relative . "=" . $meta;
		}

		return $fingerprints[$key] = sha1(implode("\n", $parts));
	}

	function share_run_page_cache_key($run_dir) {
		$request = $_SERVER["REQUEST_URI"] ?? "";
		$request .= "|" . ($_SERVER["HTTP_HOST"] ?? "");

		$query = $_GET;
		ksort($query);
		$request .= "|" . http_build_query($query);

		$path = realpath($run_dir) ?: $run_dir;
		return sha1($path . "|" . $request . "|" . share_cache_code_version());
	}

	function share_run_page_cache_read($run_dir, $key) {
		$entry = share_cache_read_serialized("runpage", $key);
		if (!is_array($entry) || !isset($entry["fingerprint"]) || !isset($entry["html"])) {
			return null;
		}

		$fingerprint = share_run_fingerprint($run_dir);
		if ($fingerprint === null || !hash_equals((string)$entry["fingerprint"], (string)$fingerprint)) {
			return null;
		}

		return is_string($entry["html"]) ? $entry["html"] : null;
	}

	function share_run_page_cache_write($run_dir, $key, $html) {
		if (!is_string($html)) {
			return false;
		}

		$fingerprint = share_run_fingerprint($run_dir);
		if ($fingerprint === null) {
			return false;
		}

		return share_cache_write_serialized("runpage", $key, [
			"fingerprint" => $fingerprint,
			"html" => $html,
		]);
	}

	function share_file_cache_key($prefix, $path, $extra = "") {
		$resolved = realpath($path) ?: $path;
		return sha1($prefix . "|" . $resolved . "|" . $extra . "|" . share_cache_code_version());
	}

	function validate_param($param_name, $pattern, $error_message) {
		$value = get_get($param_name);
		if (!is_string($value) || !preg_match($pattern, $value)) {
			throw new Exception($error_message);
		}
		return $value;
	}

	function validate_directory($dir_path) {
		if (!is_dir($dir_path)) {
			throw new Exception("$dir_path not found");
		}
	}

	function utf8ize($d) {
		if (is_array($d)) {
			foreach ($d as $k => $v) {
				$d[$k] = utf8ize($v);
			}
		} else if (is_string($d)) {
			return mb_convert_encoding($d, 'UTF-8', 'auto');
		}
		return $d;
	}

	function respond_with_json($data) {
		header('Content-Type: application/json');

		$hash = hash("md5", json_encode($data));

		$json_data = array(
			"data" => $data,
			"hash" => $hash
		);

		$json_encoded_data = json_encode(utf8ize($json_data));

		print $json_encoded_data;

		exit(0);
	}

	function build_run_folder_path($user_id, $experiment_name, $run_nr) {
		return "$user_id/$experiment_name/$run_nr/";
	}

	function get_get($name, $default = null) {
		if(isset($_GET[$name]) && is_scalar($_GET[$name])) {
			return (string)$_GET[$name];
		}

		return $default;
	}

	/**
	 * Validate a relative file path used inside a share run folder.
	 * Rejects traversal, absolute paths, NUL bytes and unexpected characters.
	 */
	function share_validate_relative_path($path) {
		if (!is_string($path) || $path === "" || strpos($path, "\0") !== false) {
			return null;
		}
		if (strpos($path, "\\") !== false || strpos($path, "/") === 0) {
			return null;
		}
		if (!preg_match('#^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*$#', $path)) {
			return null;
		}
		foreach (explode("/", $path) as $part) {
			if ($part === "" || $part[0] === ".") {
				return null;
			}
		}
		return $path;
	}

	function share_path_contains_symlink($path) {
		if (!is_string($path) || $path === "") {
			return false;
		}
		$current = strpos($path, "/") === 0 ? "/" : "";
		foreach (explode("/", $path) as $part) {
			if ($part === "" || $part === ".") {
				continue;
			}
			if ($current === "") {
				$current = $part;
			} elseif ($current === "/") {
				$current .= $part;
			} else {
				$current .= "/" . $part;
			}
			if (is_link($current)) {
				return true;
			}
		}
		return false;
	}

	function share_is_blocked_upload_filename($filename) {
		if (!is_string($filename) || $filename === "") {
			return true;
		}
		$base = strtolower(basename($filename));
		if ($base === "" || $base[0] === ".") {
			return true;
		}
		$ext = strtolower(pathinfo($base, PATHINFO_EXTENSION));
		$blocked_names = ["password.sha256", "hash.md5"];
		$blocked_extensions = ["php", "phtml", "phar", "php3", "php4", "php5", "php7", "php8", "pht", "phps", "inc", "cgi", "shtml", "ini", "htaccess", "sha256"];
		if (in_array($base, $blocked_names, true) || in_array($ext, $blocked_extensions, true)) {
			return true;
		}
		return (bool)preg_match('/\.(?:php\d*|phtml|phar|pht|phps|inc|cgi|shtml|ini|htaccess)(?:\.|$)/i', $base);
	}

	function share_password_hash_matches($stored_hash, $candidate) {
		if (!is_string($stored_hash) || $stored_hash === "" || !is_string($candidate)) {
			return false;
		}
		$candidate_hash = hash("sha256", $candidate);
		if (preg_match('/^\$(?:2[aby]|argon2)/', $stored_hash)) {
			return password_verify($candidate_hash, $stored_hash);
		}
		return hash_equals($stored_hash, $candidate_hash);
	}

	function share_run_password_file($run_dir) {
		if (!is_string($run_dir) || $run_dir === "") {
			return null;
		}
		return rtrim($run_dir, "/") . "/password.sha256";
	}

	function share_run_password_session_key($run_dir) {
		$real = realpath($run_dir);
		return "share_auth_" . sha1($real !== false ? $real : (string)$run_dir);
	}

	function share_session_start() {
		if (session_status() === PHP_SESSION_NONE) {
			try {
				if (!headers_sent()) {
					$secure = (!empty($_SERVER["HTTPS"]) && $_SERVER["HTTPS"] === "on");
					@session_set_cookie_params([
						"lifetime" => 0,
						"path" => "/",
						"httponly" => true,
						"samesite" => "Lax",
						"secure" => $secure,
					]);
				}
				@session_start();
			} catch (Throwable $e) {
				// Malformed session cookies must fail closed instead of causing a 500.
			}
		}
	}

	function share_authenticate_run($run_dir, $candidate = null) {
		$password_file = share_run_password_file($run_dir);
		if ($password_file === null || !is_file($password_file)) {
			return true;
		}
		$size = @filesize($password_file);
		if ($size === false || $size > 256) {
			return false;
		}
		$stored = @file_get_contents($password_file);
		if (!is_string($stored)) {
			return false;
		}
		$stored = trim($stored);
		if ($stored === "") {
			return false;
		}
		if (is_string($candidate) && $candidate !== "" && share_password_hash_matches($stored, $candidate)) {
			return true;
		}
		share_session_start();
		if (session_status() === PHP_SESSION_ACTIVE) {
			return !empty($_SESSION[share_run_password_session_key($run_dir)]);
		}
		return false;
	}

	function share_remember_run_auth($run_dir) {
		share_session_start();
		if (session_status() === PHP_SESSION_ACTIVE) {
			$_SESSION[share_run_password_session_key($run_dir)] = true;
			if (!headers_sent()) {
				@session_regenerate_id(true);
			}
		}
	}

	function respond_with_password_required() {
		http_response_code(403);
		header('Content-Type: application/json; charset=utf-8');
		echo json_encode(["error" => "Password required"]);
		exit(1);
	}

	function share_path_is_within($path, $directory) {
		$dir_real = realpath($directory);
		$path_real = realpath($path);
		if ($dir_real === false || $path_real === false) {
			return false;
		}
		if ($path_real === $dir_real) {
			return true;
		}
		$prefix = rtrim($dir_real, DIRECTORY_SEPARATOR) . DIRECTORY_SEPARATOR;
		return strpos($path_real, $prefix) === 0;
	}

	function ansi_to_html($string) {
		if(!isset($GLOBALS["ansi_to_html_converter"])) {
			$GLOBALS["ansi_to_html_converter"] = new \SensioLabs\AnsiConverter\AnsiToHtmlConverter;
		}

		$ret = $GLOBALS["ansi_to_html_converter"]->convert($string);

		return html_entity_decode($ret);
	}

	function convert_sixel($output) {
		$sixel2png_path = '/usr/bin/sixel2png';
		if (!file_exists($sixel2png_path) || !is_executable($sixel2png_path)) {
			return $output;
		}

		$ESC = "\x1b";
		$start_marker = $ESC . "P";
		$end_marker = $ESC . "\\";

		$length = strlen($output);
		$new_output = '';
		$pos = 0;
		$last_pos = 0;

		// Maximum SIXEL size to prevent DoS
		$max_sixel_size = 5 * 1024 * 1024; // 5MB

		while ($pos < $length) {
			$start_pos = strpos($output, $start_marker, $pos);
			if ($start_pos === false) {
				$new_output .= substr($output, $last_pos);
				break;
			}

			$end_pos = strpos($output, $end_marker, $start_pos + 2);
			if ($end_pos === false) {
				$new_output .= substr($output, $last_pos);
				break;
			}

			$end_pos_incl = $end_pos + 2;
			$new_output .= substr($output, $last_pos, $start_pos - $last_pos);

			$sixel_sequence = substr($output, $start_pos, $end_pos_incl - $start_pos);

			// Validate SIXEL size before processing
			if (strlen($sixel_sequence) > $max_sixel_size) {
				$new_output .= "<br>[SIXEL too large]";
				$pos = $end_pos_incl;
				$last_pos = $pos;
				continue;
			}

			$img_html = "<br>";

			if (strlen($sixel_sequence) > 0) {
				$sixel = html_entity_decode($sixel_sequence, ENT_QUOTES | ENT_HTML5, 'UTF-8');

				// Create secure temporary directory
				$tmp_dir = sys_get_temp_dir() . '/sixel_' . bin2hex(random_bytes(16));
				if (!mkdir($tmp_dir, 0700)) {
					$pos = $end_pos_incl;
					$last_pos = $pos;
					continue;
				}

				$tmp_sixel = $tmp_dir . '/input.sixel';
				$tmp_png = $tmp_dir . '/output.png';

				try {
					$bytes_written = file_put_contents($tmp_sixel, $sixel);
					if ($bytes_written !== false && $bytes_written > 0) {
						// Use absolute path and proper escaping
						$cmd = escapeshellcmd($sixel2png_path) .
							' -i ' . escapeshellarg($tmp_sixel) .
							' -o ' . escapeshellarg($tmp_png) .
							' 2>/dev/null'; // Suppress errors

						// Execute with timeout
						$descriptorspec = array();
						$process = proc_open($cmd, $descriptorspec, $pipes);

						if (is_resource($process)) {
							// Wait max 5 seconds
							$timeout = 5;
							$start_time = time();

							do {
								$status = proc_get_status($process);
								if (!$status['running']) break;
								usleep(100000); // 0.1s
							} while (time() - $start_time < $timeout);

							// Kill if still running
							if ($status['running']) {
								proc_terminate($process, 9);
							}
							proc_close($process);
						}

						// Verify output is actually a PNG
						if (file_exists($tmp_png) && filesize($tmp_png) > 0) {
							$finfo = finfo_open(FILEINFO_MIME_TYPE);
							$mime = finfo_file($finfo, $tmp_png);
							finfo_close($finfo);

							if ($mime === 'image/png' && filesize($tmp_png) <= 5 * 1024 * 1024) {
								clean_black_lines_inplace($tmp_png);
								$data = file_get_contents($tmp_png);
								if ($data !== false) {
									$base64 = base64_encode($data);
									// Sanitize base64 output
									$base64 = preg_replace('/[^A-Za-z0-9+\/=]/', '', $base64);
									$img_html = '<img src="data:image/png;base64,' .
										htmlspecialchars($base64, ENT_QUOTES, 'UTF-8') .
										'" alt="SIXEL Image"/>';
								}
							}
						}
					}
				} finally {
					// Secure cleanup
					if (file_exists($tmp_sixel)) {
						my_unlink($tmp_sixel);
					}
					if (file_exists($tmp_png)) {
						my_unlink($tmp_png);
					}
					if (is_dir($tmp_dir)) {
						rmdir($tmp_dir);
					}
				}
			}

			$new_output .= $img_html;
			$pos = $end_pos_incl;
			$last_pos = $pos;
		}

		return $new_output;
	}

	function clean_black_lines_inplace($filepath) {
		if (!file_exists($filepath)) {
			error_log("clean_black_lines_inplace: file not found: $filepath");
			return;
		}

		$img = @imagecreatefrompng($filepath);
		if (!$img) {
			error_log("clean_black_lines_inplace: could not load image: $filepath");
			return;
		}

		$width = imagesx($img);
		$height = imagesy($img);
		$new_y = 0;

		$buffer = imagecreatetruecolor($width, $height);
		if (!$buffer) {
			imagedestroy($img);
			error_log("clean_black_lines_inplace: failed to create working buffer");
			return;
		}

		for ($y = 0; $y < $height; $y++) {
			$is_black = true;

			for ($x = 0; $x < $width; $x++) {
				$rgb = imagecolorat($img, $x, $y);
				if (($rgb & 0xFFFFFF) !== 0) {
					$is_black = false;
					break;
				}
			}

			if ($is_black) {
				continue;
			}

			if (!imagecopy($buffer, $img, 0, $new_y, 0, $y, $width, 1)) {
				imagedestroy($img);
				imagedestroy($buffer);
				error_log("clean_black_lines_inplace: failed to copy line $y to buffer row $new_y");
				return;
			}

			$new_y++;
		}

		if ($new_y === 0) {
			imagedestroy($img);
			imagedestroy($buffer);
			error_log("clean_black_lines_inplace: image is fully black");
			return;
		}

		$trimmed = imagecreatetruecolor($width, $new_y);
		if (!$trimmed) {
			imagedestroy($img);
			imagedestroy($buffer);
			error_log("clean_black_lines_inplace: failed to create trimmed image");
			return;
		}

		if (!imagecopy($trimmed, $buffer, 0, 0, 0, 0, $width, $new_y)) {
			imagedestroy($img);
			imagedestroy($buffer);
			imagedestroy($trimmed);
			error_log("clean_black_lines_inplace: failed to copy from buffer to trimmed image");
			return;
		}

		if (!imagepng($trimmed, $filepath)) {
			error_log("clean_black_lines_inplace: failed to save image: $filepath");
		}

		imagedestroy($img);
		imagedestroy($buffer);
		imagedestroy($trimmed);
	}

	function my_unlink($path) {
		return unlink($path);
	}

	function read_file_as_array($filePath) {
		if (!is_readable($filePath)) {
			return [];
		}

		$contents = file_get_contents($filePath);

		if ($contents === false) {
			return [];
		}

		if (!mb_check_encoding($contents, 'UTF-8')) {
			return [];
		}

		$isAsciiOnly = preg_match('//u', $contents) && !preg_match('/[^\x00-\x7F]/', $contents);

		if (!$isAsciiOnly && !mb_detect_encoding($contents, ['UTF-8'], true)) {
			return [];
		}

		$lines = explode("\n", str_replace("\r", '', $contents));
		$lines = array_filter(array_map('trim', $lines), function ($line) {
			return $line !== '';
		});

		return array_values($lines);
	}

	function get_status_for_results_csv($csvFilePath) {
		if (!file_exists($csvFilePath) || !is_readable($csvFilePath)) {
			return json_encode(["error" => "File not found or not readable"], JSON_PRETTY_PRINT);
		}

		$mtime = @filemtime($csvFilePath);
		$size = @filesize($csvFilePath);
		$cache_key = null;

		if ($mtime !== false && $size !== false) {
			$cache_key = share_file_cache_key("status", $csvFilePath, (string)$mtime . "|" . (string)$size);
			$cached = share_cache_read_serialized("status", $cache_key);

			if (
				is_array($cached) &&
				($cached["mtime"] ?? null) === $mtime &&
				($cached["size"] ?? null) === $size &&
				isset($cached["status"]) &&
				is_array($cached["status"])
			) {
				return $cached["status"];
			}
		}

		$statuses = [
			"failed" => 0,
			"succeeded" => 0,
			"running" => 0,
			"total" => 0
		];

		$k = 0;

		$status_index = null;

		if (($handle = fopen($csvFilePath, "r")) !== false) {
			while (($data = fgetcsv($handle, 0, ",", "\"", "\\")) !== false) {
				if (!is_array($data) || count($data) === 0) continue;
				if (count($data) === 1 && trim((string)($data[0] ?? "")) === "") continue;

				if ($k == 0) {
					$status_index = array_search('trial_status', $data);
				}


				if ($k > 0) {
					$statuses["total"]++;

					$status = strtolower(trim($data[$status_index]));

					if ($status === "completed") {
						$statuses["succeeded"]++;
					} elseif ($status === "failed") {
						$statuses["failed"]++;
					} elseif ($status === "running") {
						$statuses["running"]++;
					}
				}

				$k++;
			}
			fclose($handle);
		}

		if ($cache_key !== null) {
			share_cache_write_serialized("status", $cache_key, [
				"mtime" => $mtime,
				"size" => $size,
				"status" => $statuses,
			]);
		}

		return $statuses;
	}

	function copy_id_to_clipboard_string($id, $filename) {
		$filename = basename($filename);
		$safe_id = my_htmlentities(addslashes((string)$id));
		$safe_filename = my_htmlentities(addslashes((string)$filename));

		$str = "<br><button class='copy_clipboard_button' onclick='copy_to_clipboard_from_id(\"".$safe_id."\")'><img src='i/clipboard.svg' style='height: 1em'> Copy raw data to clipboard</button>\n";
		$str .= "<button onclick='download_as_file(\"".$safe_id."\", \"".$safe_filename."\")'><img src='i/download.svg' style='height: 1em'> Download &raquo;".$safe_filename."&laquo; as file</button>\n";

		return $str;
	}

	function add_worker_cpu_ram_from_file($tabs, $warnings, $filename, $name, $id) {
		if(is_file($filename) && filesize($filename) && is_ascii_or_utf8($filename)) {
			$worker_info = file_get_contents($filename);
			$min_max_table = extract_min_max_ram_cpu_from_worker_info($worker_info);

			if($min_max_table) {
				$warnings[] = my_htmlentities($filename)." does not contain valid worker info";
				return [$tabs, $warnings];
			}

			$html = $min_max_table;
			$html .= "<button onclick='plot_worker_cpu_ram()' id='plot_worker_cpu_ram_button'>Plot this data (may be slow)</button>\n";
			$html .= '<div class="invert_in_dark_mode" id="cpuRamWorkerChartContainer"></div><br>';
			$html .= copy_id_to_clipboard_string("worker_cpu_ram_pre", $filename);
			$html .= '<pre id="worker_cpu_ram_pre">'.my_htmlentities($worker_info).'</pre>';
			$html .= copy_id_to_clipboard_string("worker_cpu_ram_pre", $filename);

			$svg_icon = get_icon_html("plot.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $html
			];
		} else {
			if(!is_file($filename)) {
				$warnings[] = "$filename does not exist";
			} else if(!filesize($filename)) {
				$warnings[] = "$filename is empty";
			} else if(!is_ascii_or_utf8($filename)) {
				$warnings[] = "$filename is not Ascii or UTF8";
			}
		}

		return [$tabs, $warnings];
	}

	function add_debug_log_from_file($tabs, $warnings, $filename, $name, $id) {
		if(is_file($filename) && filesize($filename)) {
			$output = "<div id='debug_log_spinner' class='spinner'></div>";
			$output .= "<div id='here_debuglogs_go'></div>";

			$svg_icon = get_icon_html("debug.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $output,
				'onclick' => "load_debug_log()"
			];
		} else {
			if(!is_file($filename)) {
				$warnings[] = "$filename does not exist";
			} else if(!filesize($filename)) {
				$warnings[] = "$filename is empty";
			}
		}

		return [$tabs, $warnings];
	}

	function keep_rows_every_n_seconds($csv, $seconds = 60) {
		if (count($csv) <= 1) return $csv;

		$result = [];
		$last_ts = null;

		foreach ($csv as $idx => $row) {
			if ($idx === 0) {
				$result[] = $row;
				continue;
			}

			$ts = intval($row[0]);

			if ($last_ts === null) {
				$result[] = $row;
				$last_ts = $ts;
				continue;
			}

			if ($ts - $last_ts >= $seconds) {
				$result[] = $row;
				$last_ts = $ts;
			}
		}

		return $result;
	}

	function csv_array_to_text($csv) {
		$lines = [];
		foreach ($csv as $row) {
			$lines[] = implode(',', $row);
		}
		return implode("\n", $lines);
	}

	function add_cpu_ram_usage_main_worker_from_file($tabs, $warnings, $filename, $name, $id) {
		if(is_file($filename) && filesize($filename) && is_ascii_or_utf8($filename)) {
			$csv_contents = get_csv_data_as_array($filename);
			$csv_contents = keep_rows_every_n_seconds($csv_contents);

			$csv_text = csv_array_to_text($csv_contents);

			$html = "This logs the CPU and RAM usage of the main worker process.<br>";
			$html .= "<div class='invert_in_dark_mode' id='mainWorkerCPURAM'></div>";
			$html .= copy_id_to_clipboard_string("pre_$id", $filename);
			$html .= '<pre id="pre_' . $id . '">' . my_htmlentities(remove_ansi_colors($csv_text)) . '</pre>';
			$html .= copy_id_to_clipboard_string("pre_$id", $filename);

			$headers = $csv_contents[0];
			$csv_contents_no_header = $csv_contents;
			array_shift($csv_contents_no_header);

			$csv_json = $csv_contents_no_header;
			$headers_json = $headers;

			$GLOBALS["json_data"]["{$id}_csv_json"] = $csv_json;
			$GLOBALS["json_data"]["{$id}_headers_json"] = $headers_json;

			$svg_icon = get_icon_html("cpu.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $html,
				"onclick" => "plotCPUAndRAMUsage();"
			];
		} else {
			if(!is_file($filename)) {
				$warnings[] = "$filename does not exist";
			} else if(!filesize($filename)) {
				$warnings[] = "$filename is empty";
			} else if(!is_ascii_or_utf8($filename)) {
				$warnings[] = "$filename is neither Ascii nor UTF8";
			}
		}

		return [$tabs, $warnings];
	}

	function add_landscape_tab($tabs, $warnings, $result_names) {
		if (!count($result_names)) {
			$warnings[] = "Cannot add result-landscape tab without result names.";
			return [$tabs, $warnings];
		}

		if (!isset($GLOBALS["json_data"]["tab_results_headers_json"]) || !isset($GLOBALS["json_data"]["tab_results_csv_json"])) {
			$warnings[] = "Cannot add result-landscape tab: result table data is missing.";
			return [$tabs, $warnings];
		}

		$html = "<div class='invert_in_dark_mode' id='plotLandscape'><div class='landscape-loading'><div class='landscape-loading-spinner'></div><div class='landscape-loading-text'>Loading result landscape…</div></div></div>";

		$svg_icon = get_icon_html("3d_scatter.svg");

		$tabs["{$svg_icon}Result-Landscape"] = [
			'id' => 'tab_landscape',
			'content' => $html,
			"onclick" => "plotLandscape();"
		];

		return [$tabs, $warnings];
	}

	function add_scatter_3d_plots($tabs, $filename, $name, $id) {
		if(is_file($filename)) {
			$html = "<div class='invert_in_dark_mode' id='plotScatter3d'></div>";

			$svg_icon = get_icon_html("3d_scatter.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $html,
				"onclick" => "plotScatter3d()"
			];
		}

		return $tabs;
	}

	function add_scatter_2d_plots($tabs, $filename, $name, $id) {
		if(is_file($filename)) {
			$html = "<div class='invert_in_dark_mode' id='plotScatter2d'></div>";

			$svg_icon = get_icon_html("scatter.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $html,
				"onclick" => "plotScatter2d();"
			];
		}

		return $tabs;
	}

	function add_parameter_distribution_by_type_plot($tabs, $warnings, $filename, $name, $id) {
		if(is_file($filename) && filesize($filename) && is_ascii_or_utf8($filename)) {
			$html = "<div class='invert_in_dark_mode' id='parameter_by_status_distribution'></div>";

			$svg_icon = get_icon_html("plot.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $html,
				"onclick" => "plotParameterDistributionsByStatus();"
			];
		} else {
			if(!is_file($filename)) {
				$warnings[] = "$filename does not exist";
			} else if(!filesize($filename)) {
				$warnings[] = "$filename is empty";
			} else if(!is_ascii_or_utf8($filename)) {
				$warnings[] = "$filename is not Ascii or UTF8";
			}
		}

		return [$tabs, $warnings];
	}

	function collapse_runs_keep_first_last(array $rows): array {
		$result = [];
		$count = count($rows);

		for ($i = 0; $i < $count; $i++) {
			$current_sig = json_encode(array_slice($rows[$i], 1));
			$prev_sig = $i > 0 ? json_encode(array_slice($rows[$i-1], 1)) : null;
			$next_sig = $i < $count-1 ? json_encode(array_slice($rows[$i+1], 1)) : null;

			$is_first_of_run = $current_sig !== $prev_sig;
			$is_last_of_run = $current_sig !== $next_sig;

			if ($is_first_of_run || $is_last_of_run) {
				$result[] = $rows[$i];
			}
		}

		return $result;
	}

	function add_worker_usage_plot_from_file($tabs, $warnings, $filename, $name, $id) {
		if(is_file($filename) && filesize($filename) && is_ascii_or_utf8($filename)) {
			$csv_contents = get_csv_data_as_array($filename);
			$csv_contents = collapse_runs_keep_first_last($csv_contents);
			$csv_text = csv_array_to_text($csv_contents);

			$html = "<div class='invert_in_dark_mode' id='workerUsagePlot'></div>";
			$html .= copy_id_to_clipboard_string("pre_$id", $filename);
			$html .= '<pre id="pre_'.$id.'">'.my_htmlentities(remove_ansi_colors($csv_text)).'</pre>';
			$html .= copy_id_to_clipboard_string("pre_$id", $filename);

			$GLOBALS["json_data"]["{$id}_csv_json"] = $csv_contents;

			$svg_icon = get_icon_html("plot.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $html,
				"onclick" => "plotWorkerUsage();"
			];
		} else {
			if(!is_file($filename)) {
				$warnings[] = "$filename does not exist";
			} else if(!filesize($filename)) {
				$warnings[] = "$filename is empty";
			} else if(!is_ascii_or_utf8($filename)) {
				$warnings[] = "$filename is not Ascii or UTF8";
			}
		}

		return [$tabs, $warnings];
	}

	function add_simple_table_from_ascii_table_file($tabs, $warnings, $filename, $name, $id, $remove_ansi_colors = false) {
		if(is_file($filename) && filesize($filename) > 0 && is_ascii_or_utf8($filename)) {
			$contents = file_get_contents($filename);
			if(!$remove_ansi_colors) {
				$contents = remove_ansi_colors($contents);
			} else {
				$contents = htmlspecialchars($contents);
				$ansi_to_htmled = ansi_to_html($contents);
				$contents = remove_ansi_escape_sequences($ansi_to_htmled);
			}

			if(!$remove_ansi_colors) {
				$contents = my_htmlentities($contents);
			} else {
				$contents = convert_sixel($contents);
			}

			$html_table = ascii_table_to_html($contents);
			$html = $html_table;

			$svg_icon = get_icon_html("table.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $html
			];
		} else {
			if(!is_file($filename)) {
				$warnings[] = "$filename does not exist";
			} else if(!filesize($filename)) {
				$warnings[] = "$filename is empty";
			} else if(!is_ascii_or_utf8($filename)) {
				$warnings[] = "$filename is not Ascii or UTF8";
			}
		}

		return [$tabs, $warnings];
	}

	function is_valid_svg_file(string $filepath): bool {
		if (!is_readable($filepath)) {
			return false;
		}

		$contents = file_get_contents($filepath, false, null, 0, 2 * 1024 * 1024);
		if ($contents === false) {
			return false;
		}

		$contents = preg_replace('/^\xEF\xBB\xBF/', '', $contents);

		if (stripos($contents, '<svg') === false) {
			return false;
		}

		$start = trim(substr($contents, 0, 4096));
		if (!preg_match('/<svg[^>]*xmlns\s*=\s*["\']http:\/\/www\.w3\.org\/2000\/svg["\']/', $start)) {
			return false;
		}

		return true;
	}


	function add_flame_svg_file ($tabs, $warnings, $filename, $name, $id, $remove_ansi_colors = false) {
		if(is_file($filename) && filesize($filename) > 0 && is_valid_svg_file($filename)) {
			$svg_icon = get_icon_html("flame.svg");

			$svg = file_get_contents($filename);
			$safe_svg_url = htmlspecialchars("get_svg?file=" . $filename, ENT_QUOTES, 'UTF-8');
			if (preg_match('/<svg[^>]*\bwidth="(\d+)"[^>]*\bheight="(\d+)"/', $svg, $matches)) {
				$width = intval($matches[1]) + 5;
				$height = intval($matches[2]) + 5;
				$html = "<iframe sandbox width='{$width}' height='{$height}' src='$safe_svg_url'>Your browser does not support iframes</iframe>";
			} else {
				$html = "<iframe sandbox width='100%' height='100%' src='$safe_svg_url'>Your browser does not support iframes</iframe>";
			}


			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $html
			];
		} else {
			if(!is_file($filename)) {
				$warnings[] = "$filename does not exist";
			} else if(!filesize($filename)) {
				$warnings[] = "$filename is empty";
			} else if (!is_valid_svg_file($filename)) {
				$warnings[] = "$filename is not a valid SVG file";
			}
		}

		return [$tabs, $warnings];
	}

	function sanitize_safe_html($html) {
		if (!is_string($html)) {
			return "";
		}

		$allowed_tags = ['img', 'span', 'b', 'i', 'u', 'pre', 'code', 'br'];
		$allowed_attrs = ['src', 'class', 'style'];

		$allowed_css_properties = [
			'color',
			'background-color',
			'font-weight',
			'font-style',
			'text-decoration',
			'font-size',
			'font-family',
			'margin',
			'margin-left',
			'margin-right',
			'padding',
			'padding-left',
			'padding-right',
			'text-align',
			'white-space',
			'display'
		];

		$html = preg_replace('/<!--.*?-->/s', '', $html);
		$placeholder_prefix = "\x1A" . bin2hex(random_bytes(8)) . "_";
		$tags = [];

		$sanitize_pass = function ($input) use (&$tags, $placeholder_prefix, $allowed_tags, $allowed_attrs, $allowed_css_properties) {
			return preg_replace_callback(
				'#<\s*(/?)\s*([a-z0-9]+)([^<>]*?)(/?)\s*>#i',
				function ($matches) use (&$tags, $placeholder_prefix, $allowed_tags, $allowed_attrs, $allowed_css_properties) {
					$closing_slash = $matches[1];
					$tag_name = strtolower($matches[2]);
					$attrs_string = $matches[3];
					$self_closing_slash = $matches[4];

					if (!in_array($tag_name, $allowed_tags, true)) {
						return '';
					}

					$tag = '';
					if ($closing_slash === '/') {
						$tag = '</' . $tag_name . '>';
					} else {
						$safe_attrs = '';
						preg_match_all('/([a-z0-9\-\:_]+)\s*=\s*(["\'])(.*?)\2/si', $attrs_string, $attr_matches, PREG_SET_ORDER);

						foreach ($attr_matches as $attr) {
							$attr_name = strtolower($attr[1]);
							$attr_value = $attr[3];

							if (!in_array($attr_name, $allowed_attrs, true)) {
								continue;
							}

							$decoded_value = html_entity_decode($attr_value, ENT_QUOTES | ENT_HTML5, 'UTF-8');

							if ($attr_name === 'src') {
								$trimmed_src = trim($decoded_value);
								if (!preg_match('#^(https?://|data:image/(?:png|jpeg|jpg|gif|webp);base64,)#i', $trimmed_src)) {
									continue;
								}
							}

							if ($attr_name === 'style') {
								$clean_styles = [];
								$style_parts = explode(';', $decoded_value);
								foreach ($style_parts as $style_part) {
									$style_part = trim($style_part);
									if ($style_part === '') {
										continue;
									}

									if (!preg_match('/^([a-z\-]+)\s*:\s*(.+)$/i', $style_part, $style_match)) {
										continue;
									}

									$css_prop = strtolower(trim($style_match[1]));
									$css_val = trim($style_match[2]);

									if (!in_array($css_prop, $allowed_css_properties, true)) {
										continue;
									}

									if (preg_match('#expression\s*\(|javascript:|vbscript:|url\s*\(|@import|behavior\s*:|binding\s*:#i', $css_val)) {
										continue;
									}

									$clean_styles[] = $css_prop . ': ' . htmlspecialchars($css_val, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8', false);
								}

								if (!empty($clean_styles)) {
									$safe_attrs .= ' style="' . implode('; ', $clean_styles) . ';"';
								}
								continue;
							}

							$safe_value = htmlspecialchars($attr_value, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8', false);
							$safe_attrs .= ' ' . $attr_name . '="' . $safe_value . '"';
						}

						if ($self_closing_slash === '/' || in_array($tag_name, ['br', 'img'], true)) {
							$tag = '<' . $tag_name . $safe_attrs . ' />';
						} else {
							$tag = '<' . $tag_name . $safe_attrs . '>';
						}
					}

					$key = $placeholder_prefix . count($tags) . "\x1A";
					$tags[$key] = $tag;
					return $key;
				},
				$input
			);
		};

		for ($pass = 0; $pass < 10; $pass++) {
			$previous = $html;
			$html = $sanitize_pass($html);
			if ($html === $previous) {
				break;
			}
		}

		$html = htmlspecialchars($html, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8', false);
		if (!empty($tags)) {
			$html = strtr($html, $tags);
		}

		return $html;
	}
	function remove_duplicate_log_lines($contents) {
		$lines = preg_split("/\r\n|\n|\r/", $contents);
		$result = [];
		$last_non_empty = null;
		$pending_blank = 0;

		foreach ($lines as $line) {
			$trimmed = trim($line);

			if ($trimmed === '') {
				if (count($result) > 0 && $pending_blank < 1) {
					$pending_blank++;
				}
				continue;
			}

			if ($last_non_empty !== null && $trimmed === $last_non_empty) {
				$pending_blank = 0;
				continue;
			}

			while ($pending_blank > 0) {
				$result[] = '';
				$pending_blank--;
			}

			$result[] = $line;
			$last_non_empty = $trimmed;
		}

		return implode("\n", $result);
	}

	function add_simple_pre_tab_from_file ($tabs, $warnings, $filename, $name, $id, $remove_ansi_colors = false, $deduplicate = false) {
		if(is_file($filename) && filesize($filename) > 0 && is_ascii_or_utf8($filename)) {
			// Huge text files are loaded by the browser on demand.  Running
			// the ANSI converter over them here can exhaust PHP's memory
			// limit before the page is even sent.
			$lazy_threshold = 1024 * 1024;
			if(!empty($GLOBALS["lazy_share_logs"]) && filesize($filename) > $lazy_threshold) {
				$relative = basename($filename);
				$html = copy_id_to_clipboard_string("simple_pre_tab_$id", $filename);
				$html .= "<div id='spinner_simple_pre_tab_$id' class='spinner'></div>";
				$html .= "<pre id='simple_pre_tab_$id' data-log-file='"
					. htmlspecialchars($relative, ENT_QUOTES)
					. "' data-ansi-mode='" . ($remove_ansi_colors ? "ansi" : "strip")
					. "' data-deduplicate='" . ($deduplicate ? "true" : "false")
					. "'></pre>";
				$html .= copy_id_to_clipboard_string("simple_pre_tab_$id", $filename);
				$svg_icon = get_icon_html("main_log.svg");
				$tabs["$svg_icon$name"] = [
					'id' => $id,
					'content' => $html
				];
				return [$tabs, $warnings];
			}

			$contents = file_get_contents($filename);

			if($deduplicate) {
				$contents = remove_duplicate_log_lines($contents);
			}

			if(!$remove_ansi_colors) {
				$contents = remove_ansi_colors($contents);
			} else {
				$contents = htmlspecialchars($contents, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');
				$ansi_to_htmled = ansi_to_html($contents);
				$contents = remove_ansi_escape_sequences($ansi_to_htmled);
			}

			$html = copy_id_to_clipboard_string("simple_pre_tab_$id", $filename);
			if(!$remove_ansi_colors) {
				$contents = my_htmlentities($contents);
			} else {
				$contents = convert_sixel($contents);
			}

			$contents = sanitize_safe_html($contents);

			$html .= "<pre id='simple_pre_tab_$id'>$contents</pre>";

			$html .= copy_id_to_clipboard_string("simple_pre_tab_$id", $filename);

			$svg_icon = get_icon_html("main_log.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $html
			];
		} else {
			if(!is_file($filename)) {
				$warnings[] = "$filename does not exist";
			} else if(!filesize($filename)) {
				$warnings[] = "$filename is empty";
			} else if(!is_ascii_or_utf8($filename)) {
				$warnings[] = "$filename is not Ascii or UTF8";
			}
		}

		return [$tabs, $warnings];
	}

	function add_exit_codes_pie_plot($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotExitCodesPieChart"></div>';

		$svg_icon = get_icon_html("piechart.svg");

		$tabs["{$svg_icon}Exit-Codes"] = [
			'id' => 'tab_exit_codes_plot',
			'content' => $html,
			"onclick" => "plotExitCodesPieChart();"
		];

		return $tabs;
	}

	function add_violin_plot ($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotViolin"></div>';

		$svg_icon = get_icon_html("violin.svg");

		$tabs["{$svg_icon}Violin"] = [
			'id' => 'tab_violin',
			'content' => $html,
			"onclick" => "plotViolin();"
		];

		return $tabs;
	}

	function add_result_evolution_tab ($tabs, $warnings, $result_names) {
		if(count($result_names)) {
			if (isset($GLOBALS["json_data"]["tab_results_headers_json"])) {
				$html = '<div class="invert_in_dark_mode" id="plotResultEvolution"></div>';

				$svg_icon = get_icon_html("evolution.svg");

				$tabs["{$svg_icon}Evolution"] = [
					'id' => 'tab_hyperparam_evolution',
					'content' => $html,
					"onclick" => "plotResultEvolution();"
				];
			} else {
				$warnings[] = "tab_results_headers_json not found in global json_data";
			}
		} else {
			$warnings[] = "Not adding evolution tab because no result names could be found";
		}

		return [$tabs, $warnings];
	}

	function add_plot_result_pairs ($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotResultPairs"></div>';

		$svg_icon = get_icon_html("scatter.svg");

		$tabs["{$svg_icon}Result-Pairs"] = [
			'id' => 'tab_result_pairs',
			'content' => $html,
			"onclick" => "plotResultPairs();"
		];

		return $tabs;
	}

	function add_pareto_cloud_tab ($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotParetoCloud"></div><div class="invert_in_dark_mode" id="paretoCloudTable"></div>';

		$svg_icon = get_icon_html("pareto.svg");

		$tabs["{$svg_icon}Pareto-Cloud"] = [
			'id' => 'tab_pareto_cloud',
			'content' => $html,
			"onclick" => "plotParetoCloud();"
		];

		return $tabs;
	}

	function add_histogram_plot ($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotHistogram"></div>';

		$svg_icon = get_icon_html("plot.svg");

		$tabs["{$svg_icon}Histogram"] = [
			'id' => 'tab_histogram',
			'content' => $html,
			"onclick" => "plotHistogram();"
		];

		return $tabs;
	}

	function add_heatmap_plot_tab ($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotHeatmap"></div><br>';

		$svg_icon = get_icon_html("plot.svg");

		$tabs["{$svg_icon}Heatmap"] = [
			'id' => 'tab_heatmap',
			'content' => $html,
			"onclick" => "plotHeatmap();"
		];

		return $tabs;
	}

	function add_job_status_distribution($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotJobStatusDistribution"></div>';

		$svg_icon = get_icon_html("plot.svg");

		$tabs["{$svg_icon}Status Distrib."] = [
			'id' => 'tab_plot_job_status_distribution',
			'content' => $html,
			"onclick" => "plotJobStatusDistribution();"
		];

		return $tabs;
	}

	function add_results_distribution_by_generation_method ($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotResultsDistributionByGenerationMethod"></div>';

		$svg_icon = get_icon_html("plot.svg");

		$tabs["{$svg_icon}Results/Gen. Method"] = [
			'id' => 'tab_plot_results_distribution_by_generation_method',
			'content' => $html,
			"onclick" => "plotResultsDistributionByGenerationMethod();"
		];

		return $tabs;
	}

	function add_box_plot_tab ($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotBoxplot"></div>';

		$svg_icon = get_icon_html("plot.svg");

		$tabs["{$svg_icon}Boxplots"] = [
			'id' => 'tab_boxplots',
			'content' => $html,
			"onclick" => "plotBoxplot();"
		];

		return $tabs;
	}

	function add_gpu_plots ($tabs) {
		$html = '<div class="invert_in_dark_mode" id="gpu-plot"></div>';

		$svg_icon = get_icon_html("gpu.svg");

		$tabs["{$svg_icon}GPU Usage"] = [
			'id' => 'tab_gpu_usage',
			'content' => $html,
			"onclick" => "plotGPUUsage();"
		];

		return $tabs;
	}

	function add_kde_histogram_tab($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotKdeHistogram"></div>';

		$svg_icon = get_icon_html("distribution.svg");

		$tabs["{$svg_icon}Result-Binned Hist."] = [
			'id' => 'tab_kde_histogram',
			'content' => $html,
			"onclick" => "plotKdeHistogram();"
		];

		return $tabs;
	}

	function add_stacked_histogram_tab($tabs) {
		$html = '<div class="invert_in_dark_mode" id="plotStackedHistogram"></div>';

		$svg_icon = get_icon_html("plot.svg");

		$tabs["{$svg_icon}Results/Method Stacked"] = [
			'id' => 'tab_stacked_histogram',
			'content' => $html,
			"onclick" => "plotStackedHistogram();"
		];

		return $tabs;
	}

	function build_nested_tabs_html($child_names, $tabs, $aria_label) {
		$html = '<section class="tabs" style="width: 100%">';
		$html .= '<menu role="tablist" aria-label="' . my_htmlentities($aria_label) . '">';

		$first = true;

		foreach ($child_names as $name) {
			$data = $tabs[$name];
			$onclick = isset($data["onclick"]) ? " onclick='" . $data["onclick"] . "'" : "";
			$selected = $first ? ' aria-selected="true"' : '';
			$tab_id = $data["id"];

			$html .= "<button class='share_nav_button' role='tab'$onclick aria-controls='$tab_id'$selected>$name</button>";

			$first = false;
		}

		$html .= '</menu>';

		foreach ($child_names as $name) {
			$data = $tabs[$name];
			$content = $data["content"] ?? "";

			$html .= '<article role="tabpanel" id="' . $data["id"] . '" data-share-content-hash="' . hash("sha256", $content) . '" hidden>' . $content . '</article>';
		}

		$html .= '</section>';

		return $html;
	}

	function group_share_tabs($tabs, $groups) {
		$name_by_id = [];

		foreach ($tabs as $name => $data) {
			if (isset($data["id"])) {
				$name_by_id[$data["id"]] = $name;
			}
		}

		$replacements = [];
		$consumed = [];

		foreach ($groups as $group) {
			if (!isset($group["id"], $group["label"], $group["ids"])) {
				continue;
			}

			$child_names = [];

			foreach ($group["ids"] as $child_id) {
				$child_name = $name_by_id[$child_id] ?? null;

				if ($child_name !== null && isset($tabs[$child_name])) {
					$child_names[] = $child_name;
				}
			}

			if (!count($child_names)) {
				continue;
			}

			$group_key = (isset($group["icon"]) ? get_icon_html($group["icon"]) : "") . $group["label"];

			$replacements[$child_names[0]] = [
				"key" => $group_key,
				"data" => [
					"id" => $group["id"],
					"content" => build_nested_tabs_html($child_names, $tabs, $group["label"])
				]
			];

			foreach ($child_names as $child_name) {
				$consumed[$child_name] = true;
			}
		}

		$grouped = [];

		foreach ($tabs as $name => $data) {
			if (isset($replacements[$name])) {
				$replacement = $replacements[$name];
				$grouped[$replacement["key"]] = $replacement["data"];
				continue;
			}

			if (isset($consumed[$name])) {
				continue;
			}

			$grouped[$name] = $data;
		}

		return $grouped;
	}

	function add_debug_exit_codes_tab($tabs) {
		if (!isset($GLOBALS["json_data"]["tab_results_headers_json"], $GLOBALS["json_data"]["tab_results_csv_json"])) {
			return $tabs;
		}

		$headers = $GLOBALS["json_data"]["tab_results_headers_json"];
		$exit_code_index = array_search("exit_code", $headers, true);

		if ($exit_code_index === false) {
			return $tabs;
		}

		$counts = [];

		foreach ($GLOBALS["json_data"]["tab_results_csv_json"] as $row) {
			$exit_code = trim((string)($row[$exit_code_index] ?? ""));

			if ($exit_code === "") {
				$exit_code = "None";
			}

			$counts[$exit_code] = ($counts[$exit_code] ?? 0) + 1;
		}

		if (!count($counts)) {
			return $tabs;
		}

		uksort($counts, function ($left, $right) {
			$left_num = is_numeric($left);
			$right_num = is_numeric($right);

			if ($left_num && $right_num) {
				return (float)$left <=> (float)$right;
			}

			return strcmp($left, $right);
		});

		$html = "<h2>Exit Codes</h2>";
		$html .= "<table><thead class='invert_in_dark_mode'><tr><th>Exit Code</th><th>Count</th></tr></thead><tbody>";

		foreach ($counts as $exit_code => $count) {
			$html .= "<tr><td>" . my_htmlentities((string)$exit_code) . "</td><td>" . $count . "</td></tr>";
		}

		$html .= "</tbody></table>";

		$svg_icon = get_icon_html("terminal.svg");

		$tabs["{$svg_icon}Exit-Codes"] = [
			'id' => 'tab_debug_exit_codes',
			'content' => $html
		];

		return $tabs;
	}

	function add_job_info_charts_tab($tabs, $warnings, $run_dir) {
		$job_infos_file = "$run_dir/job_infos.csv";

		if(!is_file($job_infos_file)) {
			$warnings[] = "job_infos.csv not found, cannot plot job info charts";
			return [$tabs, $warnings];
		}

		$handle = fopen($job_infos_file, 'r');
		if (!$handle) {
			$warnings[] = "Cannot open job_infos.csv";
			return [$tabs, $warnings];
		}

		$header = fgetcsv($handle, 0, ",", '"', "\\");
		fclose($handle);

		if (!$header || !in_array("run_time", $header)) {
			$warnings[] = "job_infos.csv has no run_time column";
			return [$tabs, $warnings];
		}

		if(is_file($job_infos_file) && filesize($job_infos_file) && has_real_char($job_infos_file) && is_ascii_or_utf8($job_infos_file)) {
			$csv_contents = get_csv_data_as_array($job_infos_file, ",");
			if(count($csv_contents) > 1) {
				$csv_headers = $csv_contents[0];
				$csv_rows = $csv_contents;
				array_shift($csv_rows);

				$GLOBALS["json_data"]["tab_job_infos_headers_json"] = $csv_headers;
				$GLOBALS["json_data"]["tab_job_infos_csv_json"] = $csv_rows;
			}
		}

		$html = '<div class="invert_in_dark_mode" id="plotJobInfoCharts"></div>';

		$svg_icon = get_icon_html("timeline.svg");

		$tabs["{$svg_icon}Job Timings"] = [
			'id' => 'tab_job_info_charts',
			'content' => $html,
			"onclick" => "plotJobInfoCharts();"
		];

		return [$tabs, $warnings];
	}

	function add_timeline ($tabs, $warnings, $csv_file, $name, $tab_name) {
		$html = '<div class="invert_in_dark_mode" id="plot_timeline"></div>';

		$svg_icon = get_icon_html("timeline.svg");

		$tabs["{$svg_icon}$name"] = [
			'id' => $tab_name,
			'content' => $html,
			"onclick" => "plotTimelineFromGlobals();"
		];

		return [$tabs, $warnings];
	}


	function add_parallel_plot_tab ($tabs) {
		$html = '<input type="checkbox" id="enable_slurm_id_if_exists" onchange="createParallelPlot(tab_results_csv_json, tab_results_headers_json, result_names, special_col_names, true)" /> Show SLURM-Job-ID (if it exists)<br><div class="invert_in_dark_mode" id="parallel-plot"></div>';

		$svg_icon = get_icon_html("parallel.svg");

		$tabs["{$svg_icon}Parallel Plot"] = [
			'id' => 'tab_parallel',
			'content' => $html,
			"onclick" => "createParallelPlot(tab_results_csv_json, tab_results_headers_json, result_names, special_col_names);"
		];

		return $tabs;
	}

	function has_real_char($filename) {
		return file_exists($filename) && preg_match('/\S/', file_get_contents($filename));
	}

	function normalize_csv_value($field) {
		if (trim($field) === '') {
			return '';
		}

		if (is_numeric($field)) {
			if (strpos($field, '.') !== false) {
				$number = floatval($field);

				if (fmod($number, 1.0) === 0.0) {
					return strval(intval($number));
				} else {
					$normalized = rtrim(rtrim(number_format($number, 30, '.', ''), '0'), '.');
					return $normalized;
				}
			} else {
				return strval(intval($field));
			}
		}

		return $field;
	}

	function normalize_csv_file_contents($contents) {
		$lines = explode("\n", $contents);
		$normalized_lines = [];

		foreach ($lines as $line) {
			// Skip completely empty lines
			if (trim($line) === '') {
				continue;
			}

			$fields = str_getcsv($line, ",", "\"", "\\");
			$normalized_fields = array_map('normalize_csv_value', $fields);
			$normalized_lines[] = implode(',', $normalized_fields);
		}

		return implode("\n", $normalized_lines);
	}

	function get_share_live_results_version(string $run_dir): string {
		$path = $run_dir . "/results.csv";

		if (!is_file($path)) {
			return "";
		}

		return (string)@filemtime($path) . ":" . (string)@filesize($path);
	}

	function get_share_live_version(string $run_dir): string {
		if (!is_dir($run_dir)) {
			return "";
		}

		$live_files = [
			"results.csv",
			"job_infos.csv",
			"worker_usage.csv",
			"cpu_ram_usage.csv",
			"eval_nodes_cpu_ram_logs.txt",
			"pareto_idxs.json",
			"pareto_front_data.json",
			"pareto_front_table.txt",
			"result_names.txt",
			"result_min_max",
			"result_min_max.txt",
			"best_result.txt",
			"get_next_trials.csv",
			"arm_evals_results.csv",
			"meta_optimizer_meta.json",
			"meta_job_summary.json",
			"meta_trials.csv"
		];

		$parts = [];

		foreach ($live_files as $file) {
			$path = $run_dir . "/" . $file;

			if (is_file($path)) {
				$parts[] = $file . ":" . @filemtime($path) . ":" . @filesize($path);
			}
		}

		$meta_trials_dir = $run_dir . "/meta_trials";
		if (is_dir($meta_trials_dir)) {
			$meta_trial_files = glob($meta_trials_dir . "/trial_*.json");
			$meta_trial_files = is_array($meta_trial_files) ? $meta_trial_files : [];
			$parts[] = "meta_trials:" . @filemtime($meta_trials_dir) . ":" . count($meta_trial_files);
		}

		$gpu_files = glob($run_dir . "/gpu_usage__*.csv");

		if (is_array($gpu_files)) {
			foreach ($gpu_files as $path) {
				$parts[] = basename($path) . ":" . @filemtime($path) . ":" . @filesize($path);
			}
		}

		sort($parts);

		return hash("sha256", implode("|", $parts));
	}

	function reorder_results_table_columns(array $headers, array $rows, array $result_names, array $special_col_names): array {
		$result_lookup = array_fill_keys($result_names, true);
		$special_lookup = array_fill_keys($special_col_names, true);

		$core = [];
		$results = [];
		$params = [];
		$exit_code = [];
		$rest = [];
		$oo_info = [];
		$oo_info_slurm_job_id = [];

		foreach ($headers as $index => $name) {
			if ($name === "exit_code") {
				$exit_code[] = $index;
			} else if ($name === "OO_Info_SLURM_JOB_ID") {
				$oo_info_slurm_job_id[] = $index;
			} else if (strpos($name, "OO_Info_") === 0) {
				$oo_info[] = $index;
			} else if ($name === "trial_index") {
				$core[$name] = $index;
			} else if (isset($result_lookup[$name])) {
				$results[] = $index;
			} else if (!isset($special_lookup[$name])) {
				$params[] = $index;
			} else {
				$rest[] = $index;
			}
		}

		$core_order = [];
		if (isset($core["trial_index"])) {
			$core_order[] = $core["trial_index"];
		}

		$order = array_merge($core_order, $results, $oo_info, $params, $exit_code, $rest, $oo_info_slurm_job_id);

		$reordered_headers = [];
		foreach ($order as $index) {
			$reordered_headers[] = $headers[$index];
		}

		$reordered_rows = [];
		foreach ($rows as $row) {
			$reordered_row = [];
			foreach ($order as $index) {
				$reordered_row[] = array_key_exists($index, $row) ? $row[$index] : null;
			}
			$reordered_rows[] = $reordered_row;
		}

		return [$reordered_headers, $reordered_rows];
	}

	function add_simple_csv_tab_from_file ($tabs, $warnings, $filename, $name, $id, $header_line = null) {
		if(is_file($filename) && filesize($filename) && has_real_char($filename) && is_ascii_or_utf8($filename)) {
			$csv_contents = get_csv_data_as_array($filename, ",", $header_line);
			$headers = $csv_contents[0];
			$csv_contents_no_header = $csv_contents;
			array_shift($csv_contents_no_header);

			$csv_json = $csv_contents_no_header;
			$headers_json = $headers;

			$GLOBALS["json_data"]["{$id}_headers_json"] = $headers_json;
			$GLOBALS["json_data"]["{$id}_csv_json"] = $csv_json;

			// The table is rendered lazily by results_table.js when the tab
			// is opened.  Do not embed the raw CSV a second time as a <pre>:
			// that doubled the page size and made parsing large shares slow.
			$results_html = "<div id='{$id}_csv_table' data-lazy-results-table-id='{$id}'></div>\n";

			$svg_icon = get_icon_html("csv.svg");

			$tabs["$svg_icon$name"] = [
				'id' => $id,
				'content' => $results_html
			];
		} else {
			if(!is_file($filename)) {
				$warnings[] = "$filename does not exist";
			} else if(!is_ascii_or_utf8($filename)) {
				$warnings[] = "$filename is not Ascii or UTF8";
			} else if(!is_readable($filename)) {
				$warnings[] = "$filename is not a real char";
			} else if(!filesize($filename)) {
				$warnings[] = "$filename is empty";
			}
		}

		return [$tabs, $warnings];
	}

	function get_log_files($run_dir) {
		$log_files = [];

		if (!is_dir($run_dir)) {
			error_log("Error: Directory does not exist - $run_dir");
			return $log_files;
		}

		$files = scandir($run_dir);
		if ($files === false) {
			error_log("Error: Could not read Directory- $run_dir");
			return $log_files;
		}

		foreach ($files as $file) {
			if (preg_match('/^(\d+)_0_log\.out$/', $file, $matches)) {
				$nr = $matches[1];
				if (!is_link("$run_dir/$file") && is_file("$run_dir/$file")) {
					$log_files[$nr] = $file;
				}
			}
		}

		// Bundle protocol keeps single-run logs under single_runs/<jobid>/;
		// surface them as relative paths so downstream code can still open
		// them via $run_dir . '/' . $file.
		$single_runs_dir = $run_dir . '/single_runs';
		if (is_dir($single_runs_dir)) {
			foreach (scandir($single_runs_dir) ?: [] as $job_dir) {
				if ($job_dir === '.' || $job_dir === '..' || !preg_match('/^[A-Za-z0-9_.-]+$/', $job_dir)) continue;
				$path = $single_runs_dir . '/' . $job_dir;
				if (is_link($path) || !is_dir($path)) continue;
				foreach (scandir($path) ?: [] as $file) {
					if (preg_match('/^(\d+)_0_log\.out$/', $file, $matches)) {
						$nr = $matches[1];
						if (!isset($log_files[$nr]) && !is_link("$path/$file") && is_file("$path/$file")) {
							$log_files[$nr] = 'single_runs/' . $job_dir . '/' . $file;
						}
					}
				}
			}
		}

		return $log_files;
	}

	function get_csv_data_as_array($filePath, $delimiter = ",", $header_line = null) {
		if (!file_exists($filePath) || !is_readable($filePath)) {
			error_log("CSV file not found or not readable: " . $filePath);
			return [];
		}

		$data = [];

		if($header_line != null) {
			$data[] = $header_line;
		}

		$enclosure = "\"";
		$escape = "\\";

		if (($handle = fopen($filePath, "r")) !== false) {
			while (($row = fgetcsv($handle, 0, $delimiter, $enclosure, $escape)) !== false) {
				foreach ($row as &$value) {
					if (is_numeric($value)) {
						if (strpos($value, '.') !== false || stripos($value, 'e') !== false) {
							$value = (float)$value;
						} else {
							$value = (int)$value;
						}
					}
				}
				unset($value);
				$data[] = $row;
			}
			fclose($handle);
		} else {
			error_log("Failed to open CSV file: " . $filePath);
		}

		return $data;
	}

	function remove_ansi_colors($contents) {
		$contents = preg_replace('#\\x1b[[][^A-Za-z]*[A-Za-z]#', '', $contents);
		$contents = preg_replace('#\[(?:0|91)m#', '', $contents);
		return $contents;
	}

	function analyze_results_csv($res_csv) {
		if (!file_exists($res_csv)) {
			return "";
		}

		$statuses = get_status_for_results_csv($res_csv);
		if (!is_array($statuses) || !isset($statuses["total"])) {
			return "";
		}

		$parts = [];
		if (($statuses["succeeded"] ?? 0) > 0) {
			$parts[] = "Completed: " . $statuses["succeeded"];
		}
		if (($statuses["failed"] ?? 0) > 0) {
			$parts[] = "Failed: " . $statuses["failed"];
		}
		if (($statuses["running"] ?? 0) > 0) {
			$parts[] = "Running: " . $statuses["running"];
		}

		return implode(", ", $parts);
	}

	function count_subfolders_or_files(string $path): int {
		$count = 0;

		if (!is_dir($path)) {
			return 0;
		}

		foreach (scandir($path) as $item) {
			if ($item === '.' || $item === '..') continue;
			if (is_dir($path . DIRECTORY_SEPARATOR . $item) || is_file($path . DIRECTORY_SEPARATOR . $item)) {
				$count++;
			}
		}

		return $count;
	}

	function get_latest_modification_time($folderPath) {
		if (isset($GLOBALS["modificationCache"][$folderPath])) {
			return $GLOBALS["modificationCache"][$folderPath];
		}

		$latestTime = 0;

		try {
			$iterator = new RecursiveIteratorIterator(
				new RecursiveDirectoryIterator($folderPath, FilesystemIterator::SKIP_DOTS),
				RecursiveIteratorIterator::SELF_FIRST
			);

			foreach ($iterator as $fileInfo) {
				if ($fileInfo->isFile()) {
					$mtime = $fileInfo->getMTime();
					if ($mtime > $latestTime) {
						$latestTime = $mtime;
					}
				}
			}
		} catch (Exception $e) {
			error_log("Error at reading '$folderPath': " . $e->getMessage());
		}

		$GLOBALS["modificationCache"][$folderPath] = $latestTime;
		return $latestTime;
	}

	function get_folder_summary($folderPath) {
		if (isset($GLOBALS["folderSummaryCache"][$folderPath])) {
			return $GLOBALS["folderSummaryCache"][$folderPath];
		}

		$summary = [
			"mtime" => 0,
			"non_empty" => false,
		];

		try {
			$iterator = new RecursiveIteratorIterator(
				new RecursiveDirectoryIterator($folderPath, FilesystemIterator::SKIP_DOTS),
				RecursiveIteratorIterator::SELF_FIRST
			);

			foreach ($iterator as $fileInfo) {
				if (!$fileInfo->isFile()) {
					continue;
				}

				$summary["non_empty"] = true;
				$mtime = $fileInfo->getMTime();
				if ($mtime > $summary["mtime"]) {
					$summary["mtime"] = $mtime;
				}
			}
		} catch (\Throwable $e) {
			// Keep the defaults; the folder is unreadable or vanished.
		}

		if ($summary["mtime"] === 0 && is_dir($folderPath)) {
			$summary["mtime"] = (int)@filemtime($folderPath);
		}

		$GLOBALS["folderSummaryCache"][$folderPath] = $summary;
		return $summary;
	}

	function generate_folder_buttons($folderPath, $new_param_name) {
		if (!isset($_SERVER["REQUEST_URI"])) {
			return;
		}

		$allowed_sorts = ["time_asc", "time_desc", "nr_asc", "nr_desc"];
		$sort = isset($_GET['sort']) && is_string($_GET['sort']) && in_array($_GET['sort'], $allowed_sorts, true) ? $_GET['sort'] : 'time_desc';

		echo get_sort_options();

		if (is_dir($folderPath)) {
			$dir = opendir($folderPath);
			$currentUrl = $_SERVER['REQUEST_URI'];
			$folders = [];

			while (($folder = readdir($dir)) !== false) {
				if ($folder != "." && $folder != ".." && !is_link($folderPath . '/' . $folder) && is_dir($folderPath . '/' . $folder) && preg_match("/^[a-zA-Z0-9-_]+$/", $folder)) {
					$folders[] = $folder;
				}
			}
			closedir($dir);

			$summaries = [];
			foreach ($folders as $folder) {
				$summaries[$folder] = get_folder_summary($folderPath . '/' . $folder);
			}

			switch ($sort) {
				case 'time_asc':
					usort($folders, function($a, $b) use ($summaries) {
						return $summaries[$a]["mtime"] - $summaries[$b]["mtime"];
					});
					break;
				case 'time_desc':
					usort($folders, function($a, $b) use ($summaries) {
						return $summaries[$b]["mtime"] - $summaries[$a]["mtime"];
					});
					break;
				case 'nr_asc':
					sort($folders);
					break;
				case 'nr_desc':
					rsort($folders);
					break;
			}

			$shown_folders = 0;

			if (count($folders)) {
				foreach ($folders as $folder) {
					$raw_folder = $folder;
					$folderPathWithFile = $folderPath . '/' . $folder;
					$summary = $summaries[$folder] ?? get_folder_summary($folderPathWithFile);
					$url = $currentUrl . (strpos($currentUrl, '?') === false ? '?' : '&') . $new_param_name . '=' . urlencode($folder);
					if ($sort != 'nr_asc') {
						$url .= '&sort=' . urlencode($sort);
					}

					$timestamp = $summary["mtime"];
					$lastModified = date("F d Y H:i:s", $timestamp);
					$timeSince = time_since($timestamp);

					$key_string = "";

					if($new_param_name == "run_nr") {
						$pw_file = "$folderPathWithFile/password.sha256";
						if(file_exists($pw_file)) {
							$key_string = "&nbsp;<span><img style='height: 1em' src='emojis/lock.svg' /></span>";
						}
					}

					if($summary["non_empty"]) {
						$folder = htmlspecialchars($folder);
						$url = htmlspecialchars($url);

						$bracket_string = "$lastModified | $timeSince";

						$res_csv = "$folderPath/$raw_folder/results.csv";

						$show = 1;

						if(file_exists($res_csv)) {
							$analyzed = analyze_results_csv($res_csv);
							if($analyzed) {
								$bracket_string .= " | ".$analyzed;
							}
						} else {
							$counted_subfolders = count_subfolders_or_files($folderPathWithFile);

							if($counted_subfolders != 0) {
								if($new_param_name != "run_nr") {
									if($counted_subfolders == 1) {
										$bracket_string .= " | ".$counted_subfolders. " subfolder";
									} else {
										$bracket_string .= " | ".$counted_subfolders. " subfolders";
									}
								}
							} else {
								$show = 0;
							}
						}

						if($show) {
							echo "<a class='share_folder_buttons' href='$url'>";
							echo "<button type='button'>$folder ($bracket_string)$key_string</button>";
							echo '</a><br>';
						}
						$shown_folders++;
					}
				}
			}
			
			if($shown_folders == 0) {
				print "<h2>Sorry, no jobs have been uploaded yet.</h2>";
			}
		} else {
			echo "The specified folder does not exist.";
		}
	}

	function time_since($timestamp) {
		$diff = time() - $timestamp;

		$units = [
			31536000 => 'year',
			2592000  => 'month',
			86400    => 'day',
			3600     => 'hour',
			60       => 'minute',
			1        => 'second'
		];

		foreach ($units as $unitSeconds => $unitName) {
			if ($diff >= $unitSeconds) {
				$count = floor($diff / $unitSeconds);
				return "$count $unitName" . ($count > 1 ? 's' : '') . " ago";
			}
		}

		return "just now";
	}

	function get_sort_options() {
		$allowed_sorts = ["time_asc", "time_desc", "nr_asc", "nr_desc"];
		$sort = isset($_GET['sort']) && is_string($_GET['sort']) && in_array($_GET['sort'], $allowed_sorts, true) ? $_GET['sort'] : 'time_desc';

		$currentUrl = isset($_SERVER['REQUEST_URI']) && is_string($_SERVER['REQUEST_URI']) ? $_SERVER['REQUEST_URI'] : '';
		$urlParts = parse_url($currentUrl);
		parse_str($urlParts['query'] ?? '', $queryParams);
		unset($queryParams['sort']);

		return '
			<form id="sortForm" method="get">
				<select name="sort" onchange="update_url()">
					<option value="time_asc"' . ($sort == 'time_asc' ? ' selected' : '') . '>Time (ascending)</option>
					<option value="time_desc"' . ($sort == 'time_desc' ? ' selected' : '') . '>Time (descending)</option>
					<option value="nr_asc"' . ($sort == 'nr_asc' ? ' selected' : '') . '>Name (ascending)</option>
					<option value="nr_desc"' . ($sort == 'nr_desc' ? ' selected' : '') . '>Name (descending)</option>
				</select>
			</form>
			<script>
				function update_url() {
					const currentUrl = window.location.href;
					const url = new URL(currentUrl);

					const sortValue = document.querySelector("select[name=\'sort\']").value;

					url.searchParams.set("sort", sortValue);

					window.location.href = url.toString();
				}
			</script>
		';
	}

	function is_valid_user_or_experiment_name ($name) {
		if(preg_match("/^[a-zA-Z0-9_-]+$/", $name)) {
			return true;
		}

		return false;
	}

	function string_is_numeric ($name) {
		if(preg_match("/^\d+$/", $name)) {
			return true;
		}

		return false;
	}

	$tabs = [];

	function file_string_contains_results($file_as_string, $names) {
		if (!is_string($file_as_string) || strlen($file_as_string) === 0) {
			return false;
		}

		$names = array_map('strtolower', $names);
		$remaining = array_flip($names);

		$length = strlen($file_as_string);
		$pos = $length - 1;
		$buffer = '';

		while ($pos >= 0 && count($remaining) > 0) {
			$char = $file_as_string[$pos];
			$buffer = $char . $buffer;
			$pos--;

			if ($char === "\n" || ($length - $pos >= 8192) || $pos < 0) {
				$lines = explode("\n", $buffer);
				foreach ($lines as $line) {
					$line_lc = strtolower($line);
					foreach ($remaining as $name => $_) {
						if (strpos($line_lc, $name . ':') !== false) {
							if (preg_match('/\b' . preg_quote($name, '/') . '\s*:\s*[-+]?\d+(?:\.\d+)?/i', $line)) {
								unset($remaining[$name]);
								if (count($remaining) === 0) {
									return true;
								}
							}
						}
					}
				}
				$buffer = '';
			}
		}

		return count($remaining) === 0;
	}

	function ends_with_submitit_info($string) {
		$ret = preg_match('/submitit INFO \(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}\) - Exiting after successful completion$/', $string) === 1;

		return $ret;
	}

	function contains_slurm_time_limit_error($input) {
		if (!is_string($input)) {
			return false;
		}

		$pattern = '/slurmstepd:\s+error:\s+\*\*\*\s+JOB\s+\d+\s+ON\s+\S+\s+CANCELLED\s+AT\s+\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\s+DUE\s+TO\s+TIME\s+LIMIT\s+\*\*\*/';

		$match_found = preg_match($pattern, $input, $matches);

		if ($match_found === false) {
			error_log("Regex evaluation failed.");
			return false;
		}

		return $match_found === 1;
	}

	function extract_results_dict(string $file_as_string): array {
		$matches = [];
		preg_match_all('/^(\w+)\s*:\s*([+-]?\d+(?:\.\d+)?)/m', $file_as_string, $matches, PREG_SET_ORDER);

		$results = [];
		foreach ($matches as $m) {
			$results[$m[1]] = $m[2]; // überschreibt ältere Werte
		}

		return $results;
	}

	function format_results_from_dict(array $results_dict, array $result_names): string {
		$parts = [];
		foreach ($result_names as $name) {
			if (isset($results_dict[$name])) {
				$value = $results_dict[$name];
				if (is_numeric($value) && intval($value) == $value && abs($value) >= 1000) {
					$value = number_format(intval($value), 0, '.', ',');
				}
				$parts[] = "$name: $value";
			}
		}

		return $parts ? implode(', ', $parts) : '';
	}

	function extract_trial_index($text, $nr) {
		if (preg_match('/\bTrial-Index:\s*(\d+)/', $text, $matches)) {
			return (int)$matches[1];
		}
		return $nr;
	}

	function read_log_excerpt($file_path, $max_bytes = 512 * 1024) {
		$size = @filesize($file_path);
		if ($size === false || $size <= 2 * $max_bytes) {
			return file_get_contents($file_path);
		}
		$fh = @fopen($file_path, "rb");
		if (!$fh) {
			return "";
		}
		$head = fread($fh, $max_bytes);
		fseek($fh, -$max_bytes, SEEK_END);
		$tail = fread($fh, $max_bytes);
		fclose($fh);
		return $head . "\n... [middle omitted while inspecting the log] ...\n" . $tail;
	}

	function get_omitted_logs_metadata($run_dir) {
		$path = "$run_dir/omitted_logs.json";
		if(!is_file($path)) {
			return null;
		}
		$raw = @file_get_contents($path);
		if($raw === false) {
			return null;
		}
		$data = json_decode($raw, true);
		return is_array($data) ? $data : null;
	}

	function get_omitted_log_commands($run_dir) {
		$meta = get_omitted_logs_metadata($run_dir);
		$commands = $meta["commands"] ?? [];
		return is_array($commands) ? $commands : [];
	}

	function get_run_folder_hint_from_commands($commands) {
		foreach($commands as $command) {
			if(is_string($command) && preg_match('/^omniopt_share\s+(.+?)\s+--update(?:\s|$)/', $command, $match)) {
				return $match[1];
			}
		}
		return "<run-folder>";
	}

	function format_local_log_command($run_folder_hint, $local_file) {
		$hint = trim($run_folder_hint);
		if($hint === "" || $hint === "<run-folder>") {
			return "less <run-folder>/$local_file";
		}

		// shlex.quote() on the Python side may have wrapped the run folder.
		if(strlen($hint) >= 2) {
			$first = $hint[0];
			$last = substr($hint, -1);
			if(($first === "'" && $last === "'") || ($first === '"' && $last === '"')) {
				$hint = substr($hint, 1, -1);
			}
		}

		return "less " . escapeshellarg(rtrim($hint, "/") . "/" . $local_file);
	}

	function build_missing_log_help_html($run_dir, $specific_filename = null) {
		$commands = get_omitted_log_commands($run_dir);
		$run_folder_hint = get_run_folder_hint_from_commands($commands);
		$html = "<p>This log file was not uploaded to this share.</p>";

		if(count($commands)) {
			$html .= "<p>To upload it, run one of these commands on the machine that has the run folder:</p>";
			foreach($commands as $label => $command) {
				if(!is_string($command)) {
					continue;
				}
				$html .= "<p><b>" . htmlspecialchars(strval($label), ENT_QUOTES) . "</b></p>";
				$html .= "<pre>" . htmlspecialchars($command, ENT_QUOTES) . "</pre>";
			}
		} else {
			$html .= "<p>To upload it, run "
				. "<tt>omniopt_share &lt;run-folder&gt; --update --send_all_single_runs</tt> "
				. "on the machine that has the run folder.</p>";
		}

		$local_file = $specific_filename !== null
			? $specific_filename
			: "single_runs/<job-id>/<job-id>_0_log.out";
		$html .= "<p>To view it locally instead, open it on that machine:</p>";
		$html .= "<pre>" . htmlspecialchars(format_local_log_command($run_folder_hint, $local_file), ENT_QUOTES) . "</pre>";
		return $html;
	}

	function generate_log_tabs($run_dir, $log_files, $result_names) {
		$red_cross = "<span><img style='height: 1em' src='emojis/red_cross.svg' /></span>";
		$green_checkmark = "<span><img style='height: 1em' src='emojis/green_checkmark.svg' /></span>";
		$gear = "<span><img style='height: 1em' src='emojis/gear.svg' /></span>";
		$memory = "<span><img style='height: 1em' src='i/memory.svg' /></span>";
		$time_warning = "<span><img style='height: 1em' src='i/timeout.svg' /></span>";

		$output = '<section class="tabs" style="width: 100%"><menu role="tablist" aria-label="Single-Runs">';

		$i = 0;

		foreach ($log_files as $nr => $file) {
			$file_path = "$run_dir/$file";
			$checkmark = $red_cross;
			if(is_file($file_path) && is_readable($file_path) && is_ascii_or_utf8($file_path)) {
				$file_as_string = read_log_excerpt($file_path);

				$status = "";

				if (file_string_contains_results($file_as_string, $result_names)) {
					$status = "success";
					$checkmark = $green_checkmark;
				} else {
					if(preg_match("/(?:(?:oom_kill\s+event)|(?:CUDA out of memory))/i", $file_as_string)) {
						$status = "oom";
						$checkmark = $memory;
					} else if(ends_with_submitit_info($file_as_string)) {
						$status = "failed";
						$checkmark = $red_cross;
					} else if(contains_slurm_time_limit_error($file_as_string)) {
						$status = "time_warning";
						$checkmark = $time_warning;
					} else {
						$status = "still_working";
						$checkmark = $gear;
					}
				}

				$runtime = get_runtime($file_as_string);
				$runtime_string = get_runtime_human_format($runtime);

				$brackets = [];

				if($runtime_string == "0s" || !$runtime_string) {
					$runtime_string = "";
				} else {
					$brackets[] = $runtime_string;
				}

				$exit_code_from_file = get_exit_code_from_outfile($file_as_string);

				if($exit_code_from_file != 0 && $exit_code_from_file != "") {
					$brackets[] = "exit-code: $exit_code_from_file";
				}

				$brackets_string = "";

				$results_dict = extract_results_dict($file_as_string);

				$res_strings = format_results_from_dict($results_dict, $result_names);

				if($res_strings) {
					$brackets[] = $res_strings;
				}

				if(count($brackets)) {
					$brackets_string = " (".implode(", ", $brackets).")";
				}

				$trial_index_or_nr = extract_trial_index($file_as_string, $nr);

				$tab_text = "$trial_index_or_nr$brackets_string";
				$safe_tab_text = htmlspecialchars($tab_text, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');
				$tabname = "$safe_tab_text $checkmark";

				$data_array = [
					"trial_index" => (string)$nr,
					"trial_index_or_nr" => (string)$trial_index_or_nr,
					"exit_code" => (string)$exit_code_from_file,
					"runtime" => (string)$runtime,
					"status" => (string)$status
				];

				if (!empty($result_names)) {
					foreach ($result_names as $name) {
						if (isset($results_dict[$name])) {
							$data_array[(string)$name] = (string)$results_dict[$name];
						}
					}
				}

				$data_parts = [];
				foreach ($data_array as $data_key => $data_value) {
					$safe_data_key = preg_replace('/[^A-Za-z0-9_.-]/', '_', (string)$data_key);
					$safe_data_value = preg_replace('/[^A-Za-z0-9_.:-]/', '_', (string)$data_value);
					$data_parts[] = 'data-' . $safe_data_key . '=' . $safe_data_value;
				}
				$data = " " . implode(" ", $data_parts);

				$aria_selected_= $i == 0 ? 'aria-selected="true"' : '';
				$safe_file = htmlspecialchars(addslashes((string)$file), ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');

				$output .= '<button '.$data.' onclick="load_log_file('.$i.', \''.$safe_file.'\')" role="tab" '.$aria_selected_.' aria-controls="single_run_'.$i.'">'.$tabname."</button>\n";
				$i++;
			}
		}

		$omitted_meta = get_omitted_logs_metadata($run_dir);
		$omitted_entries = $omitted_meta["omitted"] ?? [];
		$logs_skipped = !empty($omitted_meta["single_run_logs_skipped"]);
		$has_missing_logs = count($omitted_entries) > 0 || $logs_skipped;
		if($has_missing_logs) {
			$missing_label = "Missing logs";
			if(count($omitted_entries)) {
				$missing_label .= " (" . count($omitted_entries) . ")";
			}
			$output .= '<button role="tab" aria-controls="single_run_missing">'
				. htmlspecialchars($missing_label, ENT_QUOTES) . "</button>\n";
			$i++;
		}

		$output .= '</menu>';

		$j = 0;
		foreach ($log_files as $nr => $file) {
			$file_path = $run_dir . '/' . $file;
			$output .= '<article role="tabpanel" id="single_run_' . $j . '">';
			// Load every log on demand.  Converting all logs (or even just
			// the first one) server-side exhausts PHP's memory limit for
			// large runs; the browser handles ANSI -> HTML instead.
			$output .= "<div id='spinner_log_$j' class='spinner'></div>";

			$output .= copy_id_to_clipboard_string("single_run_{$j}_pre", $file_path);
			$output .= '<pre id="single_run_'.$j.'_pre" data-log-file="'
				. htmlspecialchars($file, ENT_QUOTES) . '"></pre>';
			$output .= copy_id_to_clipboard_string("single_run_{$j}_pre", $file_path);
			$output .= '</article>';
			$j++;
		}

		if($has_missing_logs) {
			$output .= '<article role="tabpanel" id="single_run_missing">';
			$output .= "<h3>Some single-run logs were not shared</h3>";
			if($logs_skipped) {
				$output .= "<p>Single-run logs were omitted completely when this run was shared.</p>";
			} else {
				$output .= "<p>By default only logs from failed or interrupted jobs are shared. "
					. "Successful logs and logs above the upload cap were left out.</p>";
			}

			if(count($omitted_entries)) {
				$output .= "<ul>";
				$reasons = [
					"successful" => "successful job (logs are skipped by default)",
					"log cap" => "omitted by the failed-log size cap",
				];
				foreach($omitted_entries as $entry) {
					if(!is_array($entry)) {
						continue;
					}
					$folder = isset($entry["folder"]) ? strval($entry["folder"]) : "unknown";
					$reason = isset($entry["reason"]) ? strval($entry["reason"]) : "";
					$reason_text = $reasons[$reason] ?? $reason;
					$output .= "<li><tt>" . htmlspecialchars($folder, ENT_QUOTES) . "</tt>"
						. ($reason_text !== "" ? " &mdash; " . htmlspecialchars($reason_text, ENT_QUOTES) : "")
						. "</li>";
				}
				$output .= "</ul>";
			}

			$commands = $omitted_meta["commands"] ?? [];
			if(is_array($commands) && count($commands)) {
				$output .= "<p>To see these logs here as well, run one of these commands on the machine that has the run folder:</p>";
				foreach($commands as $label => $command) {
					if(!is_string($command)) {
						continue;
					}
					$output .= "<p><b>" . htmlspecialchars(strval($label), ENT_QUOTES) . "</b></p>";
					$output .= "<pre>" . htmlspecialchars($command, ENT_QUOTES) . "</pre>";
				}
			}

			$run_folder_hint = get_run_folder_hint_from_commands(is_array($commands) ? $commands : []);
			$output .= "<p>To view an omitted log locally instead, open it on the machine that has the run folder, e.g.:</p>";
			$output .= "<pre>" . htmlspecialchars(format_local_log_command($run_folder_hint, "single_runs/<job-id>/<job-id>_0_log.out"), ENT_QUOTES) . "</pre>";
			$output .= '</article>';
		}

		$output .= '</section>';
		return [$output, $i];
	}

	function is_valid_user_id($value) {
		if($value === null) {
			return false;
		}
		return !!preg_match('/^[a-zA-Z0-9_]+$/', $value);
	}

	function is_valid_experiment_name($value) {
		if($value === null) {
			return false;
		}
		return !!preg_match('/^[a-zA-Z-0-9_]+$/', $value);
	}

	function is_valid_run_nr($value) {
		if($value === null) {
			return false;
		}
		return !!preg_match('/^\d+$/', $value);
	}

	function remove_ansi_escape_sequences($string) {
		$lines = explode("\n", $string);
		$result = array();
		$in_sixel = false;

		foreach ($lines as $line) {
			if (preg_match('/^\x1bP.*q/', $line)) {
				$in_sixel = true;
				$result[] = $line;
				continue;
			}

			if ($in_sixel && strpos($line, "\x1b\\") !== false) {
				$in_sixel = false;
				$result[] = $line;
				continue;
			}

			if ($in_sixel) {
				$result[] = $line;
				continue;
			}

			$line = preg_replace('/\x1b\[[0-9;]*[A-Za-z]/', '', $line);
			$line = preg_replace('/\x1b\][^\x07]*\x07/', '', $line);
			$line = preg_replace('/\x1b[\(\)][0-9A-Za-z]/', '', $line);
			$line = preg_replace('/\x1b=|\x1b>/', '', $line);
			$line = preg_replace('/\x1b./', '', $line);

			$result[] = $line;
		}

		return implode("\n", $result);
	}

	function highlight_debug_info($log) {
		$log = preg_replace('/(E[0-9]{4}.*?)(?=\n|$)/', '<span style="color:red;">$1</span>', $log);

		$log = preg_replace('/(WARNING:.*?)(?=\n|$)/', '<span style="color:orange;">$1</span>', $log);

		$log = preg_replace('/(INFO.*?)(?=\n|$)/', '<span style="color:green;">$1</span>', $log);

		$log = preg_replace_callback('/(DEBUG INFOS START.*?DEBUG INFOS END)/s', function($matches) {
			$debugInfo = $matches[0];

			$debugInfo = preg_replace('/(Program-Code:.*?)(?=\n|$)/', '<span style="color:green;">$1</span>', $debugInfo);

			$debugInfo = preg_replace('/(File:.*?)(?=\n|$)/', '<span style="color:blue;">$1</span>', $debugInfo);

			$debugInfo = preg_replace('/(UID:.*?)(?=\n|$)/', '<span style="color:gray;">$1</span>', $debugInfo);
			$debugInfo = preg_replace('/(GID:.*?)(?=\n|$)/', '<span style="color:gray;">$1</span>', $debugInfo);

			$debugInfo = preg_replace('/(Status-Change-Time:.*?)(?=\n|$)/', '<span style="color:blue;">$1</span>', $debugInfo);
			$debugInfo = preg_replace('/(Last access:.*?)(?=\n|$)/', '<span style="color:blue;">$1</span>', $debugInfo);
			$debugInfo = preg_replace('/(Last modification:.*?)(?=\n|$)/', '<span style="color:blue;">$1</span>', $debugInfo);

			$debugInfo = preg_replace('/(Size:.*?)(?=\n|$)/', '<span style="color:purple;">$1</span>', $debugInfo);
			$debugInfo = preg_replace('/(Permissions:.*?)(?=\n|$)/', '<span style="color:purple;">$1</span>', $debugInfo);

			$debugInfo = preg_replace('/(Owner:.*?)(?=\n|$)/', '<span style="color:green;">$1</span>', $debugInfo);

			$debugInfo = preg_replace('/(Hostname:.*?)(?=\n|$)/', '<span style="color:orange;">$1</span>', $debugInfo);

			return '<div style="background-color:#f0f0f0;padding:10px;border:1px solid #ddd;">' . $debugInfo . '</div>';
		}, $log);

		$log = preg_replace('/(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})/', '<span style="color:blue;">$1</span>', $log);

		return $log;
	}

	function get_exit_code_from_outfile(string $input): ?int {
		// Pattern looks for "EXIT_CODE: " followed by one or more digits at the end of the string
		$pattern = '/EXIT_CODE:\s*(\d+)\s*/';

		if (preg_match($pattern, $input, $matches) === 1) {
			$exitCode = intval($matches[1]);
			return $exitCode;
		}

		return null;
	}

	function get_runtime($string) {
		if (!$string) {
			return null;
		}

		$pattern = '/submitit INFO \((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})\)/';
		preg_match_all($pattern, $string, $matches);
		$dates = $matches[1];

		$unixTimes = [];
		foreach ($dates as $date) {
			$formattedDate = str_replace(',', '.', $date);
			$unixTimes[] = strtotime($formattedDate);
		}

		if (!count($unixTimes)) {
			return 0;
		}

		return max($unixTimes) - min($unixTimes);
	}

	function get_runtime_human_format($seconds) {
		if ($seconds <= 0) {
			return "0s";
		}

		$hours = floor($seconds / 3600);
		$minutes = floor(($seconds % 3600) / 60);
		$remainingSeconds = $seconds % 60;

		$result = [];
		if ($hours > 0) $result[] = "{$hours}h";
		if ($minutes > 0) $result[] = "{$minutes}m";
		if ($remainingSeconds > 0 || empty($result)) $result[] = "{$remainingSeconds}s";

		return implode(":", $result);
	}

	function extract_min_max_ram_cpu_from_worker_info($data) {
		preg_match_all('/CPU: ([\d\.]+)%, RAM: ([\d\.]+) MB/', $data, $matches);

		$cpu_values = $matches[1];
		$ram_values = $matches[2];

		if (empty($cpu_values) || empty($ram_values)) {
			echo "";
			return "";
		}

		function calculate_average($values) {
			return array_sum($values) / count($values);
		}

		function calculate_median($values) {
			sort($values);
			$count = count($values);
			$middle = floor($count / 2);
			if ($count % 2) {
				return $values[$middle];
			} else {
				return ($values[$middle - 1] + $values[$middle]) / 2;
			}
		}

		$min_cpu = min($cpu_values);
		$max_cpu = max($cpu_values);
		$avg_cpu = calculate_average($cpu_values);
		$median_cpu = calculate_median($cpu_values);

		$min_ram = min($ram_values);
		$max_ram = max($ram_values);
		$avg_ram = calculate_average($ram_values);
		$median_ram = calculate_median($ram_values);

		$html = '<table>';
		$html .= '<tr><th>Min RAM (MB)</th><th>Max RAM (MB)</th><th>Avg RAM (MB)</th><th>Median RAM (MB)</th>';
		$html .= '<th>Min CPU (%)</th><th>Max CPU (%)</th><th>Avg CPU (%)</th><th>Median CPU (%)</th></tr>';
		$html .= '<tr>';
		$html .= '<td>' . htmlspecialchars($min_ram) . '</td>';
		$html .= '<td>' . htmlspecialchars($max_ram) . '</td>';
		$html .= '<td>' . htmlspecialchars(round($avg_ram, 2)) . '</td>';
		$html .= '<td>' . htmlspecialchars($median_ram) . '</td>';
		$html .= '<td>' . htmlspecialchars($min_cpu) . '</td>';
		$html .= '<td>' . htmlspecialchars($max_cpu) . '</td>';
		$html .= '<td>' . htmlspecialchars(round($avg_cpu, 2)) . '</td>';
		$html .= '<td>' . htmlspecialchars($median_cpu) . '</td>';
		$html .= '</tr>';
		$html .= '</table>';

		return $html;
	}

	function check_folder_permissions($directory, $expectedUser, $expectedGroup, $alternativeUser, $alternativeGroup, $expectedPermissions) {
		if (getenv('CI') !== false) {
			return false;
		}

		if (!is_dir($directory)) {
			echo "<i>Error: '$directory' is not a valid directory</i>\n";
			return true;
		}

		$stat = stat($directory);
		if ($stat === false) {
			echo "<i>Error: Unable to retrieve information for '$directory'</i><br>\n";
			return;
		}

		$currentUser = posix_getpwuid($stat['uid'])['name'] ?? 'unknown';
		$currentGroup = posix_getgrgid($stat['gid'])['name'] ?? 'unknown';
		$currentPermissions = substr(sprintf('%o', $stat['mode']), -4);

		$issues = false;

		if ($currentUser !== $expectedUser) {
			if ($currentUser !== $alternativeUser) {
				$issues = true;
				echo "<i>Ownership issue: Current user is '$currentUser'. Expected user is '$expectedUser'</i><br>\n";
				echo "<samp>chown $expectedUser $directory</samp>\n<br>";
			}
		}

		if ($currentGroup !== $expectedGroup) {
			if ($currentGroup !== $alternativeGroup) {
				$issues = true;
				echo "<i>Ownership issue: Current group is '$currentGroup'. Expected group is '$expectedGroup'</i><br>\n";
				echo "<samp>chown :$expectedGroup $directory</samp><br>\n";
			}
		}

		if (intval($currentPermissions, 8) !== $expectedPermissions) {
			$issues = true;
			echo "<i>Permissions issue: Current permissions are '$currentPermissions'. Expected permissions are '" . sprintf('%o', $expectedPermissions) . "'</i><br>\n";
			echo "<samp>chmod " . sprintf('%o', $expectedPermissions) . " $directory\n</samp><br>";
		}

		return $issues;
	}

	function warn($message) {
		echo "Warning: " . $message . "\n";
	}

	/**
	 * Decide which run folder an upload must target.
	 *
	 * The server treats the run UUID as the job identity:
	 *
	 *   * non-empty UUID that already exists for this user/experiment
	 *     -> update that folder in place;
	 *   * non-empty UUID that does not exist (or belongs to another
	 *     user/experiment) -> return null so a brand-new folder is created;
	 *   * missing/empty UUID -> return null (create a new folder), unless
	 *     the caller explicitly opts into the legacy "latest folder"
	 *     fallback.
	 *
	 * The legacy fallback must NEVER be used for manifest uploads: an
	 * upload without a UUID is not proof that it belongs to the newest
	 * existing share.  Mixing a new job into an old one is far worse than
	 * creating an extra folder.
	 */
	function resolve_share_target_folder($update_uuid, $user_id, $experiment_name, $allow_latest_fallback = false): ?string {
		$update_uuid = is_string($update_uuid) ? trim($update_uuid) : "";

		if ($update_uuid !== "") {
			return find_matching_uuid_run_folder($update_uuid, $user_id, $experiment_name);
		}

		if ($allow_latest_fallback) {
			return find_latest_run_folder($user_id, $experiment_name);
		}

		return null;
	}

	function find_matching_uuid_run_folder(string $targetUUID, $user_id, $experiment_name): ?string {
		$targetUUID = trim($targetUUID);
		if ($targetUUID === "") {
			return null;
		}

		try {
			// Validation using preg_match - this may trigger the JIT error
			if (!preg_match("/^[a-zA-Z0-9_-]+$/", $user_id) || 
				!preg_match("/^[a-zA-Z0-9_-]+$/", $experiment_name)) {
				return null;
			}
		} catch (Throwable $t) {
			handle_jit_security_error($t);
		}

		$base_dir = $GLOBALS["sharesPath"]."/$user_id/$experiment_name";
		$glob_str = $base_dir."/*/state_files/run_uuid";
		$files = glob($glob_str);
		if ($files === false) $files = [];
		// Fallback: older shares may have stored it at the top level.
		$files = array_merge($files, glob($base_dir."/*/run_uuid") ?: []);

		if (empty($files)) return null;

		foreach ($files as $file) {
			if (is_link($file) || !is_file($file)) continue;
			$file_size = @filesize($file);
			if ($file_size === false || $file_size > 4096) continue;
			$rawContent = file_get_contents($file, false, null, 0, 4096);
			if ($rawContent === false) continue;

			// SAFE ALTERNATIVE: Use str_replace/trim instead of preg_replace
			// This avoids triggering the JIT memory allocation entirely.
			$fileContent = str_replace([" ", "\n", "\r", "\t"], '', $rawContent);

			if ($fileContent === $targetUUID) {
				// File is at <run>/state_files/run_uuid or <run>/run_uuid.
				// Go up to the run folder (the numeric directory).
				$parent = dirname($file);
				$run_dir = (basename($parent) === "state_files") ? dirname($parent) : $parent;
				if (is_link($run_dir) || !is_dir($run_dir)
					|| !share_path_is_within($run_dir, $base_dir)
					|| !share_path_is_within($run_dir, $GLOBALS["sharesPath"])) {
					continue;
				}
				return $run_dir;
			}
		}

		return null;
	}

	/**
	 * Diagnostic helper to explain the JIT/Security failure
	 */
	function handle_jit_security_error($t) {
		echo "### PHP Security Restriction Detected\n";
		echo "**Error:** " . $t->getMessage() . "\n\n";
		echo "### Mandatory Fixes:\n";
		echo "1. **Disable Regex JIT:** Add `pcre.jit=0` to your `php.ini` file.\n";
		echo "2. **Systemd Hardening:** Your web server may have `MemoryDenyWriteExecute=yes`. \n";
		echo "   Run: `sudo systemctl edit apache2` (or your php-fpm service) and set:\n";
		echo "   `[Service]`\n";
		echo "   `MemoryDenyWriteExecute=no`\n\n";
		echo "3. **Apply:** `sudo systemctl daemon-reload && sudo systemctl restart apache2`\n";
		exit(1);
	}

	function delete_folder($folder) {
		if (is_link($folder)) {
			return my_unlink($folder);
		}
		$files = array_diff(scandir($folder), array('.', '..'));

		foreach ($files as $file) {
			$child = "$folder/$file";
			if (is_link($child) || !is_dir($child)) {
				my_unlink($child);
			} else {
				delete_folder($child);
			}
		}

		return rmdir($folder);
	}

	function find_latest_run_folder($user_id, $experiment_name): ?string {
		try {
			if (!preg_match("/^[a-zA-Z0-9_-]+$/", $user_id) ||
				!preg_match("/^[a-zA-Z0-9_-]+$/", $experiment_name)) {
				return null;
			}
		} catch (Throwable $t) {
			handle_jit_security_error($t);
		}

		$base_dir = $GLOBALS["sharesPath"]."/$user_id/$experiment_name";
		$glob_str = $base_dir."/*";
		$candidates = glob($glob_str);
		if ($candidates === false || empty($candidates)) {
			return null;
		}

		$candidates = array_values(array_filter($candidates, function($candidate) use ($base_dir) {
			return is_dir($candidate) && !is_link($candidate)
				&& share_path_is_within($candidate, $base_dir)
				&& share_path_is_within($candidate, $GLOBALS["sharesPath"]);
		}));
		if (empty($candidates)) {
			return null;
		}

		usort($candidates, function($a, $b) {
			return filemtime($b) <=> filemtime($a);
		});
		return $candidates[0];
	}

	function create_new_folder($user_id, $experiment_name) {
		if (!is_string($user_id) || !is_string($experiment_name)
			|| !is_valid_user_or_experiment_name($user_id)
			|| !is_valid_user_or_experiment_name($experiment_name)) {
			return null;
		}

		$i = 0;
		$sharesPath = $GLOBALS["sharesPath"];
		$basePath = "$sharesPath/$user_id/$experiment_name";

		while ($i <= 1000) {
			$newFolder = "$basePath/$i";

			if (!file_exists($newFolder)) {
				try {
					if (@mkdir($newFolder, 0755, true)) {
						return $newFolder;
					}
					throw new Exception(error_get_last()['message'] ?? 'Unknown error');
				} catch (Exception $e) {
					if (file_exists($newFolder)) { $i++; continue; }

					$absPath = realpath($sharesPath) ?: $sharesPath;
					$phpService = "php" . PHP_MAJOR_VERSION . "." . PHP_MINOR_VERSION . "-fpm";

					echo "### Critical System Restriction Found\n";
					echo "**Error:** " . $e->getMessage() . "\n";
					echo "**Confirmed:** Ownership is correct (www-data), but OS is blocking the write.\n\n";

					echo "### 1. AppArmor / SELinux (Most Likely)\n";
					echo "Run this command to see if the kernel is blocking the path:\n";
					echo "\n";
					echo "sudo dmesg | grep -i 'denied' | tail -n 5\n";
					echo "\n";
					echo "If you see 'apparmor=\"DENIED\"', you must update the profile in `/etc/apparmor.d/`.\n\n";

					echo "\n\n";
					echo 'echo "  capability net_admin," | sudo tee -a /etc/apparmor.d/local/usr.sbin.php-fpm' . "\n";
					echo 'echo "  / rw," | sudo tee -a /etc/apparmor.d/local/usr.sbin.php-fpm' . "\n";
					echo "\n\n";

					echo "Also try:\n\n";
					echo "sudo setfacl -R -m u:www-data:rwx $absPath\n";
					echo "sudo setfacl -R -d -m u:www-data:rwx $absPath\n";
					echo "\n\n";

					echo "### 2. Identify and Fix Service Sandbox\n";
					echo "Try editing the specific PHP service or Apache:\n";
					echo "\nsudo systemctl edit $phpService\n\nOR\n\nsudo systemctl edit apache2\n\n";
					echo "Add these lines:\n";
					echo "\n";
					echo "[Service]\n";
					echo "ReadWritePaths=$absPath\n";
					echo "ProtectSystem=off\n\n";
					echo "\n";
					echo "Apply changes:\n";
					echo "\n\nsudo systemctl daemon-reload && sudo systemctl restart $phpService apache2\n\n";

					error_log("OS blocked mkdir at $absPath despite valid permissions.");
					exit(1);
				}
			}
			$i++;
		}
		exit(1);
	}

	function search_for_hash_file($directory, $new_upload_md5) {
		$files = glob($directory);

		foreach ($files as $file) {
			try {
				if (is_link($file) || !is_file($file)) {
					continue;
				}
				$file_size = @filesize($file);
				if ($file_size === false || $file_size > 4096) {
					continue;
				}
				$file_content = file_get_contents($file, false, null, 0, 4096);

				if ($file_content === $new_upload_md5) {
					return [true, dirname($file)];
				}
			} catch (AssertionError $e) {
				print($e->getMessage());
			}
		}

		return [false, null];
	}

	function extract_path_components($found_hash_file_dir) {
		$pattern = "#^".$GLOBALS["sharesPath"]."/([^/]+)/([^/]+)/(\d+)$#";

		if (preg_match($pattern, $found_hash_file_dir, $matches)) {
			assert(isset($matches[1]), "Failed to extract user from path: $found_hash_file_dir");
			assert(isset($matches[2]), "Failed to extract experiment name from path: $found_hash_file_dir");
			assert(isset($matches[3]), "Failed to extract run ID from path: $found_hash_file_dir");

			$user = $matches[1];
			$experiment_name = $matches[2];
			$run_dir = $matches[3];

			return [$user, $experiment_name, $run_dir];
		} else {
			warn("The provided path does not match the expected pattern: $found_hash_file_dir");
			return [null, null, null];
		}
	}

	function get_user_folder($_uuid_folder, $user_id, $experiment_name, $run_nr="") {
		if (!is_string($user_id) || !is_string($experiment_name)
			|| !is_valid_user_or_experiment_name($user_id)
			|| !is_valid_user_or_experiment_name($experiment_name)) {
			return null;
		}

		if ($run_nr !== "" && $run_nr !== null) {
			if (!is_string($run_nr) && !is_int($run_nr)) {
				return null;
			}
			$run_nr = (string)$run_nr;
			if (!preg_match('/^\d+$/', $run_nr)) {
				return null;
			}
		}

		$probe_dir = $GLOBALS["sharesPath"]."/$user_id/$experiment_name/$run_nr";

		if($run_nr != "" && is_dir($probe_dir) && !is_link($probe_dir)
			&& share_path_is_within($probe_dir, $GLOBALS["sharesPath"]."/$user_id/$experiment_name")
			&& share_path_is_within($probe_dir, $GLOBALS["sharesPath"])) {
			return $probe_dir;
		}

		if(getenv("disable_folder_creation")) {
			return;
		}

		if (!$_uuid_folder) {
			$userFolder = create_new_folder($user_id, $experiment_name);
		} else {
			if (!is_string($_uuid_folder) || is_link($_uuid_folder) || !is_dir($_uuid_folder)
				|| !share_path_is_within($_uuid_folder, $GLOBALS["sharesPath"])) {
				return null;
			}
			$userFolder = $_uuid_folder;
		}

		return $userFolder;
	}

	function is_valid_zip_file($path) {
		if (!file_exists($path) || !is_readable($path)) {
			return false;
		}

		$handle = fopen($path, 'rb');
		if (!$handle) {
			return false;
		}

		$signature = fread($handle, 4);
		fclose($handle);

		return $signature === "PK\x03\x04";
	}

	function move_files($offered_files, $added_files, $userFolder, $msgUpdate, $msg, $project_md5 = null) {
		$empty_files = [];
		$folder_real = realpath($userFolder);

		if ($folder_real === false || !is_dir($folder_real)) {
			echo "Error sharing the job. Target folder is invalid.\n";
			exit(1);
		}

		foreach ($offered_files as $offered_file) {
			$check_file = $offered_file["file"] ?? null;
			$check_name = $offered_file["filename"] ?? null;
			if (!$check_file || !is_string($check_name) || !file_exists($check_file) || !filesize($check_file)) {
				continue;
			}
			$safe_check_name = share_validate_relative_path($check_name);
			if ($safe_check_name === null) {
				echo "Error sharing the job. Invalid file name.\n";
				exit(1);
			}
			if (preg_match("/\.svg$/i", $safe_check_name)) {
				$safe_check_name = "profile_svg";
			}
			if (share_is_blocked_upload_filename($safe_check_name)) {
				echo "Error sharing the job. This file type is not allowed.\n";
				exit(1);
			}
		}

		foreach ($offered_files as $offered_file) {
			$file = $offered_file["file"];
			$filename = $offered_file["filename"];

			if ($file) {
				if(file_exists($file)) {
					if (filesize($file)) {
						$safe_filename = share_validate_relative_path($filename);
						if ($safe_filename === null) {
							echo "Error sharing the job. Invalid file name.\n";
							exit(1);
						}
						$filename = $safe_filename;

						if(preg_match("/\.svg$/i", $filename)) {
							$filename = "profile_svg";
						}

						if (share_is_blocked_upload_filename($filename)) {
							echo "Error sharing the job. This file type is not allowed.\n";
							exit(1);
						}

						$dest = "$folder_real/$filename";
						$dest_dir = dirname($dest);
						if(!is_dir($dest_dir)) {
							@mkdir($dest_dir, 0755, true);
						}
						if (!share_path_is_within($dest_dir, $folder_real) || is_link($dest)) {
							echo "Error sharing the job. Invalid destination path.\n";
							exit(1);
						}

						$sample = file_get_contents($file, false, null, 0, 2 * 1024 * 1024);
						$is_valid_text = is_string($sample) && mb_check_encoding($sample, 'UTF-8');

						if ($is_valid_text || is_valid_zip_file($file)) {
							try {
								$moved = move_uploaded_file($file, $dest);
								if (!$moved) {
									$moved = @rename($file, $dest);
								}
								if (!$moved) {
									$moved = @copy($file, $dest);
									if ($moved) {
										@unlink($file);
									}
								}
								if ($moved) {
									$added_files++;
								} else {
									error_log("\nFailed to move $file to $dest\n");
								}
							} catch (Exception $e) {
								error_log("\nAn exception occured trying to move $file to $dest: $e\n");
							}
						} else {
							dier("$filename: \$content was not ASCII, UTF8-file or zip");
						}
					} else {
						$empty_files[] = $filename;
					}
				}
			}
		}

		if ($added_files) {
			if ($project_md5 !== null) {
				@file_put_contents("$userFolder/hash.md5", $project_md5);
			}
			if (isset($_GET["update"])) {
				echo $msgUpdate;
			} else {
				echo $msg;
			}
			exit(0);
		} else {
			if (count($empty_files)) {
				$empty_files_string = implode(", ", $empty_files);
				echo "Error sharing the job. The following files were empty: $empty_files_string. \n";
			} else {
				echo "Error sharing the job. No Files were found. \n";
			}
			exit(1);
		}
	}

	function remove_extra_slashes_from_url($string) {
		$pattern = '/(?<!:)(\/{2,})/';

		$cleaned_string = preg_replace($pattern, '/', $string);

		return $cleaned_string;
	}

	function warn_if_low_disk_space($userFolder, $minFreeMB = 100) {
		$freeBytes = disk_free_space($userFolder);
		if ($freeBytes === false) {
			error_log("Could not determine free space for: $userFolder");
			return false;
		}

		$freeMB = $freeBytes / (1024 * 1024);

		if ($freeMB < $minFreeMB) {
			error_log("WARNING: Low disk space in '$userFolder': only " . round($freeMB, 2) . " MB left.");
			return true;
		}

		return false;
	}

	function move_files_if_not_already_there($project_md5, $update_uuid, $BASEURL, $user_id, $experiment_name, $run_id, $offered_files, $userFolder, $uuid_folder) {
		$added_files = 0;

		$found_hash_file_data = search_for_hash_file($GLOBALS["sharesPath"]."/$user_id/$experiment_name/*/hash.md5", $project_md5);

		$found_hash_file = $found_hash_file_data[0];
		$found_hash_file_dir = $found_hash_file_data[1];

		$password_hash_file = "$userFolder/password.sha256";
		$get_password = "";

		if(isset($_GET["password"]) && is_scalar($_GET["password"]) && (string)$_GET["password"] !== "") {
			$candidate_hash = hash("sha256", (string)$_GET["password"]);
			$get_password = function_exists("password_hash") ? password_hash($candidate_hash, PASSWORD_DEFAULT) : $candidate_hash;
		}

		if ($found_hash_file && ($update_uuid === null || $update_uuid === "")) {
			list($user, $experiment_name, $run_id) = extract_path_components($found_hash_file_dir);
			$old_url = remove_extra_slashes_from_url("$BASEURL/share?user_id=$user_id&experiment_name=$experiment_name&run_nr=$run_id");
			echo "This project already seems to have been uploaded. See $old_url\n";
			exit(0);
		} else {
			$url = remove_extra_slashes_from_url("$BASEURL/share?user_id=$user_id&experiment_name=$experiment_name&run_nr=$run_id");

			$first_message = "See $url for live-results.\n";
			$second_message = "Run was successfully shared. See $url\nYou can share the link. It is valid for 90 days.\n";

			if (!(!$uuid_folder || !is_dir($uuid_folder))) {
				$second_message = $first_message;
			}

			if($get_password && !file_exists($password_hash_file)) {
				file_put_contents($password_hash_file, $get_password, LOCK_EX);
			}

			move_files(
				$offered_files,
				$added_files,
				$userFolder,
				$first_message,
				$second_message,
				$project_md5
			);
		}
	}

	function get_offered_files($acceptable_files, $acceptable_file_names, $i) {
		foreach ($acceptable_files as $acceptable_file) {
			$tmp_name = $_FILES[$acceptable_file]['tmp_name'] ?? null;
			$offered_files[$acceptable_file] = array(
				"file" => is_string($tmp_name) && $tmp_name !== "" ? $tmp_name : null,
				"filename" => $acceptable_file_names[$i]
			);
			$i++;
		}

		return [$offered_files, $i];
	}

	function rrmdir($dir) {
		if (is_link($dir)) {
			return my_unlink($dir);
		}
		if (is_dir($dir)) {
			$objects = scandir($dir);

			foreach ($objects as $object) {
				if ($object != '.' && $object != '..') {
					$object_path = $dir.'/'.$object;
					if (is_link($object_path) || filetype($object_path) != 'dir') {
						if (file_exists($object_path) || is_link($object_path)) {
							try {
								my_unlink($object_path);
							} catch (Exception $e) {
								error_log("An exception occurred while deleting $object_path: " . $e->getMessage());
							}
						}
					} else {
						rrmdir($object_path);
					}
				}
			}

			reset($objects);

			if(is_dir($dir) && !is_link($dir)) {
				rmdir($dir);
			}
		}
	}

	function _delete_old_shares() {
		$oldDirectories = [];
		$currentTime = time();
		$dir = $GLOBALS["sharesPath"];

		function is_dir_empty($dir) {
			return (is_readable($dir) && count(scandir($dir)) == 2);
		}

		foreach (glob("$dir/*/*/*", GLOB_ONLYDIR) as $subdir) {
			$pathParts = explode('/', $subdir);
			$username_dir = $pathParts[1] ?? '';

			if ($username_dir != "s4122485" && $username_dir != "pwinkler") {
				$threshold = ($username_dir === 'runner' || $username_dir === "defaultuser" || $username_dir === "admin") ? 3600 : (3 * 30 * 24 * 3600);

				if(is_dir($subdir)) {
					$dir_date = filemtime($subdir);

					if (is_dir($subdir) && ($dir_date < ($currentTime - $threshold))) {
						$oldDirectories[] = $subdir;
						rrmdir($subdir);
					}

					if (is_dir($subdir) && is_dir_empty($subdir)) {
						$oldDirectories[] = $subdir;
						rrmdir($subdir);
					}
				}
			}
		}

		return $oldDirectories;
	}

	function delete_old_shares () {
		try {
			$oldDirs = _delete_old_shares();
			return $oldDirs;
		} catch (e) {
			error_log(e);
		}
	}

	function ascii_table_to_html($asciiTable) {
		$lines = explode("\n", trim($asciiTable));

		while (!empty($lines) && trim($lines[0]) === '') {
			array_shift($lines);
		}

		$headerText = null;
		if (!empty($lines) && !preg_match('/^[\s]*[┏━┡┩└─]+/u', $lines[0])) {
			$headerText = array_shift($lines);
		}

		$lines = array_filter($lines, function ($line) {
			return !preg_match('/^[\s]*[┏━┡┩└─]+/u', $line);
		});

		if (empty($lines)) return '<p>Error: No valid table found.</p>';

		$headerLine = array_shift($lines);
		$headerCells = preg_split('/\s*[┃│]\s*/u', trim($headerLine, "┃│"));

		$html = $headerText ? "<h2>$headerText</h2>" : '';
		$html .= '<table cellspacing="0" cellpadding="5"><thead><tr>';
		foreach ($headerCells as $cell) {
			$html .= '<th>' . $cell . '</th>';
		}
		$html .= '</tr></thead><tbody>';

		foreach ($lines as $line) {
			$cells = preg_split('/\s*[┃│]\s*/u', trim($line, "┃│"));
			if ($cells !== false && count($cells) === count($headerCells)) {
				$html .= '<tr>';
				foreach ($cells as $cell) {
					$html .= '<td>' . $cell . '</td>';
				}
				$html .= '</tr>';
			}
		}

		$html .= '</tbody></table>';
		return $html;
	}

	function analyze_column_types(array $csv_data, array $column_indices, array $special_col_names): array {
		$column_analysis = [];

		foreach ($column_indices as $index => $column_name) {
			if (in_array($column_name, $special_col_names, true)) {
				continue; // skip special columns
			}

			$has_string = false;
			$has_numeric = false;

			foreach ($csv_data as $row) {
				if (!isset($row[$index])) {
					continue;
				}

				$val = trim((string)$row[$index]);
				if ($val === '') {
					continue;
				}

				// strip quotes around numeric-looking strings
				$val = trim($val, "'\"");

				if (is_numeric($val)) {
					$has_numeric = true;
				} else {
					$has_string = true;
				}

				if ($has_numeric && $has_string) {
					break;
				}
			}

			$column_analysis[$column_name] = [
				'numeric' => $has_numeric,
				'string'  => $has_string
			];
		}

		return $column_analysis;
	}

	function count_column_types($column_analysis) {
		$nr_numerical = 0;
		$nr_string = 0;

		foreach ($column_analysis as $column => $types) {
			if (!empty($types['numeric']) && empty($types['string'])) {
				$nr_numerical++;
			} elseif (!empty($types['string'])) {
				$nr_string++;
			}
		}

		return [$nr_numerical, $nr_string];
	}

	if (!function_exists('str_starts_with')) {
		function str_starts_with(string $haystack, string $needle): bool {
			return substr($haystack, 0, strlen($needle)) === $needle;
		}
	}

	function add_pareto_from_from_file($tabs, $warnings, $run_dir) {
		$pareto_front_txt_file = "$run_dir/pareto_front_table.txt";
		$pareto_front_json_file = "$run_dir/pareto_front_data.json";
		$pareto_front_json_points_file = "$run_dir/pareto_idxs.json";

		$svg_icon = get_icon_html("pareto.svg");

		if(file_exists($pareto_front_json_points_file) && filesize($pareto_front_json_points_file)) {
			$pareto_idxs_json_content = file_get_contents($pareto_front_json_points_file);

			$GLOBALS["json_data"]["pareto_idxs"] = json_decode(json_encode(json_decode($pareto_idxs_json_content)), true);

			$pareto_front_html = "<div id='pareto_front_idxs_plot_container'></div><div id='pareto_from_idxs_table'></div>\n";

			$tabs["{$svg_icon}Pareto-Fronts"] = [
				'id' => 'tab_pareto_fronts',
				'content' => $pareto_front_html,
				'onclick' => "load_pareto_graph_from_idxs();"
			];

		} else if(file_exists($pareto_front_json_file) && file_exists($pareto_front_txt_file) && filesize($pareto_front_json_file) && filesize($pareto_front_txt_file)) {
			$pareto_front_html = "";

			$pareto_front_text = remove_ansi_colors(my_htmlentities(file_get_contents($pareto_front_txt_file)));

			if($pareto_front_text) {
				$pareto_front_html .= "<pre>$pareto_front_text</pre>";
			}

			$pareto_json_content = file_get_contents($pareto_front_json_file);

			$GLOBALS["json_data"]["pareto_front_data"] = json_decode($pareto_json_content);

			if($pareto_front_html) {
				$pareto_front_html = "<div class='caveat warning'>The old algorithm for calculating the pareto-front was buggy. Please re-calculate them using <tt>bash omniopt --calculate_pareto_front_of_job runs/path_to_job/run_nr --live_share</tt>.</div><div id='pareto_front_graphs_container'></div>\n$pareto_front_html";

				$tabs["{$svg_icon}Pareto-Fronts"] = [
					'id' => 'tab_pareto_fronts',
					'content' => $pareto_front_html
				];
			}
		} else {
			if(!file_exists($pareto_front_json_points_file)) {
				$warnings[] = "$pareto_front_json_points_file not found";
			} else if(!filesize($pareto_front_json_points_file)) {
				$warnings[] = "$pareto_front_json_points_file is empty";
			}

			if(!file_exists($pareto_front_json_file)) {
				$warnings[] = "$pareto_front_json_file not found";
			} else if(!filesize($pareto_front_json_file)) {
				$warnings[] = "$pareto_front_json_file is empty";
			}

			if(!file_exists("$pareto_front_txt_file")) {
				$warnings[] = "$pareto_front_txt_file not found";
			} else if(!filesize("$pareto_front_txt_file")) {
				$warnings[] = "$pareto_front_txt_file is empty";
			}
		}

		return [$tabs, $warnings];
	}

	function get_outfiles_tab_from_run_dir ($run_dir, $tabs, $warnings, $result_names) {
		$out_files = get_log_files($run_dir);

		if(count($out_files)) {
			[$content, $i] = generate_log_tabs($run_dir, $out_files, $result_names);

			if ($i > 0) {
				$svg_icon = get_icon_html("tabs.svg");

				$tabs["{$svg_icon}Single Logs"] = [
					'id' => 'tab_logs',
					'content' => $content
				];
			}
		} else {
			$warnings[] = "No out-files found";
		}

		return [$tabs, $warnings];
	}

	function add_tabs_to_string($inputString, $numTabs) {
		$lines = explode("\n", $inputString);
		$tabs = str_repeat("\t", $numTabs);
		$inPre = false;

		foreach ($lines as &$line) {
			$trimmed = strtolower(trim($line));

			if (strpos($trimmed, '<pre') !== false) {
				$inPre = true;
			}

			if (!$inPre) {
				$line = $tabs . $line;
			}

			if (strpos($trimmed, '</pre>') !== false) {
				$inPre = false;
			}
		}

		return implode("\n", $lines);
	}

	function remove_font_face_rules($cssContent) {
		$pattern = '/@font-face\s*\{[^}]*\}/s';
		$cleanedCss = preg_replace($pattern, '', $cssContent);

		return $cleanedCss;
	}

	function remove_excessive_newlines($string) {
		$cleanedString = preg_replace('/\n{3,}/', "\n", $string);

		return $cleanedString;
	}

	function generate_css_style_tag($filePath, $indentLevel = 3) {
		$file_content = file_get_contents($filePath);
		$file_content = remove_font_face_rules($file_content);

		$cssContent = remove_excessive_newlines($file_content);

		if ($cssContent === false) {
			error_log("Error: The file '$filePath' Could not be read.");
			return '';
		}

		//$cssContentWithTabs = add_tabs_to_string($cssContent, $indentLevel);
		//return $cssContentWithTabs."\n";

		return $cssContent;
	}

	function add_param_to_current_url(string $key, string $value): string {
		$scheme = (!empty($_SERVER['HTTPS']) && $_SERVER['HTTPS'] === 'on') ? 'https' : 'http';
		$host = $_SERVER['HTTP_HOST'] ?? 'localhost';
		if (!is_string($host) || !preg_match('/^[A-Za-z0-9.-]+(?::\d+)?$/', $host)) {
			$host = 'localhost';
		}
		$uri = $_SERVER['REQUEST_URI'] ?? '';
		$parts = parse_url($scheme . '://' . $host . $uri);
		parse_str($parts['query'] ?? '', $query);
		$query[$key] = $value;

		return $scheme . '://' . $host
			. ($parts['path'] ?? '')
			. '?' . http_build_query($query);
	}

	function get_export_tab ($tabs, $warnings, $run_dir) {
		if(!file_exists("js/share_functions.js")) {
			$warnings[] = "js/share_functions not found!";

			return [$tabs, $warnings];
		}

		$svg_icon = get_icon_html("export.svg");

		if(!isset($_GET["export"])) {
			$export_url = htmlspecialchars(add_param_to_current_url('export', '1'), ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');

			$tabs["{$svg_icon}Export"] = [
				'id' => 'tab_export',
				'content' => "<a href='$export_url#tab_export'><button>Click here to enable the export (reloads the site)</button></a>"
			];

			return [$tabs, $warnings];
		}

		$run_dir = preg_replace('/^'.preg_replace("/\//", "\\/", $GLOBALS["sharesPath"]).'*/', "", $run_dir);

		$json_flags = JSON_UNESCAPED_SLASHES | JSON_HEX_TAG | JSON_HEX_AMP | JSON_HEX_APOS | JSON_HEX_QUOT;
		$special_col_names = "var special_col_names = ".json_encode($GLOBALS["SPECIAL_COL_NAMES"], $json_flags);

		$json_data_str = "";
		if(count($GLOBALS["json_data"])) {
			foreach ($GLOBALS["json_data"] as $json_name => $json_data) {
				if (!preg_match('/^[A-Za-z_][A-Za-z0-9_]*$/', (string)$json_name)) {
					continue;
				}
				if(!preg_match("/gpu/", $json_name)) {
					$json_data_str .= "var $json_name = " . implode("\n", array_map(fn($i, $l) => $i === 0 ? $l : "$l", array_keys(explode("\n", json_encode($json_data, JSON_PRETTY_PRINT | $json_flags))), explode("\n", json_encode($json_data, JSON_PRETTY_PRINT | $json_flags)))) . ";\n";
				}
			}
		}

		//$json_data_str = add_tabs_to_string($json_data_str, 3);

		$onclicks = [];
		$html_parts = [];

		$skipped_tab_names = [];

		foreach ($tabs as $tabname => $tab) {
			if(!preg_match("/(?:Single Logs|Main-Log|Debug-Logs|Job-Infos|GPU)/", $tabname)) {
				if (isset($tab['content'])) {
					$this_content = "<h1>$tabname</h1>\n".$tab["content"];

					$html_parts[] = $this_content;

					if (isset($tab['onclick'])) {
						$onclicks[] = $tab['onclick'];
					}
				}
			} else {
				$skipped_tab_names[] = $tabname;
			}
		}

		$uniqueOnclicks = array_unique($onclicks);

		$onclick_string = implode(";\n", $uniqueOnclicks);
		if (substr($onclick_string, -1) !== ';') {
			$onclick_string .= ';';
		}

		$html_parts_str = implode("\n", $html_parts);

		$js_dir = "js";
		$js_functions = "";

		$js_files = glob("$js_dir/*.js");
		sort($js_files);

		$defer_files = ["$js_dir/share_functions.js", "$js_dir/pareto_from_idxs.js"];
		$js_files = array_diff($js_files, $defer_files);

		foreach ($js_files as $file) {
			$js_functions .= "\n" . file_get_contents($file);
		}

		foreach ($defer_files as $file) {
			if (file_exists($file)) {
				$js_functions .= "\n" . file_get_contents($file);
			}
		}

		//$js_functions = add_tabs_to_string($js_functions, 3);

		$share_css = generate_css_style_tag("css/share.css");
		$style_css = generate_css_style_tag("style.css");
		$xp_css = generate_css_style_tag("css/xp.css");
		$safe_run_dir = htmlspecialchars((string)$run_dir, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');

		$export_content = "<!DOCTYPE html>
<html lang='en'>
	<head>
		<meta charset='UTF-8'>
		<meta name='viewport' content='width=device-width, initial-scale=1.0'>
		<title>Exported &raquo;$safe_run_dir&laquo; from OmniOpt2-Share</title>
		<script src='https://code.jquery.com/jquery-3.7.1.js'></script>
		<script src='https://cdnjs.cloudflare.com/ajax/libs/gridjs/6.2.0/gridjs.production.min.js'></script>
		<script src='https://cdn.jsdelivr.net/npm/plotly.js-dist@3.0.1/plotly.min.js'></script>
		<link rel='stylesheet' href='https://cdnjs.cloudflare.com/ajax/libs/gridjs/6.2.0/theme/mermaid.css'>
		<style>
$share_css
$style_css
$xp_css
		</style>
	</head>
	<body>
		<script>
			var log = console.log;
			var theme = 'light';

			$special_col_names

$json_data_str
$js_functions

			$(document).ready(function() {
$onclick_string

				colorize_table_entries();
			});
		</script>

		$html_parts_str
	</body>
</html>
";

		$buttons = copy_id_to_clipboard_string("export_tab_content", 'export.html');

		ini_set('memory_limit', '1024M');

		$skipped_tab_names_string = "";
		if(count($skipped_tab_names)) {
			$skipped_tab_names_string = "Skipped tabs: <ul>\n\t<li>".implode("</li>\n\t<li>", $skipped_tab_names)."</li>\n</ul>";
		}

		$export_content = embed_local_images_as_base64($export_content, __DIR__);

		if(!isset($_GET["export_and_exit"])) {
			$export_content = "$skipped_tab_names_string$buttons<pre class='no-highlight' id='export_tab_content'><!-- export.html -->".my_htmlentities($export_content)."\n<!-- export.html --></pre>$buttons";
		}

		$tabs["{$svg_icon}Export"] = [
			'id' => 'tab_export',
			'content' => $export_content
		];

		if(isset($_GET["export_and_exit"])) {
			print $export_content;
			exit(0);
		}

		return [$tabs, $warnings];
	}

	function embed_local_images_as_base64($html, $base_dir = __DIR__) {
		$ret = preg_replace_callback(
			'/<img\s+([^>]*?)src=["\']([^"\']+)["\']([^>]*)>/is',
			function ($m) use ($base_dir) {
				$before = $m[1];
				$src = trim($m[2]);
				$after = $m[3];

				if (preg_match('#^(https?:|data:)#i', $src)) {
					return $m[0];
				}

				$base_real = realpath($base_dir);
				$file_path = $base_dir . '/' . ltrim($src, '/');
				$file_real = realpath($file_path);
				if ($base_real === false || $file_real === false || !is_file($file_real)
					|| strpos($file_real, rtrim($base_real, DIRECTORY_SEPARATOR) . DIRECTORY_SEPARATOR) !== 0) {
					error_log("⚠️ Missing or unsafe image file: $file_path");
					return $m[0];
				}
				$file_path = $file_real;

				$mime = mime_content_type($file_path);
				if (!$mime) $mime = 'application/octet-stream';

				$data = base64_encode(file_get_contents($file_path));
				$data_uri = "data:$mime;base64,$data";

				return "<img {$before}src=\"$data_uri\"{$after}>";
			},
			$html
		);

		return $ret;
	}

	function clean_result_name_lines(array $lines) {
		$cleaned = [];

		foreach ($lines as $line) {
			$cleaned_line = preg_replace('/[^a-zA-ZäöüÖÄÜß_0-9]/u', '', $line);
			$cleaned[] = $cleaned_line;
		}

		return $cleaned;
	}


	function get_result_names_and_min_max ($run_dir, $warnings) {
		$result_names_file = "$run_dir/result_names.txt";
		$result_min_max_file = "$run_dir/result_min_max";

		if (!file_exists($result_min_max_file)) {
			$result_min_max_file = "$run_dir/result_min_max.txt";
		}

		$result_names = [];
		$result_min_max = [];

		// Fallback: extract from bundle.zip if the result files are missing
		// (happens when PHP-ZipArchive is not installed on the server, so
		// the manifest+bundle upload protocol couldn't unpack on receive).
		if ((!is_file($result_names_file) || !is_file($result_min_max_file))
				&& is_file("$run_dir/bundle.zip")) {
			_extract_from_bundle_zip($run_dir, $warnings);
		}

		if(is_file($result_names_file)) {
			$result_names = read_file_as_array($result_names_file);
		} else {
			$warnings[] = "$result_names_file not found";
		}

		if(is_file($result_min_max_file)) {
			$result_min_max = read_file_as_array($result_min_max_file);
		} else {
			$warnings[] = "$result_min_max_file not found";
		}

		$result_names = clean_result_name_lines($result_names);
		$result_min_max = clean_result_name_lines($result_min_max);

		return [$result_names, $result_min_max, $warnings];
	}

	function _extract_from_bundle_zip($run_dir, &$warnings) {
		$bundle = "$run_dir/bundle.zip";
		if (!is_file($bundle) || is_link($bundle)) {
			return;
		}
		if (!class_exists("ZipArchive")) {
			$warnings[] = "bundle.zip present but the PHP zip extension is not available to extract it safely";
			return;
		}
		$run_real = realpath($run_dir);
		if ($run_real === false || !is_dir($run_real)) {
			return;
		}

		$zip = new ZipArchive();
		if ($zip->open($bundle) !== true) {
			$warnings[] = "bundle.zip is not a valid zip archive";
			return;
		}
		if ($zip->numFiles > 20000) {
			$zip->close();
			$warnings[] = "bundle.zip has too many entries";
			return;
		}

		$max_entry_size = 256 * 1024 * 1024;
		$max_total_size = 1024 * 1024 * 1024;
		$total_written = 0;
		$skipped = 0;

		for ($i = 0; $i < $zip->numFiles; $i++) {
			$name = $zip->getNameIndex($i);
			if (!is_string($name) || $name === "") {
				continue;
			}
			if (substr($name, -1) === "/") {
				continue;
			}

			$safe = share_validate_relative_path($name);
			if ($safe === null || $safe !== $name || strtolower($safe) === "bundle.zip" || share_is_blocked_upload_filename($safe)) {
				$skipped++;
				continue;
			}

			$stat = $zip->statIndex($i);
			$size = (is_array($stat) && isset($stat["size"])) ? (int)$stat["size"] : -1;
			if ($size < 0 || $size > $max_entry_size || $total_written + $size > $max_total_size) {
				$skipped++;
				continue;
			}

			$dest = $run_real . DIRECTORY_SEPARATOR . str_replace("/", DIRECTORY_SEPARATOR, $safe);
			$parent = dirname($dest);
			if (!is_dir($parent) && !@mkdir($parent, 0755, true)) {
				$skipped++;
				continue;
			}
			if (is_link($parent) || !share_path_is_within($parent, $run_real) || is_link($dest) || is_dir($dest)) {
				$skipped++;
				continue;
			}

			$stream = $zip->getStream($name);
			if (!$stream) {
				$skipped++;
				continue;
			}
			$out = @fopen($dest, "wb");
			if (!$out) {
				fclose($stream);
				$skipped++;
				continue;
			}

			$written = 0;
			$ok = true;
			while (!feof($stream)) {
				$chunk = fread($stream, 1 << 20);
				if ($chunk === false) {
					$ok = false;
					break;
				}
				$written += strlen($chunk);
				if ($written > $max_entry_size || $total_written + $written > $max_total_size) {
					$ok = false;
					break;
				}
				if (fwrite($out, $chunk) === false) {
					$ok = false;
					break;
				}
			}
			fclose($out);
			fclose($stream);

			if (!$ok) {
				@unlink($dest);
				$skipped++;
				continue;
			}
			$total_written += $written;
		}
		$zip->close();

		if ($skipped > 0) {
			$warnings[] = "Skipped $skipped unsafe or invalid bundle entr" . ($skipped === 1 ? "y" : "ies");
		}

		// The manifest+bundle protocol nests single-run logs under
		// `single_runs/<jobid>/<file>`.  The legacy share layout had them
		// flat in the run directory, which is what the rest of the GUI
		// (PHP regexes, get_log.php filename validation, log tab buttons)
		// still expects.  Hoist them so both layouts work.
		$single_runs = $run_real . DIRECTORY_SEPARATOR . 'single_runs';
		if (is_dir($single_runs) && !is_link($single_runs)) {
			try {
				$rii = new RecursiveIteratorIterator(
					new RecursiveDirectoryIterator($single_runs, FilesystemIterator::SKIP_DOTS),
					RecursiveIteratorIterator::CHILD_FIRST
				);
				foreach ($rii as $f) {
					if ($f->isLink()) {
						continue;
					}
					if (!$f->isFile()) {
						continue;
					}
					$dest = $run_real . DIRECTORY_SEPARATOR . $f->getFilename();
					if (!is_file($dest) && !is_link($dest)) {
						@rename($f->getPathname(), $dest);
					}
				}
				$rii2 = new RecursiveIteratorIterator(
					new RecursiveDirectoryIterator($single_runs, FilesystemIterator::SKIP_DOTS),
					RecursiveIteratorIterator::CHILD_FIRST
				);
				foreach ($rii2 as $f) {
					if ($f->isLink()) {
						@unlink($f->getPathname());
					} elseif ($f->isDir()) {
						@rmdir($f->getPathname());
					} else {
						@unlink($f->getPathname());
					}
				}
				@rmdir($single_runs);
			} catch (Throwable $e) {
				// Leave the tree in place if cleanup fails.
			}
		}

		@touch($run_real . "/.bundle_extracted");
	}
	/**
	 * Public hook: ensure that a share run-folder has its manifest bundle
	 * unpacked on disk.  Safe to call from any page; it's a no-op if
	 * `bundle.zip` isn't there or the files have already been extracted.
	 *
	 * Used as a fallback for shares that were uploaded while the server
	 * was missing the PHP `zip` extension (so `share_internal.php` couldn't
	 * unpack the bundle on receive).
	 */
	function ensure_share_bundle_extracted($run_folder) {
		if (!is_string($run_folder) || $run_folder === "") {
			return;
		}
		if (!is_dir($run_folder)) {
			return;
		}
		if (!is_file("$run_folder/bundle.zip")) {
			return;
		}
		// Already done?  The marker file is written by _extract_from_bundle_zip().
		if (is_file("$run_folder/.bundle_extracted")) {
			return;
		}
		// Sanity: if no expected file is present, assume we still need to extract.
		$expected = [
			"$run_folder/result_names.txt",
			"$run_folder/result_min_max.txt",
			"$run_folder/results.csv",
		];
		foreach ($expected as $f) {
			if (is_file($f)) {
				return;
			}
		}
		$warnings_dummy = [];
		_extract_from_bundle_zip($run_folder, $warnings_dummy);
	}

	function add_ui_url_from_file_to_overview($run_dir, $overview_html, $warnings) {
		$ui_url_txt = "$run_dir/ui_url.txt";
		if(is_file($ui_url_txt)) {
			$firstLine = fgets(fopen($ui_url_txt, 'r'));

			if (is_string($firstLine) && filter_var($firstLine, FILTER_VALIDATE_URL) && (strpos($firstLine, 'http://') === 0 || strpos($firstLine, 'https://') === 0)) {
				$safe_url = htmlspecialchars($firstLine, ENT_QUOTES, 'UTF-8');
				$overview_html .= "<a href=\"$safe_url\" target=\"_blank\" rel=\"noopener noreferrer\"><button type=\"button\"><img class='emoji_nav' src='emojis/memo.svg'>GUI page with all the settings of this job</button></a><br>";
			}
		} else {
			$warnings[] = "$ui_url_txt not found";
		}

		return [$overview_html, $warnings];
	}

	function add_constraints_to_overview ($run_dir, $overview_html, $warnings) {
		$constraints = "$run_dir/constraints.txt";
		if(file_exists($constraints) && filesize($constraints) && is_ascii_or_utf8($constraints)) {
			$constraints_table = ascii_table_to_html(remove_ansi_colors(my_htmlentities(file_get_contents($constraints))));
			if($constraints_table) {
				$constraints .= $constraints_table;

				$overview_html .= "<h2>Constraints</h2>";

				$overview_html .= $constraints_table;
			} else {
				$warnings[] = "Could not create \$constraints_table";
			}
		} else {
			if(!file_exists($constraints)) {
				$warnings[] = "$constraints not found";
			} else if(!filesize($constraints)) {
				$warnings[] = "$constraints is empty";
			} else if(!is_ascii_or_utf8($constraints)) {
				$warnings[] = "$constraints is not a ascii or utf8 file";
			}
		}

		return [$overview_html, $warnings];
	}

	function is_ascii_or_utf8($filepath) {
		if (!is_readable($filepath) || !is_file($filepath)) {
			return false;
		}

		$mtime = @filemtime($filepath);
		$size = @filesize($filepath);
		$inline_key = $filepath . "|" . (string)$mtime . "|" . (string)$size;

		if (isset($GLOBALS["ascii_or_utf8_cache"][$inline_key])) {
			return $GLOBALS["ascii_or_utf8_cache"][$inline_key];
		}

		$cache_key = null;

		if ($mtime !== false && $size !== false) {
			$cache_key = share_file_cache_key("utf8", $filepath, (string)$mtime . "|" . (string)$size);
			$cached = share_cache_read_serialized("utf8", $cache_key);

			if (
				is_array($cached) &&
				($cached["mtime"] ?? null) === $mtime &&
				($cached["size"] ?? null) === $size &&
				array_key_exists("valid", $cached)
			) {
				$GLOBALS["ascii_or_utf8_cache"][$inline_key] = (bool)$cached["valid"];
				return $GLOBALS["ascii_or_utf8_cache"][$inline_key];
			}
		}

		$content = file_get_contents($filepath);
		if ($content === false) {
			return false;
		}

		$valid = mb_check_encoding($content, 'UTF-8');

		$GLOBALS["ascii_or_utf8_cache"][$inline_key] = $valid;

		if ($cache_key !== null) {
			share_cache_write_serialized("utf8", $cache_key, [
				"mtime" => $mtime,
				"size" => $size,
				"valid" => $valid,
			]);
		}

		return $valid;
	}

	function add_experiment_overview_to_overview ($run_dir, $overview_html, $warnings) {
		$experiment_overview = "$run_dir/experiment_overview.txt";
		if(file_exists($experiment_overview) && filesize($experiment_overview) && is_ascii_or_utf8($experiment_overview)) {
			$experiment_overview_table = ascii_table_to_html(remove_ansi_colors(my_htmlentities(file_get_contents($experiment_overview))));
			if($experiment_overview_table) {
				$experiment_overview .= $experiment_overview_table;

				$overview_html .= $experiment_overview_table;
			} else {
				$warnings[] = "Could not create \$experiment_overview_table";
			}
		} else {
			if(!file_exists($experiment_overview)) {
				$warnings[] = "$experiment_overview not found";
			} else if(!filesize($experiment_overview)) {
				$warnings[] = "$experiment_overview is empty";
			} else if(!is_ascii_or_utf8($experiment_overview)) {
				$warnings[] = "$experiment_overview is not Ascii or UTF8";
			}
		}

		return [$overview_html, $warnings];
	}

	function add_best_results_to_overview ($run_dir, $overview_html, $warnings) {
		$best_results_txt = "$run_dir/best_result.txt";
		if(is_file($best_results_txt) && filesize($best_results_txt) && is_ascii_or_utf8($best_results_txt)) {
			$overview_html .= ascii_table_to_html(remove_ansi_colors(my_htmlentities(file_get_contents($best_results_txt))));
		} else {
			if(!is_file($best_results_txt)) {
				$warnings[] = "$best_results_txt not found";
			} else if (!filesize($best_results_txt)) {
				$warnings[] = "$best_results_txt is empty";
			} else if (!is_ascii_or_utf8($best_results_txt)) {
				$warnings[] = "$best_results_txt is not Ascii or UTF8";
			}
		}

		return [$overview_html, $warnings];
	}

	function add_formula_to_overview ($run_dir, $overview_html, $warnings) {
		$formula_tex = "$run_dir/formula_underbraces.txt";
		$formula_raw = "$run_dir/formula.txt";
		$formula_pretty = "$run_dir/formula_pretty.txt";

		if(!is_file($formula_tex) || !is_file($formula_raw)) {
			return [$overview_html, $warnings];
		}

		$latex = trim(file_get_contents($formula_tex));
		$raw = trim(file_get_contents($formula_raw));
		$pretty = is_file($formula_pretty) ? trim(file_get_contents($formula_pretty)) : "";

		if(!$latex || !$raw) {
			return [$overview_html, $warnings];
		}

		$safe_raw = my_htmlentities($raw);
		$safe_pretty = $pretty !== "" ? "<pre>" . my_htmlentities($pretty) . "</pre>" : "";

		$overview_html .= "<h2>Formula</h2>\n";
		$overview_html .= "<div class='formula_block'>";
		// MathJax renders this because the page already loads tex-mml-chtml.js.
		// Do NOT html-escape the LaTeX — MathJax needs raw backslashes.
		// Only escape HTML-special chars that would break the page structure.
		$mathjax_latex = str_replace(["<", ">", "&"], ["&lt;", "&gt;", "&amp;"], $latex);
		$mathjax_latex = preg_replace('/\\\\(?:href|url|style|class|cssId|html|htmlId|htmlStyle|htmlClass|require|includegraphics|unicode|def|edef|gdef|xdef|let|futurelet|csname|expandafter|catcode|input|include|write|read|openout|closeout)\b/i', '', $mathjax_latex);
		$overview_html .= "\\[" . $mathjax_latex . "\\]\n";
		$overview_html .= "</div>";
		$overview_html .= "<details><summary>Source</summary><pre>" . $safe_raw . "</pre></details>";
		if($safe_pretty) {
			$overview_html .= "<details><summary>ASCII rendering</summary>" . $safe_pretty . "</details>";
		}

		return [$overview_html, $warnings];
	}

	function add_parameters_to_overview ($run_dir, $overview_html, $warnings) {
		$parameters_txt_file = "$run_dir/parameters.txt";
		if(is_file($parameters_txt_file) && filesize($parameters_txt_file) && is_ascii_or_utf8($parameters_txt_file)) {
			$overview_html .= ascii_table_to_html(remove_ansi_colors(my_htmlentities(file_get_contents("$run_dir/parameters.txt"))));
		} else {
			if(!is_file($parameters_txt_file)) {
				$warnings[] = "$run_dir/parameters.txt not found";
			} else if (!filesize($parameters_txt_file)) {
				$warnings[] = "$run_dir/parameters.txt is empty";
			} else if (!is_ascii_or_utf8($parameters_txt_file)) {
				$warnings[] = "$run_dir/parameters.txt is not Ascii or utf8";
			}
		}

		return [$overview_html, $warnings];
	}

	function add_progressbar_to_overview($run_dir, $overview_html, $warnings) {
		$progressbar_file = "$run_dir/progressbar";
		if(file_exists($progressbar_file) && filesize($progressbar_file) && is_ascii_or_utf8($progressbar_file)) {
			$lastLine = trim(array_slice(file($progressbar_file), -1)[0]);

			$overview_html .= "<h2>Last progressbar status</h2>\n";
			$overview_html .= "<tt>".my_htmlentities(remove_ansi_colors($lastLine))."</tt>";
		} else {
			if(!is_file($progressbar_file)) {
				$warnings[] = "$progressbar_file not found";
			} else if(!filesize($progressbar_file)) {
				$warnings[] = "$progressbar_file is empty";
			} else if(!is_ascii_or_utf8($progressbar_file)) {
				$warnings[] = "$progressbar_file is not Ascii or UTF8";
			}
		}

		return [$overview_html, $warnings];
	}

	function add_result_names_table_to_overview ($result_names, $result_min_max, $overview_html, $warnings) {
		if(count($result_names)) {
			$result_names_table = '<h2>Result names and types</h2>'."\n";
			$result_names_table .= '<table>'."\n";
			$result_names_table .= '<tr><th>name</th><th>min/max</th></tr>'."\n";
			for ($i = 0; $i < count($result_names); $i++) {
				$min_or_max = "min";

				if(isset($result_min_max[$i])) {
					$min_or_max = $result_min_max[$i];
				}

				$result_names_table .= '<tr>'."\n";
				$result_names_table .= '<td>' . htmlspecialchars($result_names[$i]) . '</td>'."\n";
				$result_names_table .= '<td>' . htmlspecialchars($min_or_max) . '</td>'."\n";
				$result_names_table .= '</tr>'."\n";
			}
			$result_names_table .= '</table>'."\n";

			$overview_html .= $result_names_table;
		} else {
			$warnings[] = "No result-names could be found";
		}

		return [$overview_html, $warnings];
	}

	function add_overview_for_jobs_and_generation_stuff($run_dir, $overview_html, $warnings) {
		$results_csv_file = "$run_dir/results.csv";

		if (!is_ascii_or_utf8($results_csv_file)) {
			$warnings[] = "Is not Ascii or utf8: $results_csv_file";
			return [$overview_html, $warnings];
		}

		if (!file_exists($results_csv_file)) {
			$warnings[] = "Missing file: $results_csv_file";
			return [$overview_html, $warnings];
		}

		if (!filesize($results_csv_file)) {
			$warnings[] = "File is empty: $results_csv_file";
			return [$overview_html, $warnings];
		}

		if (!is_readable($results_csv_file)) {
			$warnings[] = "File not readable: $results_csv_file";
			return [$overview_html, $warnings];
		}

		$handle = fopen($results_csv_file, 'r');
		if ($handle === false) {
			$warnings[] = "Failed to open file: $results_csv_file";
			return [$overview_html, $warnings];
		}

		$delimiter = ",";
		$enclosure = "\"";
		$escape = "\\";

		$header = fgetcsv($handle, 0, $delimiter, $enclosure, $escape);
		if ($header === false) {
			fclose($handle);
			$warnings[] = "Missing header line in file: $results_csv_file";
			return [$overview_html, $warnings];
		}

		$index_generation = array_search('generation_node', $header);
		$index_status = array_search('trial_status', $header);

		if ($index_generation === false || $index_status === false) {
			fclose($handle);
			$warnings[] = "Required columns 'generation_node' or 'trial_status' not found in file: $results_csv_file";
			return [$overview_html, $warnings];
		}

		$summary = array();
		$all_statuses = array();

		while (($row = fgetcsv($handle, 0, $delimiter, $enclosure, $escape)) !== false) {
			if (!isset($row[$index_generation]) || !isset($row[$index_status])) {
				continue;
			}

			$gen = trim($row[$index_generation]);
			$status = strtoupper(trim($row[$index_status]));

			if ($gen === '') {
				$gen = 'UNKNOWN';
			}

			if (!isset($summary[$gen])) {
				$summary[$gen] = array('total' => 0);
			}

			if (!isset($summary[$gen][$status])) {
				$summary[$gen][$status] = 0;
				$all_statuses[$status] = true;
			}

			$summary[$gen]['total'] += 1;
			$summary[$gen][$status] += 1;
		}

		fclose($handle);

		$status_columns = array_keys($all_statuses);
		sort($status_columns, SORT_STRING | SORT_FLAG_CASE);

		$overview_html .= "<h2>Job Summary per Generation Node</h2>\n";
		$overview_html .= "<table border='1' cellpadding='5' cellspacing='0'>\n";
		$overview_html .= "<thead><tr><th>Generation Node</th><th>Total</th>";

		foreach ($status_columns as $status) {
			$overview_html .= "<th>" . htmlspecialchars($status) . "</th>";
		}

		$overview_html .= "</tr></thead>\n";
		$overview_html .= "<tbody>\n";

		foreach ($summary as $gen => $counts) {
			$overview_html .= "<tr>";
			$overview_html .= "<td>" . htmlspecialchars($gen) . "</td>";
			$overview_html .= "<td>" . htmlspecialchars((string)$counts['total']) . "</td>";

			foreach ($status_columns as $status) {
				$count = isset($counts[$status]) ? $counts[$status] : 0;
				$overview_html .= "<td>" . htmlspecialchars((string)$count) . "</td>";
			}

			$overview_html .= "</tr>\n";
		}

		$overview_html .= "</tbody></table>\n";

		return [$overview_html, $warnings];
	}

	function add_git_version_to_overview ($run_dir, $overview_html, $warnings) {
		$git_version_file = "$run_dir/git_version";
		if(file_exists($git_version_file) && filesize($git_version_file) && is_ascii_or_utf8($git_version_file)) {
			$lastLine = my_htmlentities(file_get_contents($git_version_file));

			$overview_html .= "<br>\n";
			$overview_html .= "<h2>Git-Version</h2>\n";
			$overview_html .= "<tt>".my_htmlentities($lastLine)."</tt>";
		} else {
			if(!is_file($git_version_file)) {
				$warnings[] = "$git_version_file not found";
			} else if (!filesize($git_version_file)) {
				$warnings[] = "$git_version_file empty";
			} else if (!is_ascii_or_utf8($git_version_file)) {
				$warnings[] = "$git_version_file is not Ascii or UTF8";
			}
		}

		return [$overview_html, $warnings];
	}

	function create_insights_cached($results_csv_file, $result_names, $result_min_max) {
		$mtime = @filemtime($results_csv_file);
		$size = @filesize($results_csv_file);
		$cache_key = null;

		if ($mtime !== false && $size !== false) {
			$extra = (string)$mtime . "|" . (string)$size . "|" . json_encode($result_names) . "|" . json_encode($result_min_max);
			$cache_key = share_file_cache_key("insights", $results_csv_file, $extra);
			$cached = share_cache_read_serialized("insights", $cache_key);

			if (
				is_array($cached) &&
				($cached["mtime"] ?? null) === $mtime &&
				($cached["size"] ?? null) === $size &&
				isset($cached["markdown"]) &&
				is_string($cached["markdown"])
			) {
				return $cached["markdown"];
			}
		}

		$markdown = create_insights($results_csv_file, $result_names, $result_min_max);

		if ($cache_key !== null) {
			share_cache_write_serialized("insights", $cache_key, [
				"mtime" => $mtime,
				"size" => $size,
				"markdown" => $markdown,
			]);
		}

		return $markdown;
	}

	function auto_optimizer_model_class($model) {
		$name = strtoupper(share_value_to_string($model));
		if(strpos($name, "BOTORCH") === 0 || in_array($name, ["BO_MIXED", "SAASBO"], true)) {
			return "BoTorch / Bayesian optimization";
		}
		if(in_array($name, ["OPTUNA_NSGAII", "OPTUNA_NSGAIII", "OPTUNA_MOTPE"], true)) {
			return "Optuna multi-objective";
		}
		if(strpos($name, "OPTUNA_") === 0) {
			return "Optuna";
		}
		if(in_array($name, ["TPE", "RANDOMFOREST"], true)) {
			return "Tree-based search / TPE";
		}
		if(in_array($name, ["FACTORIAL", "OPTUNA_GRID", "OPTUNA_BRUTEFORCE"], true)) {
			return "Grid / exhaustive search";
		}
		if(in_array($name, ["SOBOL", "UNIFORM", "OPTUNA_RANDOM", "OPTUNA_QMC"], true)) {
			return "Random / quasi-random search";
		}
		return "OmniOpt model";
	}

	function add_auto_optimizer_tab($tabs, $warnings, $run_dir) {
		$file = "$run_dir/auto_optimizer_meta.json";
		if(!is_file($file)) {
			return [$tabs, $warnings];
		}
		if(!filesize($file)) {
			$warnings[] = "$file is empty";
			return [$tabs, $warnings];
		}
		if(filesize($file) > 8 * 1024 * 1024 || !is_ascii_or_utf8($file)) {
			$warnings[] = "$file cannot be read safely";
			return [$tabs, $warnings];
		}
		$raw = file_get_contents($file);
		$meta = json_decode((string)$raw, true);
		if(!is_array($meta)) {
			$warnings[] = "$file is not valid JSON";
			return [$tabs, $warnings];
		}
		$suspected = share_value_to_string($meta["suspected_data_type"] ?? ($meta["top_group"] ?? "unknown"));
		$why = share_value_to_string($meta["why_selected"] ?? "");
		if($why === "" && isset($meta["explanation"]) && is_array($meta["explanation"])) {
			$why = implode(" ", array_map("share_value_to_string", $meta["explanation"]));
		}
		$labels = isset($meta["labels"]) && is_array($meta["labels"]) ? implode(", ", array_map("share_value_to_string", $meta["labels"])) : "";
		$selected_model = share_value_to_string($meta["selected_model"] ?? "");
		$selected_model_class = share_value_to_string($meta["selected_model_class"] ?? "");
		$selected_model_description = share_value_to_string($meta["selected_model_description"] ?? "");
		$previous_model = share_value_to_string($meta["previous_model"] ?? "");
		$previous_model_class = share_value_to_string($meta["previous_model_class"] ?? "");
		$changed_model = !empty($meta["changed_model"]) ? "yes" : "no";
		$batch_index = share_value_to_string($meta["batch_index"] ?? "");
		$top_group = share_value_to_string($meta["top_group"] ?? "");
		$site = share_value_to_string($meta["site_signature"] ?? "");
		$n_observations = share_value_to_string($meta["n_observations"] ?? "");
		$groups = $meta["groups"] ?? array();
		$metrics = $meta["metrics"] ?? array();
		$recommendations = $meta["recommendations"] ?? array();
		$history = $meta["decision_history"] ?? array();
		$learning = $meta["learning"] ?? array();
		$html = "<h2>AUTO optimizer decision</h2>";
		$html .= "<p><strong>Suspected data type:</strong> " . my_htmlentities($suspected) . "</p>";
		$html .= "<p><strong>Top problem group:</strong> " . my_htmlentities($top_group) . "</p>";
		$html .= "<p><strong>Labels:</strong> " . my_htmlentities($labels) . "</p>";
		$html .= "<p><strong>Selected model:</strong> " . my_htmlentities($selected_model) . "</p>";
		if($selected_model_class !== "") {
			$html .= "<p><strong>Selected model class:</strong> " . my_htmlentities($selected_model_class) . "</p>";
		}
		if($selected_model_description !== "") {
			$html .= "<p><strong>What this class does:</strong> " . my_htmlentities($selected_model_description) . "</p>";
		}
		if($previous_model !== "") {
			$html .= "<p><strong>Previous model:</strong> " . my_htmlentities($previous_model);
			if($previous_model_class !== "") {
				$html .= " (" . my_htmlentities($previous_model_class) . ")";
			}
			$html .= "</p>";
		}
		$html .= "<p><strong>Model changed in this decision:</strong> " . my_htmlentities($changed_model) . "</p>";
		if($batch_index !== "") {
			$html .= "<p><strong>Decision batch:</strong> " . my_htmlentities($batch_index) . "</p>";
		}
		$html .= "<p><strong>Observations used:</strong> " . my_htmlentities($n_observations) . "</p>";
		$html .= "<p><strong>Why this was chosen:</strong> " . my_htmlentities($why) . "</p>";
		if($site !== "") {
			$html .= "<p><strong>Measurement site:</strong> <code>" . my_htmlentities($site) . "</code></p>";
		}
		if(is_array($learning) && !empty($learning)) {
			$learning_name = share_value_to_string($learning["meta_run_name"] ?? "");
			$learning_id = share_value_to_string($learning["meta_run_id"] ?? "");
			if($learning_name !== "" || $learning_id !== "") {
				$html .= "<p><strong>Measured AUTO knowledge:</strong> " . my_htmlentities($learning_name !== "" ? $learning_name : $learning_id);
				$html .= " <code>" . my_htmlentities($learning_id) . "</code></p>";
			}
		}
		if(is_array($recommendations) && count($recommendations)) {
			$html .= "<h3>Model ranking used for the decision</h3>";
			$html .= "<table><thead><tr><th>Rank</th><th>Model</th><th>Class</th><th>Score</th><th>Reason</th></tr></thead><tbody>";
			foreach(array_values($recommendations) as $index => $entry) {
				if(!is_array($entry)) {
					continue;
				}
				$entry_model = share_value_to_string($entry["model"] ?? "");
				$entry_reasons = isset($entry["reasons"]) && is_array($entry["reasons"]) ? implode("; ", array_map("share_value_to_string", $entry["reasons"])) : "";
				$html .= "<tr><td>" . my_htmlentities(share_value_to_string($index + 1)) . "</td>";
				$html .= "<td>" . my_htmlentities($entry_model) . "</td>";
				$html .= "<td>" . my_htmlentities(auto_optimizer_model_class($entry_model)) . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($entry["score"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities($entry_reasons) . "</td></tr>";
			}
			$html .= "</tbody></table>";
		}
		if(is_array($metrics) && count($metrics)) {
			$html .= "<h3>Measurements behind the decision</h3><pre>";
			$html .= my_htmlentities(json_encode($metrics, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES));
			$html .= "</pre>";
		}
		if(isset($meta["explanation"]) && is_array($meta["explanation"]) && count($meta["explanation"])) {
			$html .= "<h3>Explanation steps</h3><ul>";
			foreach($meta["explanation"] as $step) {
				$html .= "<li>" . my_htmlentities(share_value_to_string($step)) . "</li>";
			}
			$html .= "</ul>";
		}
		if(is_array($history) && count($history)) {
			$html .= "<h3>Decision history</h3>";
			$html .= "<table><thead><tr><th>Batch</th><th>Changed</th><th>Previous</th><th>Selected</th><th>Class</th><th>Top group</th><th>Trials</th><th>Why</th></tr></thead><tbody>";
			foreach($history as $step) {
				if(!is_array($step)) {
					continue;
				}
				$step_why = isset($step["explanation"]) && is_array($step["explanation"]) ? implode(" ", array_slice(array_map("share_value_to_string", $step["explanation"]), 0, 2)) : "";
				$html .= "<tr><td>" . my_htmlentities(share_value_to_string($step["batch_index"] ?? "")) . "</td>";
				$html .= "<td>" . (!empty($step["changed_model"]) ? "yes" : "no") . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($step["previous_model"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($step["selected_model"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($step["selected_model_class"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($step["top_group"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($step["n_observations"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities($step_why) . "</td></tr>";
			}
			$html .= "</tbody></table>";
		}
		if(is_array($groups) && count($groups)) {
			$html .= "<h3>Measured group scores</h3><pre>";
			$html .= my_htmlentities(json_encode($groups, JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES));
			$html .= "</pre>";
		}
		$svg_icon = get_icon_html("insights.svg");
		$tabs["{$svg_icon}AUTO"] = [
			'id' => 'tab_auto_optimizer',
			'content' => $html
		];
		return [$tabs, $warnings];
	}

	function meta_optimizer_number($value) {
		if($value === null || $value === "") {
			return "";
		}
		if(!is_int($value) && !is_float($value) && !(is_string($value) && is_numeric($value))) {
			return share_value_to_string($value);
		}
		return rtrim(rtrim(number_format((float)$value, 6, ".", ""), "0"), ".");
	}

	function meta_optimizer_read_json_file($file, $warnings) {
		if(!is_file($file)) {
			return null;
		}
		if(!filesize($file)) {
			$warnings[] = "$file is empty";
			return null;
		}
		if(filesize($file) > 8 * 1024 * 1024 || !is_ascii_or_utf8($file)) {
			$warnings[] = "$file cannot be read safely";
			return null;
		}
		$raw = file_get_contents($file);
		$data = json_decode((string)$raw, true);
		if(!is_array($data)) {
			$warnings[] = "$file is not valid JSON";
			return null;
		}
		return $data;
	}

	function add_meta_optimizer_tab($tabs, $warnings, $run_dir) {
		$meta = meta_optimizer_read_json_file("$run_dir/meta_optimizer_meta.json", $warnings);
		$summary = meta_optimizer_read_json_file("$run_dir/meta_job_summary.json", $warnings);
		$trials = [];
		if(is_array($meta) && isset($meta["trials"]) && is_array($meta["trials"])) {
			$trials = $meta["trials"];
		} else {
			$trial_dir = "$run_dir/meta_trials";
			if(is_dir($trial_dir)) {
				$trial_files = glob("$trial_dir/trial_*.json");
				if(is_array($trial_files)) {
					foreach(array_slice($trial_files, 0, 2000) as $trial_file) {
						$trial = meta_optimizer_read_json_file($trial_file, $warnings);
						if(is_array($trial) && ($trial["kind"] ?? "") === "omniopt_meta_optimizer_trial") {
							$trials[] = $trial;
						}
					}
				}
			}
		}
		$csv_file = "$run_dir/meta_trials.csv";
		$has_csv = is_file($csv_file) && filesize($csv_file) > 0;
		if(!is_array($meta) && !is_array($summary) && !count($trials) && !$has_csv) {
			return [$tabs, $warnings];
		}

		$name = share_value_to_string($meta["name"] ?? ($summary["name"] ?? "meta job"));
		$mode = share_value_to_string($meta["mode"] ?? ($summary["mode"] ?? ""));
		$seeds = $meta["seeds"] ?? ($summary["seeds"] ?? []);
		if(is_array($seeds)) {
			$seeds = implode(", ", array_map("share_value_to_string", $seeds));
		}
		$best = $meta["best"] ?? ($summary["best"] ?? null);
		$best_trial = $meta["best_trial"] ?? null;
		$html = "<h2>Meta optimizer</h2>";
		$html .= "<p>This is a normal OmniOpt run. Its trials tune OmniOpt parameters for an inner job; the normal result tabs remain available.</p>";
		$html .= "<p><strong>Meta-job:</strong> " . my_htmlentities($name) . "</p>";
		if($mode !== "") {
			$html .= "<p><strong>Outer run mode:</strong> " . my_htmlentities($mode) . "</p>";
		}
		if($seeds !== "") {
			$html .= "<p><strong>Seeds:</strong> " . my_htmlentities($seeds) . "</p>";
		}
		if(is_array($best)) {
			$html .= "<p><strong>Best outer score:</strong> " . my_htmlentities(meta_optimizer_number($best["best_score"] ?? null));
			$html .= " (seed " . my_htmlentities(share_value_to_string($best["seed"] ?? "")) . ")</p>";
			if(!empty($best["run_folder"])) {
				$html .= "<p><strong>Best seed run:</strong> <code>" . my_htmlentities(share_value_to_string($best["run_folder"])) . "</code></p>";
			}
		}
		if(is_array($best_trial)) {
			$metrics = isset($best_trial["inner_metrics"]) && is_array($best_trial["inner_metrics"]) ? $best_trial["inner_metrics"] : [];
			$best_values = isset($metrics["best"]) && is_array($metrics["best"]) ? $metrics["best"] : [];
			$html .= "<h3>Best inner trial</h3>";
			$html .= "<p><strong>Score:</strong> " . my_htmlentities(meta_optimizer_number($best_trial["score"] ?? null));
			$html .= " &nbsp; <strong>Status:</strong> " . my_htmlentities(share_value_to_string($best_trial["inner_status"] ?? ""));
			$html .= " &nbsp; <strong>Completed inner trials:</strong> " . my_htmlentities(share_value_to_string($metrics["completed"] ?? ""));
			$html .= "</p>";
			$params = isset($best_trial["parameters"]) && is_array($best_trial["parameters"]) ? $best_trial["parameters"] : [];
			if(count($params)) {
				$html .= "<p><strong>Tuned parameters:</strong> <code>";
				$parts = [];
				foreach($params as $key => $value) {
					$parts[] = share_value_to_string($key) . "=" . share_value_to_string($value);
				}
				$html .= my_htmlentities(implode(", ", $parts)) . "</code></p>";
			}
			if(count($best_values)) {
				$html .= "<p><strong>Inner best results:</strong> <code>";
				$parts = [];
				foreach($best_values as $key => $value) {
					$parts[] = share_value_to_string($key) . "=" . meta_optimizer_number($value);
				}
				$html .= my_htmlentities(implode(", ", $parts)) . "</code></p>";
			}
			if(!empty($best_trial["inner_run_folder"])) {
				$html .= "<p><strong>Inner run folder:</strong> <code>" . my_htmlentities(share_value_to_string($best_trial["inner_run_folder"])) . "</code></p>";
			}
		}
		if(is_array($summary) && isset($summary["runs"]) && is_array($summary["runs"]) && count($summary["runs"])) {
			$html .= "<h3>Outer seeds</h3><table><thead><tr><th>Seed</th><th>Score</th><th>Completed</th><th>Exit</th><th>Run folder</th></tr></thead><tbody>";
			foreach($summary["runs"] as $run) {
				if(!is_array($run)) {
					continue;
				}
				$html .= "<tr><td>" . my_htmlentities(share_value_to_string($run["seed"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities(meta_optimizer_number($run["best_score"] ?? null)) . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($run["completed_trials"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($run["exit_code"] ?? "")) . "</td>";
				$html .= "<td><code>" . my_htmlentities(share_value_to_string($run["run_folder"] ?? "")) . "</code></td></tr>";
			}
			$html .= "</tbody></table>";
		}
		if(count($trials)) {
			usort($trials, function($a, $b) {
				$left = is_array($a) && is_numeric($a["score"] ?? null) ? (float)$a["score"] : 1.0e308;
				$right = is_array($b) && is_numeric($b["score"] ?? null) ? (float)$b["score"] : 1.0e308;
				return $left <=> $right;
			});
			$parameter_names = [];
			$result_names = [];
			foreach($trials as $trial) {
				if(!is_array($trial)) {
					continue;
				}
				if(isset($trial["parameters"]) && is_array($trial["parameters"])) {
					foreach(array_keys($trial["parameters"]) as $key) {
						if(!in_array($key, $parameter_names, true)) {
							$parameter_names[] = $key;
						}
					}
				}
				$metrics = $trial["inner_metrics"] ?? null;
				if(is_array($metrics) && isset($metrics["best"]) && is_array($metrics["best"])) {
					foreach(array_keys($metrics["best"]) as $key) {
						if(!in_array($key, $result_names, true)) {
							$result_names[] = $key;
						}
					}
				}
			}
			$html .= "<h3>Meta trials</h3><table><thead><tr><th>#</th><th>Score</th><th>Status</th><th>Completed</th><th>Runtime</th>";
			foreach($parameter_names as $parameter_name) {
				$html .= "<th>" . my_htmlentities(share_value_to_string($parameter_name)) . "</th>";
			}
			foreach($result_names as $result_name) {
				$html .= "<th>Inner " . my_htmlentities(share_value_to_string($result_name)) . "</th>";
			}
			$html .= "<th>Inner run</th></tr></thead><tbody>";
			$shown = 0;
			foreach($trials as $trial) {
				if(!is_array($trial) || $shown >= 1000) {
					break;
				}
				$shown++;
				$metrics = isset($trial["inner_metrics"]) && is_array($trial["inner_metrics"]) ? $trial["inner_metrics"] : [];
				$best_values = isset($metrics["best"]) && is_array($metrics["best"]) ? $metrics["best"] : [];
				$params = isset($trial["parameters"]) && is_array($trial["parameters"]) ? $trial["parameters"] : [];
				$html .= "<tr><td>" . my_htmlentities(share_value_to_string($shown)) . "</td>";
				$html .= "<td>" . my_htmlentities(meta_optimizer_number($trial["score"] ?? null)) . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($trial["inner_status"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities(share_value_to_string($metrics["completed"] ?? "")) . "</td>";
				$html .= "<td>" . my_htmlentities(meta_optimizer_number($metrics["median_runtime"] ?? null)) . "</td>";
				foreach($parameter_names as $parameter_name) {
					$html .= "<td>" . my_htmlentities(share_value_to_string($params[$parameter_name] ?? "")) . "</td>";
				}
				foreach($result_names as $result_name) {
					$html .= "<td>" . my_htmlentities(meta_optimizer_number($best_values[$result_name] ?? null)) . "</td>";
				}
				$html .= "<td><code>" . my_htmlentities(share_value_to_string($trial["inner_run_folder"] ?? "")) . "</code></td></tr>";
			}
			$html .= "</tbody></table>";
			if(count($trials) > $shown) {
				$html .= "<p>Only the first $shown sorted trials are shown here; the Meta trials tab contains the full CSV.</p>";
			}
		}
		$svg_icon = get_icon_html("insights.svg");
		$tabs["{$svg_icon}Meta optimizer"] = [
			'id' => 'tab_meta_optimizer',
			'content' => $html
		];
		if($has_csv) {
			[$tabs, $warnings] = add_simple_csv_tab_from_file($tabs, $warnings, $csv_file, "Meta trials", "tab_meta_trials");
		}
		return [$tabs, $warnings];
	}

	function add_insights_from_file($tabs, $warnings, $run_dir, $result_names, $result_min_max) {
		$results_csv_file = "$run_dir/results.csv";

		if(is_file($results_csv_file) && filesize($results_csv_file)) {
			$status_data = get_status_for_results_csv($results_csv_file);

			if($status_data["total"]) {
				$natural_language_markdown = nl2br(create_insights_cached($results_csv_file, $result_names, $result_min_max));
				$svg_icon = get_icon_html("insights.svg");

				$html = convert_markdown_to_html($natural_language_markdown);

				$tabs["{$svg_icon}Stats"] = [
					'id' => 'tab_insights',
					'content' => $html,
					"onclick" => "initializeResultParameterVisualizations()"
				];


			} else {
				$warnings[] = "No evaluations detected";
			}
		} else {
			if(!is_file($results_csv_file)) {
				$warnings[] = "$results_csv_file not found";
			} else if (!filesize($results_csv_file)) {
				$warnings[] = "$results_csv_file is empty";
			}
		}

		return [$tabs, $warnings];
	}

	function add_overview_table_to_overview_and_get_status_data ($run_dir, $status_data, $overview_html, $warnings) {
		$results_csv_file = "$run_dir/results.csv";

		if(is_file($results_csv_file) && filesize($results_csv_file) && is_ascii_or_utf8($results_csv_file)) {
			$status_data = get_status_for_results_csv($results_csv_file);

			if($status_data["total"]) {
				$overview_table = '<h2>Number of evaluations</h2>'."\n";
				$overview_table .= '<table>'."\n";
				$overview_table .= '<tbody>'."\n";
				$overview_table .= '<tr>'."\n";

				foreach ($status_data as $key => $value) {
					$capitalizedKey = ucfirst($key);
					$overview_table .= '<th>' . $capitalizedKey . '</th>'."\n";
				}
				$overview_table .= '</tr>'."\n";

				$overview_table .= '<tr>'."\n";

				foreach ($status_data as $value) {
					$overview_table .= '<td>' . $value . '</td>'."\n";
				}
				$overview_table .= '</tr>'."\n";

				$overview_table .= '</tbody>'."\n";
				$overview_table .= '</table>'."\n";

				$overview_html .= "$overview_table";
			} else {
				$warnings[] = "No evaluations detected";
			}
		} else {
			if(!is_file($results_csv_file)) {
				$warnings[] = "$results_csv_file not found";
			} else if (!filesize($results_csv_file)) {
				$warnings[] = "$results_csv_file is empty";
			} else if (!is_ascii_or_utf8($results_csv_file)) {
				$warnings[] = "$results_csv_file is not Ascii or UTF8";
			}
		}

		return [$overview_html, $warnings, $status_data];
	}

	function add_overview_tab($tabs, $warnings, $run_dir, $status_data, $result_names, $result_min_max) {
		$overview_html = "";

		[$overview_html, $warnings] = add_ui_url_from_file_to_overview($run_dir, $overview_html, $warnings);
		[$overview_html, $warnings] = add_experiment_overview_to_overview($run_dir, $overview_html, $warnings);
		[$overview_html, $warnings] = add_best_results_to_overview($run_dir, $overview_html, $warnings);
		[$overview_html, $warnings] = add_overview_for_jobs_and_generation_stuff($run_dir, $overview_html, $warnings);
		[$overview_html, $warnings] = add_formula_to_overview($run_dir, $overview_html, $warnings);
		[$overview_html, $warnings] = add_parameters_to_overview($run_dir, $overview_html, $warnings);
		[$overview_html, $warnings] = add_constraints_to_overview($run_dir, $overview_html, $warnings);
		[$overview_html, $warnings, $status_data] = add_overview_table_to_overview_and_get_status_data($run_dir, $status_data, $overview_html, $warnings);
		[$overview_html, $warnings] = add_result_names_table_to_overview($result_names, $result_min_max, $overview_html, $warnings);
		[$overview_html, $warnings] = add_progressbar_to_overview($run_dir, $overview_html, $warnings);
		[$overview_html, $warnings] = add_git_version_to_overview($run_dir, $overview_html, $warnings);

		if($overview_html != "") {
			$svg_icon = get_icon_html("overview.svg");

			$tabs["{$svg_icon}Overview"] = [
				'id' => 'tab_overview',
				'content' => $overview_html
			];
		} else {
			$warnings[] = "\$overview_html was empty";
		}

		return [$tabs, $warnings, $status_data];
	}

	function find_gpu_usage_files($run_dir) {
		if (!is_dir($run_dir)) {
			error_log("Error: Directory '$run_dir' does not exist or is not accessible.");
			return [];
		}

		$pattern = $run_dir . DIRECTORY_SEPARATOR . 'gpu_usage__*.csv';
		$files = glob($pattern);

		if ($files === false) {
			return [];
		}

		return $files;
	}

	function parse_gpu_usage_files($files) {
		$gpu_usage_data = [];

		$headers = [
			"timestamp", "name", "pci.bus_id", "driver_version", "pstate",
			"pcie.link.gen.max", "pcie.link.gen.current", "temperature.gpu",
			"utilization.gpu", "utilization.memory", "memory.total",
			"memory.free", "memory.used"
		];

		$keep_cols = ['timestamp', 'utilization.gpu', 'temperature.gpu'];

		$headerIndexes = [];
		foreach ($headers as $idx => $colName) {
			if (in_array($colName, $keep_cols)) {
				$headerIndexes[$colName] = $idx;
			}
		}

		foreach ($files as $file) {
			$basename = basename($file);
			if (is_file($file) && is_ascii_or_utf8($file) && preg_match('/gpu_usage__i(\d+)\.csv/', $basename, $matches)) {
				$index = $matches[1];
				$gpu_usage_data[$index] = [];

				$handle = fopen($file, "r");
				if ($handle !== false) {
					while (($data = fgetcsv($handle, 0, ",", '"', "\\")) !== false) {
						if (count($data) !== count($headers)) {
							continue;
						}

						$timestampRaw = trim($data[$headerIndexes['timestamp']]);
						$utilGpuRaw = str_replace('%', '', trim($data[$headerIndexes['utilization.gpu']]));
						$tempGpuRaw = str_replace('MiB', '', trim($data[$headerIndexes['temperature.gpu']]));

						$ts = strtotime($timestampRaw);
						if ($ts === false) {
							continue;
						}

						$utilGpu = intval($utilGpuRaw);
						$tempGpu = intval($tempGpuRaw);

						$gpu_usage_data[$index][] = [$ts, $utilGpu, $tempGpu];
					}
					fclose($handle);
				} else {
					error_log("Error: Could not open file '$file'.");
				}
			}
		}

		return $gpu_usage_data;
	}

	function has_non_empty_folder($dir) {
		if (!is_dir($dir)) {
			return false;
		}

		$files = new RecursiveIteratorIterator(new RecursiveDirectoryIterator($dir), RecursiveIteratorIterator::LEAVES_ONLY);

		foreach ($files as $file) {
			if ($file->isLink()) {
				continue;
			}
			if (!$file->isDir()) {
				return true;
			}
		}

		return false;
	}

	function get_icon_html ($name) {
		return "<img class='invert_icon' src='i/$name' style='height: 1em' />&nbsp;";
	}

	function check_and_filter_tabs($re, $tabs, $warnings) {
		if (!is_string($re) || strlen($re) > 200 || !preg_match('/^[()a-zA-Z0-9|\s]+$/', $re)) {
			dier('Wrong Regex format: Only a-z, A-Z, space, parentheses, and | allowed (max. 200 characters)');
		}

		$pattern = '/' . $re . '/i';
		if (@preg_match($pattern, '') === false) {
			dier('Invalid Regex format');
		}

		foreach ($tabs as $key => $value) {
			if (@preg_match($pattern, $key)) {
				$warnings[] = "Filtered out Tab '$key'";
				unset($tabs[$key]);
			}
		}

		return [$tabs, $warnings];
	}

	function get_latest_recursive_modification_time($folderPath) {
		if (isset($GLOBALS["recursiveModificationCache"][$folderPath])) {
			return $GLOBALS["recursiveModificationCache"][$folderPath];
		}
		$latestTime = 0;

		$iterator = new RecursiveIteratorIterator(
			new RecursiveDirectoryIterator($folderPath, FilesystemIterator::SKIP_DOTS),
			RecursiveIteratorIterator::SELF_FIRST
		);

		foreach ($iterator as $item) {
			$modTime = $item->getMTime();
			if ($modTime > $latestTime) {
				$latestTime = $modTime;
			}
		}

		if ($latestTime === 0 && is_dir($folderPath)) {
			$latestTime = filemtime($folderPath);
		}

		$GLOBALS["recursiveModificationCache"][$folderPath] = $latestTime;
		return $latestTime;
	}

	function sort_folders_by_modification_time($basePath, &$folders) {
		usort($folders, function($a, $b) use ($basePath) {
			$timeA = get_latest_recursive_modification_time("$basePath/$a");
			$timeB = get_latest_recursive_modification_time("$basePath/$b");
			return $timeB <=> $timeA;
		});
	}

	function get_valid_folders($path) {
		$folders = [];
		if (!is_dir($path)) return $folders;

		$dir = opendir($path);
		while (($entry = readdir($dir)) !== false) {
			if ($entry === '.' || $entry === '..') continue;
			$full = $path . '/' . $entry;
			if (!is_link($full) && is_dir($full) && preg_match('/^[a-zA-Z0-9-_]+$/', $entry)) {
				$folders[] = $entry;
			}
		}
		closedir($dir);
		return $folders;
	}

	function generate_folder_tree_view($basePath) {
		if (!is_dir($basePath)) {
			echo "Base path does not exist.";
			return;
		}

		$currentUser = $_GET['user_id'] ?? null;
		$currentExp  = $_GET['experiment_name'] ?? null;
		$currentRun  = $_GET['run_nr'] ?? null;

		echo '<ul class="tree-view">';

		$users = get_valid_folders($basePath);
		sort_folders_by_modification_time($basePath, $users);

		foreach ($users as $user) {
			$userPath = "$basePath/$user";
			$experiments = get_valid_folders($userPath);
			sort_folders_by_modification_time($userPath, $experiments);

			$hasValidRun = false;
			foreach ($experiments as $experiment) {
				$experimentPath = "$userPath/$experiment";
				$runs = get_valid_folders($experimentPath);
				sort_folders_by_modification_time($experimentPath, $runs);

				foreach ($runs as $run) {
					$runPath = "$experimentPath/$run";
					if (has_non_empty_folder($runPath)) {
						$hasValidRun = true;
						break 2;
					}
				}
			}

			if (!$hasValidRun) continue;

			$userIsOpen = ($currentUser === $user);
			$userLink = htmlspecialchars("share?user_id=$user");
			echo '<li><details' . ($userIsOpen ? ' open' : '') . '><summary><a href="' . $userLink . '">' . htmlspecialchars($user) . '</a></summary><ul>';

			foreach ($experiments as $experiment) {
				$experimentPath = "$userPath/$experiment";
				$runs = get_valid_folders($experimentPath);
				sort_folders_by_modification_time($experimentPath, $runs);

				$validRunItems = [];

				foreach ($runs as $run) {
					$runPath = "$experimentPath/$run";

					if (!has_non_empty_folder($runPath)) continue;

					$timestamp = get_latest_modification_time($runPath);
					$lastModified = date("F d Y H:i:s", $timestamp);
					$timeSince = time_since($timestamp);
					$bracket_string = "$lastModified | $timeSince";

					$res_csv = "$runPath/results.csv";
					$show = 1;

					if (file_exists($res_csv)) {
						$analyzed = analyze_results_csv($res_csv);
						if ($analyzed) {
							$bracket_string .= " | $analyzed";
						}
					} else {
						$counted_subfolders = count_subfolders_or_files($runPath);
						if ($counted_subfolders > 0) {
							$bracket_string .= " | $counted_subfolders " . ($counted_subfolders === 1 ? "subfolder" : "subfolders");
						} else {
							$show = 0;
						}
					}

					if ($show) {
						$href = htmlspecialchars("share?user_id=$user&experiment_name=$experiment&run_nr=$run");
						$validRunItems[] = '<li><a href="' . $href . '">' . htmlspecialchars($run) . ' (' . htmlspecialchars($bracket_string) . ')</a></li>';
					}
				}

				if (count($validRunItems) > 0) {
					$experimentIsOpen = ($currentUser === $user && $currentExp === $experiment);
					$expLink = htmlspecialchars("share?user_id=$user&experiment_name=$experiment");
					echo '<li><details' . ($experimentIsOpen ? ' open' : '') . '><summary><a href="' . $expLink . '">' . htmlspecialchars($experiment) . '</a></summary><ul>';
					echo implode('', $validRunItems);
					echo '</ul></details></li>';
				}
			}

			echo '</ul></details></li>';
		}

		echo '</ul>';
	}

	function my_htmlentities ($str) {
		return htmlentities(share_value_to_string($str), ENT_QUOTES, 'utf-8');
	}

	function getRunProgramFromFile($file) {
		if (!is_string($file) || strlen(trim($file)) === 0) {
			error_log_if_wanted("getRunProgramFromFile: Invalid file name provided.");
			return "";
		}

		if (!file_exists($file)) {
			return "";
		}

		$content = file_get_contents($file);
		if ($content === false) {
			error_log("getRunProgramFromFile: Failed to read file '$file'.");
			return "";
		}

		// Remove ANSI color codes
		$clean = preg_replace('/\x1b\[[0-9;]*[A-Za-z]/', '', $content);
		if ($clean === null) {
			error_log("getRunProgramFromFile: Error removing ANSI color codes.");
			return "";
		}

		// Regex: match Run-Program line and capture everything inside the first pair of quotes
		// after Run-Program: (allowing arbitrary text like echo before the quotes)
		$pattern = '/Run-Program:\s*(?:".*?"|(.*))/i';
		if (preg_match($pattern, $clean, $matches)) {
			$result = trim($matches[1]);
			if ($result !== "") {
				return $result;
			} else {
				error_log_if_wanted("getRunProgramFromFile: Found Run-Program line, but command is empty.");
				return "";
			}
		}

		error_log_if_wanted("getRunProgramFromFile: No Run-Program line found in '$file'.");
		return "";
	}

	function getJobIdFromFile($file) {
		if (!is_string($file) || strlen(trim($file)) === 0) {
			error_log_if_wanted("getJobIdFromFile: Invalid file name provided.");
			return "";
		}

		if (!file_exists($file)) {
			return "";
		}

		$content = file_get_contents($file);
		if ($content === false) {
			error_log("getJobIdFromFile: Failed to read file '$file'.");
			return "";
		}

		// Remove ANSI color codes (e.g., \033[31m)
		$clean = preg_replace('/\x1b\[[0-9;]*[A-Za-z]/', '', $content);
		if ($clean === null) {
			error_log("getJobIdFromFile: Error removing ANSI color codes.");
			return "";
		}

		// Regex to extract numeric job ID only
		$pattern = '/scancel\s+["\']?(\d+)["\']?/i';
		if (preg_match($pattern, $clean, $matches)) {
			$jobId = trim($matches[1]);
			if ($jobId !== "" && ctype_digit($jobId)) {
				return $jobId; // Only return if it's numeric
			} else {
				error_log("getJobIdFromFile: Found non-numeric job ID.");
				return "";
			}
		}

		return "";
	}

	function add_arm_distribution_tab($tabs, $warnings, $run_dir) {
		$arm_evals_file = "$run_dir/arm_evals_results.csv";

		if (!is_file($arm_evals_file)) {
			$warnings[] = "$arm_evals_file does not exist";
			return [$tabs, $warnings];
		}

		if (!filesize($arm_evals_file)) {
			$warnings[] = "$arm_evals_file is empty";
			return [$tabs, $warnings];
		}

		if (!is_ascii_or_utf8($arm_evals_file)) {
			$warnings[] = "$arm_evals_file is not ASCII or UTF-8";
			return [$tabs, $warnings];
		}

		$csv_contents = get_csv_data_as_array($arm_evals_file);

		if (count($csv_contents) < 2) {
			$warnings[] = "$arm_evals_file has no data rows";
			return [$tabs, $warnings];
		}

		$arm_headers = $csv_contents[0];
		$arm_data = $csv_contents;
		array_shift($arm_data);

		$GLOBALS["json_data"]["arm_evals_headers_json"] = $arm_headers;
		$GLOBALS["json_data"]["arm_evals_csv_json"]     = $arm_data;

		$html  = '<div class="invert_in_dark_mode" id="plotArmDistribution"></div>';

		$svg_icon = get_icon_html("distribution.svg");

		$tabs["{$svg_icon}Arm-Distribution"] = [
			'id'      => 'tab_arm_distribution',
			'content' => $html,
			'onclick' => 'plotArmDistribution();'
		];

		return [$tabs, $warnings];
	}
?>
