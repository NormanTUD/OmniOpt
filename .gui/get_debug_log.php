<?php
	header('Cache-Control: no-store, max-age=0');
	include_once("share_functions.php");

	try {
		$run_nr = validate_param("run_nr", "/^\d+$/", "Invalid run_nr");
		$user_id = validate_param("user_id", "/^[a-zA-Z0-9_]+$/", "Invalid user_id");
		$experiment_name = validate_param("experiment_name", "/^[a-zA-Z0-9_-]+$/", "Invalid experiment_name");
		$run_folder_without_shares = build_run_folder_path($user_id, $experiment_name, $run_nr);
		$run_folder = $GLOBALS["sharesPath"]."/$run_folder_without_shares";

		validate_directory($run_folder);
		if (is_link(rtrim($run_folder, "/")) || !share_path_is_within($run_folder, $GLOBALS["sharesPath"])) {
			respond_with_error("Invalid run folder");
		}
		if (!share_authenticate_run($run_folder, get_get("password"))) {
			respond_with_password_required();
		}

		// Fallback: unpack bundle.zip if the requested log isn't there yet.
		if (!file_exists("$run_folder/log")) {
			ensure_share_bundle_extracted($run_folder);
		}

		$path = "$run_folder/log";

		if(is_link($path)) {
			respond_with_error("Invalid log file");
		}
		if(file_exists($path) && !share_path_is_within($path, $run_folder)) {
			respond_with_error("Invalid log file");
		}

		if(file_exists($path)) {
			$out_file = get_debug_log_html_table($path);
			respond_with_json($out_file);
		} else {
			respond_with_error("Log file not found");
		}
	} catch (Exception $e) {
		respond_with_error($e->getMessage());
	}

	function get_debug_log_html_table ($filename) {
		if(!is_ascii_or_utf8($filename)) {
			return "Error loading the file: It is not ascii or utf8";
		}

		$max_bytes = 16 * 1024 * 1024;
		$size = @filesize($filename);
		if ($size !== false && $size > $max_bytes) {
			$fh = @fopen($filename, "rb");
			if (!$fh) {
				return "Error loading the file!";
			}
			fseek($fh, -$max_bytes, SEEK_END);
			$fileContent = stream_get_contents($fh);
			fclose($fh);
			if ($fileContent === false) {
				return "Error loading the file!";
			}
			$fileContent = "... [debug log truncated to the last " . round($max_bytes / (1024 * 1024)) . " MiB] ...\n" . $fileContent;
		} else {
			$fileContent = file_get_contents($filename);
		}

		if ($fileContent === false) {
			return "Error loading the file!";
		}

		$lines = explode("\n", $fileContent);

		$output = "<table>";
		$output .= "<thead><tr><th>Time</th><th>Function Stack</th><th>Message</th></tr></thead>";
		$output .= "<tbody>";

		foreach ($lines as $line) {
			if (trim($line) === "") {
				continue;
			}

			$jsonData = json_decode($line, true);

			if ($jsonData === null) {
				$output .= "<tr><td colspan='3'>Error parsing the JSON data: ".htmlentities($line)."</td></tr>";
				continue;
			}

			$time = isset($jsonData['time']) ? $jsonData['time'] : 'Not available';
			$msg = isset($jsonData['msg']) ? $jsonData['msg'] : 'Not available';

			$timeText = is_scalar($time) ? (string)$time : json_encode($time);
			$msgText = is_scalar($msg) ? (string)$msg : json_encode($msg);

			$functionStack = '';
			if (isset($jsonData['function_stack']) && is_array($jsonData['function_stack'])) {
				foreach ($jsonData['function_stack'] as $functionData) {
					if (!is_array($functionData)) {
						continue;
					}
					$function = isset($functionData['function']) ? $functionData['function'] : 'Unknown';
					$functionText = is_scalar($function) ? (string)$function : json_encode($function);
					if($functionText != "_get_debug_json") {
						$lineNumber = isset($functionData['line_number']) ? $functionData['line_number'] : 'Unknown';
						$lineNumberText = is_scalar($lineNumber) ? (string)$lineNumber : json_encode($lineNumber);
						$line = "<tt>" . htmlspecialchars($functionText, ENT_QUOTES, 'UTF-8') . "</tt> (Line " . htmlspecialchars($lineNumberText, ENT_QUOTES, 'UTF-8') . ")<br>";

						$line = str_replace(" ", "&nbsp;", $line);

						$functionStack .= $line;
					}
				}
			}

			$output .= "<tr>\n";
			$output .= "<td>".str_replace(" ", "&nbsp;", htmlspecialchars($timeText, ENT_QUOTES, 'UTF-8'))."</td>\n";
			$output .= "<td>$functionStack</td>\n";
			$output .= "<td><pre class='invert_in_dark_mode debug_log_pre'>".htmlspecialchars($msgText, ENT_QUOTES, 'UTF-8')."</pre></td>\n";
			$output .= "</tr>\n";
		}

		$output .= "</tbody></table>";

		return $output;
	}
?>
