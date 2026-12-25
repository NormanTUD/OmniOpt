<?php
		$exit_code_info = [
			0 => "Seems to have worked properly",
			1 => "There was an error regarding the python-syntax. Is your python-version too old? If you are on a slurm-system, this may mean that the job cannot be started, this can happen when you need a GPU but have not set one, or your home is full. Or you are on a cluster that needs jobs to allocate GPUs, but you have not allocated a GPU. Check stdout. May also happen when the job was cancelled due to CTRL-c, or when your virtual environment is outdated. Try deleting it, especially when you are running on a tested version. It usually is in ~/.omniax_... It may also be that your home is full and you tried to run an sbatch job.",
			2 => "Wrong CLI arguments",
			3 => "Invalid exit code detected",
			4 => "Failed loading modules",
			5 => "Errors regarding json-, toml- or yaml-config files",
			6 => "Error creating logs dir",
			7 => "Probably versioning error. Try removing virtualenv and try again",
			8 => "Probably something went wrong trying to plot sixel graphics",
			9 => "Probably something went wrong trying to use or define submitit_executor",
			10 => "Usually only returned by dier (for debugging)",
			11 => "Required program not found (check logs)",
			12 => "Error with pip, check logs",
			13 => "Run folder already exists",
			14 => "Error installing OmniOpt2 via install_omniax.sh",
			15 => "Unimplemented error",
			17 => "Cancelled loading modules",
			18 => "test_wronggoing_stuff program not found (only --tests)",
			19 => "Something was wrong with your parameters. See output for details",
			20 => "Something went wrong installing the required modules",
			21 => "requirements.txt or test_requirements.txt not found",
			22 => "Python header-files not found",
			23 => "Loading of Environment failed",
			24 => "Error calculating pareto-front post job. Check stdout for details.",
			31 => "Basic modules could not be loaded or you cancelled loading them",
			32 => "Error regarding the --signed_weighted_euclidean_weights parameter. Check output for details",
			33 => "Unknown data type for EXTERNAL_GENERATOR",
			34 => "Died because of DIE_AFTER_THIS_NR_OF_DONE_JOBS, see environment variables help page for more details",
			35 => "Failed to load the Lmod modules requested with --modules. Check module names/versions with module avail or module spider.",
			36 => "Failed to activate the virtualenv requested with --venv. Check the path and its bin/activate script.",
			44 => "Continuation of previous job failed",
			45 => "Could not create log dir",
			47 => "Missing checkpoint or defective file or state files (check output)",
			48 => "Error regarding raw samples and num_parallel_jobs",
			49 => "Something went wrong while creating the experiment",
			50 => "Something went wrong with the --result_names option (check output)",
			56 => "Trying to use a custom model like RANDOMFOREST in generation strategy. You must use the default models for your custom generation strategy.",
			57 => "Something went wrong with  the --run_program_once parameter.",
			87 => "Search space exhausted or search was cancelled",
			88 => "Search was done according to ax",
			89 => "All jobs failed",
			90 => "Error creating the experiment_args",
			91 => "Problems with lower and upper bounds",
			92 => "Error loading torch: This can happen when your disk is full",
			93 => "Failed loading module. See output for specific errors.",
			94 => "Error trying to get experiment.optimization_config.metric_names",
			95 => "experiment_parameters was not defined where it should have been",
			96 => "Error while joining new generation worker",
			97 => "Error in gs_gen",
			99 => "It seems like the run folder was deleted during the run",
			100 => "--mem_gb or --gpus, which must be int, has received a value that is not int",
			101 => "Error using ax_client: it was not defined where it should have been",
			102 => "Invalid parameter constraints",
			103 => "--time is not in minutes or HH:MM format",
			104 => "One of the parameters --mem_gb, --time, --run_program, --max_eval, --generation_strategy, --continue_previous_job or --experiment_name is missing",
			105 => "Continued job error: previous job has missing state files",
			106 => "--num_parallel_jobs must be equal to or larger than 1",
			107 => "global_gs is not set",
			108 => "Tried to to Multi-Objective-Optimization with TPE, which is currently not supported",
			110 => "Failed to get LOG_PATH",
			111 => "Generation of global_gs failed",
			123 => "Something is wrong the the --generation_strategy",
			130 => "Interrupt-Signal detected",
			133 => "Error loading --config_toml, --config_json or --config_yaml",
			137 => "OOM-Killer on Slurm-Systems",
			138 => "USR-Signal detected",
			143 => "Job was cancelled (SIGTERM)",
			144 => "Error with Slurm-Config. See Stdout.",
			146 => "CONT-Signal detected",
			181 => "Error parsing --parameter. Check output for more details",
			188 => "Error while waiting for Experiment-State",
			191 => "Could not create workdir ",
			193 => "Error in printing logs. You may be on a read only file system or your hard disk is full",
			199 => "This happens on unstable file systems when trying to write a file",
			203 => "Unsupported --model",
			204 => "External Generator: Missing --external_generator path.",
			206 => "Invalid orchestrator file",
			210 => "Unknown orchestrator mode",
			211 => "Git checkout failed (--checkout_to_latest_tested_version)",
			221 => "The test DEBUG_PARAM_EVAL has failed",
			222 => "The test DEBUG_PARAM_EVAL was successful",
			233 => "No random steps set",
			234 => "Error at completing a trial, this is probably a bug with the trial-index-generation, or re-doing jobs with the orchestrator.",
			235 => "Fail because the difference of range parameters (that is, the *lower* and *upper bound*) was too large",
			242 => "Error at fetching new trials",
			243 => "Job was not found in squeue anymore, it may got cancelled before it ran",
			244 => "get_executor() failed. See logs for more details.",
			245 => "python3 is not installed",
			246 => "A path that should have been a file is actually a folder. Check output for more details.",
			247 => "OPTUNA multi-objective model requires at least 2 result names, or a state file path was a directory instead of a file. See stdout for more details.",
			248 => "External generator failed repeatedly. Its last output was printed and its input folder was kept for inspection.",
			251 => "Currently unsupported feature used. Please check stdout for more details",
			255 => "sbatch error"
		];

	if (isset($_GET['image'])) {
		// 1. Requirements check
		if (!extension_loaded('gd')) {
			header("HTTP/1.1 404 Not Found");
			exit;
		}

		// 2. Find lowest free exit code
		$suggested_code = null;
		for ($i = 0; $i <= 255; $i++) {
			if (!isset($exit_code_info[$i])) {
				$suggested_code = $i;
				break;
			}
		}

		// 3. Image dimensions & Theme Configuration
		$is_light  = (isset($_GET['theme']) && $_GET['theme'] === 'light');
		$block_w   = 3; 
		$sep_w     = 1;
		$unit_w    = $block_w + $sep_w;
		$width     = 256 * $unit_w;
		$height    = 160; // Extra height for descenders (g, j, p, q, y)

		$img = imagecreatetruecolor($width, $height);

		// 4. Color Palette with exact Hex values
		if ($is_light) {
			$bg         = imagecolorallocate($img, 250, 250, 250); // #FAFAFA
			$text_col   = imagecolorallocate($img, 30, 30, 30);
			$sep_col    = imagecolorallocate($img, 210, 210, 210);
			$marker_col = imagecolorallocate($img, 120, 120, 120);
		} else {
			$bg         = imagecolorallocate($img, 0, 0, 0);       // #000000
			$text_col   = imagecolorallocate($img, 220, 220, 220);
			$sep_col    = imagecolorallocate($img, 50, 50, 50);
			$marker_col = imagecolorallocate($img, 150, 150, 150);
		}

		$green = imagecolorallocate($img, 46, 204, 113); // Occupied
		$red   = imagecolorallocate($img, 231, 76, 60);  // Available

		imagefill($img, 0, 0, $bg);

		// 5. Drawing the Exit Code Space (0-255)
		for ($i = 0; $i <= 255; $i++) {
			$x_start = $i * $unit_w;
			$color = isset($exit_code_info[$i]) ? $green : $red;

			// Main bar (3px wide)
			imagefilledrectangle($img, $x_start, 55, $x_start + $block_w - 1, 85, $color);

			// Separator (1px wide)
			imagefilledrectangle($img, $x_start + $block_w, 55, $x_start + $block_w, 85, $sep_col);

			// Axis labels every 20 codes
			if ($i % 20 === 0) {
				imageline($img, $x_start, 50, $x_start, 45, $marker_col);
				imagestring($img, 2, $x_start, 25, (string)$i, $text_col);
			}
		}

		// 6. Legend & Suggestion (English)
		imagestring($img, 2, 10, 105, "Green: Occupied | Red: Available", $text_col);

		if ($suggested_code !== null) {
			// Positioned with enough vertical space for the 'g' in "Suggested"
			imagestring($img, 4, 10, 125, "Suggested next free exit code: $suggested_code", $green);
		}

		// 7. Output
		header("Content-Type: image/png");
		imagepng($img);
		imagedestroy($img);
		exit;
	}

		if (isset($_GET["exit_code"])) {
			$_ec = is_scalar($_GET["exit_code"]) ? (string)$_GET["exit_code"] : "";

			if (preg_match("/^\d*$/", $_ec)) {
				if(0 <= $_ec && $_ec <= 255) {
					if(isset($exit_code_info[$_ec])) {
						print "Exit-Code $_ec, this means: ".$exit_code_info[$_ec];
					} else {
						print "Unknown exit code: $_ec.";
					}				
				} else {
					print "Exit-codes must be between 0 and 255, given one was $_ec";
				}
			} else {
				print "Invalid exit-code given";
			}
		} else {
			print "<h2>Exit Code Information</h2>";
			print "	<table>";
			print "		<tr class='invert_in_dark_mode'>";
			print "			<th>Exit Code</th>";
			print "			<th>Error Group Description</th>";
			print "		</tr>";

			foreach ($exit_code_info as $code => $description) {
				echo "<tr>";
				echo "<td>$code</td>";
				echo "<td>$description</td>";
				echo "</tr>";
			}

			print "</table>\n";
		}
?>
