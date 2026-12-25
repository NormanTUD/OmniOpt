<?php
	require_once "power_on_self_test.php";
	require_once "_functions.php";
	require_once "searchable_php_files.php";

	function remove_php_script_from_path($path) {
		if (!is_string($path)) {
			return '';
		}

		$pattern = '/\/[^\/]+\.php(\/|$)/i';

		$cleaned = preg_replace($pattern, '/', $path);

		$cleaned = preg_replace('/\/+/', '/', $cleaned);

		if ($cleaned === '' || $cleaned[0] !== '/') {
			$cleaned = '/' . $cleaned;
		}

		return $cleaned;
	}

	function get_main_script_dir() {
		if(isset($GLOBALS["main_script_dir"]) && $GLOBALS["main_script_dir"]) {
			return $GLOBALS["main_script_dir"];
		}
		$script_name = $_SERVER["SCRIPT_NAME"];
		$main_script_dir = preg_replace("/(\/.*)\/.*/", "\\1/", $script_name);
		$main_script_dir = preg_replace("/\/+/", "/", $main_script_dir);
		$GLOBALS["main_script_dir"] = remove_php_script_from_path($main_script_dir);

		return $GLOBALS["main_script_dir"];
	}

	function get_dir_path () {
		$dir_path = realpath(dirname(__FILE__));
		if (preg_match("/\/tutorials\/?$/", dirname($_SERVER["PHP_SELF"]))) {
			$dir_path = $dir_path . "/../";
		}

		return $dir_path;
	}

	function js ($names) {
		if(is_array($names)) {
			foreach ($names as $name) {
				js($name);
			}
		} else {
			$_p = $names;
			if (!file_exists($_p)) {
				dier("$_p not found");
			}

			$link = get_main_script_dir()."/$_p";

			$link = preg_replace("/^\/\/*/", "/", $link);

			$version = @filemtime($_p) . "-" . @filesize($_p);
			$link .= "?v=" . rawurlencode($version);
			$safe_link = htmlspecialchars($link, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');
?>
			<script src="<?php print $safe_link; ?>"></script>
<?php
		}
	}
?>
<!DOCTYPE html>
<html lang="en">
	<head>
		<meta charset="UTF-8">
		<meta name="viewport" content="width=device-width, initial-scale=1.0">
		<title>OmniOpt2</title>
		<?php
			$pwa_base = preg_replace("/\/+/", "/", rtrim(get_main_script_dir(), "/") . "/");
		?>
		<link rel="manifest" href="<?php print htmlspecialchars($pwa_base); ?>manifest.webmanifest">
		<meta name="theme-color" content="#00015a">
		<meta name="application-name" content="OmniOpt2">
		<meta name="apple-mobile-web-app-title" content="OmniOpt2">
		<meta name="apple-mobile-web-app-capable" content="yes">
		<link rel="apple-touch-icon" href="<?php print htmlspecialchars($pwa_base); ?>icons/apple-touch-icon.png">
		<link href="prism.css" rel="stylesheet">
		<link rel="icon" type="image/x-icon" href="favicon.ico">
		<?php js("libs/jquery-3.7.1.js"); ?>
		<?php js("libs/jquery-ui.min.js"); ?>
		<?php
			$__is_share_script = isset($_SERVER["SCRIPT_FILENAME"]) && strpos($_SERVER["SCRIPT_FILENAME"], 'share.php') !== false;
			if (!$__is_share_script) {
				js("libs/prism.js");
			}
		?>
		<?php js("libs/tooltipster.bundle.min.js"); ?>
		<?php js("darkmode.js"); ?>
		<?php js("libs/ansi_up.js"); ?>
		<?php js("libs/jquery.dataTables.min.js"); ?>
		<?php js("libs/crypto-core.js"); ?>
		<?php js("libs/md5.js"); ?>
		<?php js("main.js"); ?>
		<?php js("search.js"); ?>
		<?php js("initialization.js"); ?>
		<?php
			$__e2e_mode = getenv("OMNIOPT_E2E_MODE");
			if (!$__e2e_mode && isset($_SERVER["OMNIOPT_E2E_MODE"])) {
				$__e2e_mode = $_SERVER["OMNIOPT_E2E_MODE"];
			}
			if ($__e2e_mode === "1" && file_exists(__DIR__ . "/e2e_test_mode.js")) {
				js("e2e_test_mode.js");
			}
		?>

<?php
		if (isset($_SERVER["SCRIPT_FILENAME"]) && strpos($_SERVER['SCRIPT_FILENAME'], 'share.php') !== false) {
			$is_share_run_view = isset($_GET["user_id"], $_GET["experiment_name"], $_GET["run_nr"])
				&& is_string($_GET["run_nr"])
				&& $_GET["run_nr"] !== "";
?>
			<link rel="stylesheet" href="css/share.css">
			<meta name="robots" content="noindex, nofollow">
			<?php js("js/share_functions.js"); ?>
<?php
			if ($is_share_run_view) {
?>
			<script>
				(function () {
					window.__omnioptPlotlyQueue = [];

					window.__omnioptPlotlyEnqueue = function (method, args) {
						return new Promise(function (resolve, reject) {
							window.__omnioptPlotlyQueue.push({
								method: method,
								args: Array.prototype.slice.call(args),
								resolve: resolve,
								reject: reject
							});
						});
					};

					window.Plotly = window.Plotly || {};

					if (typeof window.Plotly.newPlot !== "function") {
						window.Plotly.__isStub = true;
						window.Plotly.newPlot = function () {
							return window.__omnioptPlotlyEnqueue("newPlot", arguments);
						};
						window.Plotly.react = function () {
							return window.__omnioptPlotlyEnqueue("react", arguments);
						};
						window.Plotly.purge = function () {};
					}

					window.__omnioptFlushPlotlyQueue = function () {
						if (!window.Plotly || window.Plotly.__isStub) {
							return;
						}

						var queue = window.__omnioptPlotlyQueue || [];
						window.__omnioptPlotlyQueue = [];

						for (var i = 0; i < queue.length; i++) {
							(function (item) {
								try {
									var result = window.Plotly[item.method].apply(window.Plotly, item.args);
									Promise.resolve(result).then(item.resolve, item.reject);
								} catch (error) {
									item.reject(error);
								}
							})(queue[i]);
						}
					};

					window.__omnioptPlotlyMode = null;
					window.__omnioptPlotlyLoading = null;
					window.__omnioptPlotlyFullUrl = <?php print json_encode(preg_replace('/^\/\/*/', '/', get_main_script_dir().'/libs/plotly-latest.min.js') . '?v=' . rawurlencode(@filemtime(__DIR__ . '/libs/plotly-latest.min.js') . '-' . @filesize(__DIR__ . '/libs/plotly-latest.min.js')), JSON_HEX_TAG | JSON_HEX_AMP | JSON_HEX_APOS | JSON_HEX_QUOT | JSON_UNESCAPED_SLASHES); ?>;
					window.__omnioptPlotly3DUrl = <?php print json_encode(preg_replace('/^\/\/*/', '/', get_main_script_dir().'/libs/plotly-gl3d.min.js') . '?v=' . rawurlencode(@filemtime(__DIR__ . '/libs/plotly-gl3d.min.js') . '-' . @filesize(__DIR__ . '/libs/plotly-gl3d.min.js')), JSON_HEX_TAG | JSON_HEX_AMP | JSON_HEX_APOS | JSON_HEX_QUOT | JSON_UNESCAPED_SLASHES); ?>;

					function loadPlotlyBundle(mode, url, callback) {
						function done() {
							if (typeof callback === "function") {
								callback();
							}
						}

						if (window.__omnioptPlotlyMode === "full" ||
							(mode === "3d" && window.__omnioptPlotlyMode === "3d")) {
							done();
							return;
						}

						if (window.__omnioptPlotlyLoading) {
							window.__omnioptPlotlyLoading.then(function () {
								if (mode === "full" && window.__omnioptPlotlyMode !== "full") {
									setTimeout(function () {
										loadPlotlyBundle("full", window.__omnioptPlotlyFullUrl, callback);
									}, 0);
								} else {
									done();
								}
							}, function () {
								done();
							});
							return;
						}

						window.__omnioptPlotlyLoading = new Promise(function (resolve, reject) {
							var script = document.createElement("script");
							script.src = url;
							script.async = true;
							script.onload = function () {
								window.__omnioptPlotlyMode = mode;

								if (window.Plotly) {
									window.Plotly.__isStub = false;
								}

								window.__omnioptFlushPlotlyQueue();
								resolve();
							};
							script.onerror = function () {
								reject(new Error("Could not load Plotly " + mode));
							};
							document.head.appendChild(script);
						});

						window.__omnioptPlotlyLoading.then(function () {
							window.__omnioptPlotlyLoading = null;
							done();
						}, function (error) {
							window.__omnioptPlotlyLoading = null;
							console.error(error);
							done();
						});
					}

					window.ensurePlotly3DLoaded = function (callback) {
						loadPlotlyBundle("3d", window.__omnioptPlotly3DUrl, callback);
					};

					window.ensurePlotlyLoaded = function (callback) {
						loadPlotlyBundle("full", window.__omnioptPlotlyFullUrl, callback);
					};

					var plotHandlerPattern = /(^|[^A-Za-z0-9_])(plot[A-Za-z0-9_]*|Plot[A-Za-z0-9_]*|load_pareto_graph_from_idxs|createParallelPlot)\b/;

					document.addEventListener("click", function (event) {
						var target = event.target;

						if (!target || typeof target.closest !== "function") {
							return;
						}

						var button = target.closest("[onclick]");

						if (!button) {
							return;
						}

						var code = button.getAttribute("onclick") || "";

						if (!plotHandlerPattern.test(code)) {
							return;
						}

						// The result landscape chooses between the small 3D build and
						// the full build itself, depending on the selected mode.
						if (/plotLandscape\s*\(/.test(code)) {
							return;
						}

						if (window.__omnioptPlotlyMode === "full") {
							return;
						}

						if (button.dataset.plotlyWaiting === "true") {
							return;
						}

						var originalOnclick = code;
						button.removeAttribute("onclick");
						button.dataset.plotlyWaiting = "true";

						// Let the click continue so the tab can become visible and
						// show its own loading state while Plotly is fetched.
						window.ensurePlotlyLoaded(function () {
							delete button.dataset.plotlyWaiting;
							button.setAttribute("onclick", originalOnclick);

							try {
								(new Function("event", originalOnclick)).call(button, event);
							} catch (error) {
								console.error("Could not execute plot handler:", error);
							}
						});
					}, true);
				})();
			</script>
			<?php js("js/gridjs.umd.js"); ?>

			<?php js("js/heatmap.js"); ?>
			<?php js("js/histogram.js"); ?>
			<?php js("js/violin.js"); ?>
			<?php js("js/evolution.js"); ?>
			<?php js("js/result_pairs.js"); ?>
			<?php js("js/gpu_usage.js"); ?>
			<?php js("js/job_status_distribution.js"); ?>
			<?php js("js/timeline.js"); ?>
			<?php js("js/parallel.js"); ?>
			<?php js("js/worker_usage.js"); ?>
			<?php js("js/cpu_and_ram.js"); ?>
			<?php js("js/scatter2d.js"); ?>
			<?php js("js/scatter3d.js"); ?>
			<?php js("js/landscape.js"); ?>
			<?php js("js/boxplot.js"); ?>
			<?php js("js/exit_pie_chart.js"); ?>
			<?php js("js/result_distribution_generation_method.js"); ?>
			<?php js("js/plot_parameter_distribution_by_status.js"); ?>
			<?php js("js/pareto_from_idxs.js"); ?>
			<?php js("js/pareto_cloud.js"); ?>
			<?php js("js/results_table.js"); ?>
			<?php js("js/results_analysis.js"); ?>
			<?php js("js/live_update.js"); ?>
			<?php js("js/arm_distribution.js"); ?>
			<?php js("js/kde_histogram.js"); ?>
			<?php js("js/stacked_histogram.js"); ?>
			<?php js("js/job_info_plots.js"); ?>

			<link href="css/mermaid.min.css" rel="stylesheet" />
<?php
			}
		}
?>
		<link rel="stylesheet" href="css/xp.css">
		<script>
			apply_theme_based_on_system_preferences();
		</script>

		<link href="style.css" rel="stylesheet">
		<script>
			document.onkeypress = function (e) {
				e = e || window.event;

				if (document.activeElement == $("body")[0]) {
					var keycode = e.keyCode;
					if (keycode >= 97 && keycode <= 122 || keycode == 45) {
						e.preventDefault();
						$("#search").val("");
						$("#search").val(String.fromCharCode(e.keyCode));
						$("#search").focus().trigger("change");
					}
				} else if (keycode === 8) { // Backspace key
					delete_search();
				}
			};

			function open_url_in_new_tab_new() {
				var url = window.location.protocol + "//" + window.location.host + window.location.pathname +
					'?partition=alpha&experiment_name=mnist_gpu&reservation=&account=&mem_gb=40&time=2880&worker_timeout=120&max_eval=500&num_parallel_jobs=20&gpus=1&num_random_steps=20&follow=0&live_share=1&send_anonymized_usage_stats=1&constraints=&result_names=VAL_ACC%3Dmax&run_program=python3 .tests%2Fmnist%2Ftrain --epochs %25epochs --learning_rate %25lr --batch_size %25batch_size --hidden_size %25hidden_size --dropout %25dropout --activation %25activation --num_dense_layers %25num_dense_layers --init %25init --weight_decay %25weight_decay&run_program_once=python3 .tests%2Fmnist%2Ftrain --install&cpus_per_task=1&nodes_per_job=1&seed=&dryrun=0&debug=0&revert_to_random_when_seemingly_exhausted=1&gridsearch=0&model=BOTORCH_MODULAR&external_generator=&n_estimators_randomforest=100&installation_method=clone&run_mode=local&disable_tqdm=0&verbose_tqdm=0&force_local_execution=0&auto_exclude_defective_hosts=0&show_sixel_general=0&show_sixel_trial_index_result=0&show_sixel_scatter=0&show_worker_percentage_table_at_end=0&occ=0&occ_type=euclid&no_sleep=0&slurm_use_srun=0&verbose_break_run_search_table=0&abbreviate_job_names=0&main_process_gb=8&max_nr_of_zero_results=50&slurm_signal_delay_s=0&max_failed_jobs=0&exclude=&username=&generation_strategy=&root_venv_dir=&dependency=omniopt_singleton&workdir=&dont_jit_compile=0&fit_out_of_design=0&refit_on_cv=0&show_generate_time_table=0&dont_warm_start_refitting=0&max_attempts_for_generation=20&num_restarts=20&raw_samples=1024&max_abandoned_retrial=20&max_num_of_parallel_sruns=16&number_of_generators=1&force_choice_for_ranges=0&no_transform_inputs=0&fit_abandoned=0&no_normalize_y=0&verbose=0&generate_all_jobs_at_once=1&save_to_database=0&flame_graph=0&checkout_to_latest_tested_version=0&parameter_0_name=epochs&parameter_0_type=range&parameter_0_min=10&parameter_0_max=30&parameter_0_number_type=int&parameter_0_log_scale=false&parameter_1_name=lr&parameter_1_type=range&parameter_1_min=0.000001&parameter_1_max=0.001&parameter_1_number_type=float&parameter_1_log_scale=true&parameter_2_name=batch_size&parameter_2_type=range&parameter_2_min=8&parameter_2_max=1024&parameter_2_number_type=int&parameter_2_log_scale=false&parameter_3_name=hidden_size&parameter_3_type=range&parameter_3_min=8&parameter_3_max=4096&parameter_3_number_type=int&parameter_3_log_scale=false&parameter_4_name=dropout&parameter_4_type=range&parameter_4_min=0&parameter_4_max=0.5&parameter_4_number_type=float&parameter_4_log_scale=false&parameter_5_name=activation&parameter_5_type=fixed&parameter_5_value=leaky_relu&parameter_6_name=num_dense_layers&parameter_6_type=range&parameter_6_min=1&parameter_6_max=4&parameter_6_number_type=int&parameter_6_log_scale=false&parameter_7_name=init&parameter_7_type=fixed&parameter_7_value=normal&parameter_8_name=weight_decay&parameter_8_type=fixed&parameter_8_value=0&partition=alpha&num_parameters=9';
				window.open(url, '_blank');
			}


			function open_url_in_new_tab() {
				var url = window.location.protocol + "//" + window.location.host + window.location.pathname +
					'?partition=alpha&experiment_name=small_test_experiment&reservation=&account=&mem_gb=1&time=60&worker_timeout=60&max_eval=5&num_parallel_jobs=5&gpus=1&num_random_steps=2&follow=1&live_share=1&send_anonymized_usage_stats=1&constraints=&result_names=RESULT%3Dmin&run_program=echo "RESULT%3A %25(x)%25(y)"&run_program_once=&cpus_per_task=1&nodes_per_job=1&seed=&dryrun=0&debug=0&revert_to_random_when_seemingly_exhausted=1&gridsearch=0&model=BOTORCH_MODULAR&external_generator=&n_estimators_randomforest=100&installation_method=pip&run_mode=local&disable_tqdm=0&verbose_tqdm=0&force_local_execution=0&auto_exclude_defective_hosts=0&show_sixel_general=0&show_sixel_trial_index_result=0&show_sixel_scatter=0&show_worker_percentage_table_at_end=0&occ=0&occ_type=euclid&no_sleep=0&slurm_use_srun=0&verbose_break_run_search_table=0&abbreviate_job_names=0&main_process_gb=8&max_nr_of_zero_results=50&slurm_signal_delay_s=0&max_failed_jobs=0&exclude=&username=&generation_strategy=&root_venv_dir=&dependency=&workdir=&dont_jit_compile=0&fit_out_of_design=0&refit_on_cv=0&show_generate_time_table=0&dont_warm_start_refitting=0&max_attempts_for_generation=20&num_restarts=20&raw_samples=1024&max_abandoned_retrial=20&max_num_of_parallel_sruns=16&number_of_generators=1&force_choice_for_ranges=0&no_transform_inputs=0&fit_abandoned=0&no_normalize_y=0&verbose=0&generate_all_jobs_at_once=1&save_to_database=0&flame_graph=0&checkout_to_latest_tested_version=0&parameter_0_name=x&parameter_0_type=range&parameter_0_min=123&parameter_0_max=1000&parameter_0_number_type=int&parameter_0_log_scale=false&parameter_1_name=y&parameter_1_type=range&parameter_1_min=5431&parameter_1_max=1234&parameter_1_number_type=float&parameter_1_log_scale=false&partition=alpha&num_parameters=2'
				window.open(url, '_blank');
			}

			function handle_key_down(event) {
				// Check if 'Control' key and '*' key are pressed
				var isControlPressed = event.ctrlKey;
				var isAsteriskPressed = event.key === '*';

				if (isControlPressed && isAsteriskPressed) {
					open_url_in_new_tab();
				}
			}

			document.addEventListener('keydown', handle_key_down);
		</script>
		<script>
			if ("serviceWorker" in navigator) {
				window.addEventListener("load", function () {
					navigator.serviceWorker.register("<?php print htmlspecialchars($pwa_base); ?>service-worker.js", {
						scope: "<?php print htmlspecialchars($pwa_base); ?>"
					}).catch(function (error) {
						console.error("Service worker registration failed:", error);
					});
				});
			}
		</script>
		<?php
			$__share_has_formula = false;

			if ($__is_share_script && isset($run_dir) && is_string($run_dir) && $run_dir !== "") {
				$__share_has_formula = is_file($run_dir . "/formula_underbraces.txt") || is_file($run_dir . "/formula.txt");
			}

			if (!$__is_share_script || $__share_has_formula) {
		?>
		<script id="MathJax-script" async src="libs/tex-mml-chtml.js"></script>
		<?php } ?>
	</head>
	<body>
		<div id="scads_bar" class="header-container">
			<div class="header-logo-group">
				<a href="index">
					<img id='oologo' class="logo-img" src="new_logo.svg" alt="OmniOpt2-Logo">
				</a>
				<a href="https://scads.ai/" target="_blank">
					<img class="logo-img" src="scads_logo.svg" alt="ScaDS.ai-Logo">
				</a>
			</div>

			<div class="header-tabs">
<?php
				$current_file = basename($_SERVER["PHP_SELF"]);
				foreach ($GLOBALS["files"] as $fn => $n) {
					$classes = "";
					if (is_array($n)) {
						$n = $n["name"];
					}

					$pattern = '/^' . preg_quote($fn, '/') . '\.php/';
					$tab_is_active = preg_match($pattern, $current_file);
					$_link = "$fn.php";

					if (!file_exists($_link)) {
						dier("Could not find '$_link'");
					}

					$link_no_php = preg_replace("/\.php$/", "", $_link);
					if ($tab_is_active) {
						$n = "<i><b>$n</b></i>";
						$classes =  " clicked_button";
					}

					$script_link = preg_replace("/\/\/*/", "/", get_main_script_dir() . "/$link_no_php");
					$safe_script_link = htmlspecialchars($script_link, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');
					if(preg_match("/conceptdrift/", $script_link)) {
						echo "<a target='_blank' href='$safe_script_link.php'><button class='header_button$classes'>$n</button></a>";
					} else {
						echo "<a href='$safe_script_link'><button class='header_button$classes'>$n</button></a>";
					}
				}
?>
			</div>
			<div class="header-theme-toggle">
				<label class="switch">
					<input type="checkbox" id="themeSelect">
						<span class="slider">
						<span class="mode-text"></span>
					</span>
				</label>
			</div>
			<span style="display: block ruby; margin-bottom: auto; margin-top: auto;">
				<input onkeyup="start_search()" onfocus="start_search()" onblur="start_search()" onchange='start_search()' type="text" placeholder="Search..." id="search">
				<button id="del_search_button" class="invert_in_dark_mode" style="display: none;" onclick="delete_search()"><img src='i/red_x.svg' style='height: 1em' /></button>
			</span>
		</div>
	</div>

	<script>
		apply_theme_based_on_system_preferences();

		function adapt_header_button_width () {
			var buttons = document.querySelectorAll('.header_button');
			var maxWidth = 0;

			buttons.forEach(function (btn) {
				btn.style.width = 'auto';
				var width = btn.offsetWidth;
				if (width > maxWidth) maxWidth = width;
			});

			buttons.forEach(function (btn) {
				btn.style.width = maxWidth + 'px';
			});
		}

		adapt_header_button_width();

		window.addEventListener('resize', adapt_header_button_width);
	</script>

	<div id="searchResults"></div>

	<div id="mainContent">
