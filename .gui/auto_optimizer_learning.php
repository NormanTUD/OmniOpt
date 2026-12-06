<?php
	require "_header_base.php";
	require __DIR__ . "/auto_optimizer_security.php";

	$tools_dir = __DIR__ . "/../.tools";
	$learning_file = ao_safe_tools_file("auto_optimizer_learning.json", $tools_dir, 67108864);
	$learning = ao_read_json_file($learning_file, 67108864);
	$catalog_file = ao_safe_tools_file("meta_optimizer_catalog.json", $tools_dir, 8388608);
	$catalog = ao_read_json_file($catalog_file, 8388608);
	if (is_array($learning) && isset($learning["provenance"]["cases"]) && is_array($learning["provenance"]["cases"]) && isset($catalog["problem_groups"]) && is_array($catalog["problem_groups"])) {
		foreach ($learning["provenance"]["cases"] as &$case_to_enrich) {
			if (!is_array($case_to_enrich) || !isset($case_to_enrich["case_id"])) {
				continue;
			}
			$case_id = (string)$case_to_enrich["case_id"];
			if (!isset($catalog["problem_groups"][$case_id]) || !is_array($catalog["problem_groups"][$case_id])) {
				continue;
			}
			$catalog_group = $catalog["problem_groups"][$case_id];
			if ((!isset($case_to_enrich["formula"]) || trim((string)$case_to_enrich["formula"]) === "") && isset($catalog_group["formula"])) {
				$case_to_enrich["formula"] = $catalog_group["formula"];
			}
			if ((!isset($case_to_enrich["examples"]) || !is_array($case_to_enrich["examples"]) || !count($case_to_enrich["examples"])) && isset($catalog_group["examples"]) && is_array($catalog_group["examples"])) {
				$case_to_enrich["examples"] = $catalog_group["examples"];
			}
			if ((!isset($case_to_enrich["description"]) || trim((string)$case_to_enrich["description"]) === "") && isset($catalog_group["title"])) {
				$case_to_enrich["description"] = $catalog_group["title"];
			}
			$parameter_count = null;
			if (isset($catalog_group["parameters"]) && is_array($catalog_group["parameters"])) {
				$parameter_count = count($catalog_group["parameters"]);
			}
			if ($parameter_count !== null && (!isset($case_to_enrich["parameter_features"]["n_parameters"]))) {
				if (!isset($case_to_enrich["parameter_features"]) || !is_array($case_to_enrich["parameter_features"])) {
					$case_to_enrich["parameter_features"] = array();
				}
				$case_to_enrich["parameter_features"]["n_parameters"] = $parameter_count;
			}
			if ($parameter_count !== null && (!isset($case_to_enrich["difficulty"]) || trim((string)$case_to_enrich["difficulty"]) === "")) {
				if ($parameter_count <= 3) {
					$case_to_enrich["difficulty"] = "tiny";
				} elseif ($parameter_count <= 8) {
					$case_to_enrich["difficulty"] = "small";
				} elseif ($parameter_count <= 20) {
					$case_to_enrich["difficulty"] = "medium";
				} elseif ($parameter_count <= 50) {
					$case_to_enrich["difficulty"] = "large";
				} else {
					$case_to_enrich["difficulty"] = "very_large";
				}
			}
			if ((!isset($case_to_enrich["result_behavior"]["n_objectives"])) && isset($catalog_group["result_names"]) && is_array($catalog_group["result_names"])) {
				if (!isset($case_to_enrich["result_behavior"]) || !is_array($case_to_enrich["result_behavior"])) {
					$case_to_enrich["result_behavior"] = array();
				}
				$case_to_enrich["result_behavior"]["n_objectives"] = count($catalog_group["result_names"]);
			}
		}
		unset($case_to_enrich);
	}

	function ao_l_escape($value): string {
		return htmlspecialchars((string)$value, ENT_QUOTES | ENT_SUBSTITUTE, "UTF-8");
	}

	function ao_l_top_models($scores, int $limit = 5): array {
		if (!is_array($scores)) {
			return array();
		}
		$rows = array();
		foreach ($scores as $model => $score) {
			if (is_int($score) || is_float($score)) {
				$rows[] = array("model" => (string)$model, "score" => (float)$score);
			}
		}
		usort($rows, function ($left, $right) {
			return $right["score"] <=> $left["score"];
		});
		return array_slice($rows, 0, $limit);
	}

	function ao_l_width($score): string {
		$value = is_int($score) || is_float($score) ? (float)$score : 0.0;
		return ao_l_escape(number_format(max(0.0, min(1.0, $value)) * 100.0, 1));
	}

	function ao_l_number($value, int $decimals = 2): string {
		return is_int($value) || is_float($value) ? ao_l_escape(number_format((float)$value, $decimals)) : "—";
	}

	function ao_l_cases($learning, string $group): array {
		if (!is_array($learning) || !isset($learning["provenance"]["cases"]) || !is_array($learning["provenance"]["cases"])) {
			return array();
		}
		$cases = array();
		foreach ($learning["provenance"]["cases"] as $case) {
			if (is_array($case) && isset($case["auto_groups"]) && is_array($case["auto_groups"]) && in_array($group, $case["auto_groups"], true)) {
				$cases[] = $case;
			}
		}
		return $cases;
	}

	function ao_l_difficulty_scores($learning): array {
		$scores = isset($learning["difficulty_model_scores"]) && is_array($learning["difficulty_model_scores"]) ? $learning["difficulty_model_scores"] : array();
		if (count($scores)) {
			return $scores;
		}
		$cases = isset($learning["provenance"]["cases"]) && is_array($learning["provenance"]["cases"]) ? $learning["provenance"]["cases"] : array();
		$case_scores = isset($learning["case_scores"]) && is_array($learning["case_scores"]) ? $learning["case_scores"] : array();
		if (!count($case_scores) && isset($learning["case_auc_scores"]) && is_array($learning["case_auc_scores"])) {
			$case_scores = $learning["case_auc_scores"];
		}
		$raw = array();
		foreach ($cases as $case) {
			if (!is_array($case) || !isset($case["case_id"], $case["difficulty"])) {
				continue;
			}
			$case_id = (string)$case["case_id"];
			$difficulty = (string)$case["difficulty"];
			if (!isset($case_scores[$case_id]) || !is_array($case_scores[$case_id])) {
				continue;
			}
			foreach ($case_scores[$case_id] as $model => $score) {
				if (is_int($score) || is_float($score)) {
					$raw[$difficulty][(string)$model][] = (float)$score;
				}
			}
		}
		foreach ($raw as $difficulty => $models) {
			foreach ($models as $model => $values) {
				$scores[$difficulty][$model] = array_sum($values) / count($values);
			}
		}
		return $scores;
	}

	function ao_l_stage_scores($learning): array {
		$stages = isset($learning["stage_groups"]) && is_array($learning["stage_groups"]) ? $learning["stage_groups"] : array();
		if (count($stages)) {
			return $stages;
		}
		$case_stages = isset($learning["case_stage_scores"]) && is_array($learning["case_stage_scores"]) ? $learning["case_stage_scores"] : array();
		$cases = isset($learning["provenance"]["cases"]) && is_array($learning["provenance"]["cases"]) ? $learning["provenance"]["cases"] : array();
		$groups_by_case = array();
		foreach ($cases as $case) {
			if (is_array($case) && isset($case["case_id"], $case["auto_groups"]) && is_array($case["auto_groups"])) {
				$groups_by_case[(string)$case["case_id"]] = $case["auto_groups"];
			}
		}
		$raw = array();
		foreach ($case_stages as $stage => $case_scores) {
			if (!is_array($case_scores)) {
				continue;
			}
			foreach ($case_scores as $case_id => $model_scores) {
				if (!is_array($model_scores) || !isset($groups_by_case[(string)$case_id])) {
					continue;
				}
				foreach ($groups_by_case[(string)$case_id] as $group) {
					foreach ($model_scores as $model => $score) {
						if (is_int($score) || is_float($score)) {
							$raw[$stage][(string)$group][(string)$model][] = (float)$score;
						}
					}
				}
			}
		}
		foreach ($raw as $stage => $group_scores) {
			foreach ($group_scores as $group => $models) {
				foreach ($models as $model => $values) {
					$stages[$stage][$group][$model] = array_sum($values) / count($values);
				}
			}
		}
		return $stages;
	}

	function ao_l_svg_curve($values, string $mode = "min", int $width = 240, int $height = 58): string {
		if (!is_array($values) || !count($values)) {
			return "<span class='ao_l_muted'>no curve</span>";
		}
		$numbers = array();
		foreach ($values as $value) {
			if (is_int($value) || is_float($value)) {
				$numbers[] = (float)$value;
			}
		}
		if (!count($numbers)) {
			return "<span class='ao_l_muted'>no curve</span>";
		}
		$min = min($numbers);
		$max = max($numbers);
		$span = $max - $min;
		$count = count($numbers);
		$points = array();
		foreach ($numbers as $index => $value) {
			$x = $count <= 1 ? 0.0 : ($index / ($count - 1)) * ($width - 4) + 2;
			$normalized = $span <= 1e-15 ? 0.5 : ($value - $min) / $span;
			if ($mode === "min") {
				$normalized = 1.0 - $normalized;
			}
			$y = ($height - 4) * (1.0 - $normalized) + 2;
			$points[] = number_format($x, 2, ".", "") . "," . number_format($y, 2, ".", "");
		}
		return "<svg class='ao_l_spark' viewBox='0 0 " . (int)$width . " " . (int)$height . "' preserveAspectRatio='none' role='img' aria-label='best-so-far curve'>"
			. "<polyline fill='none' stroke='#38bdf8' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round' points='" . ao_l_escape(implode(" ", $points)) . "'/>"
			. "</svg>";
	}

	function ao_l_curve($case, string $model): array {
		if (!is_array($case) || !isset($case["models"][$model]["curves"]) || !is_array($case["models"][$model]["curves"])) {
			return array();
		}
		foreach ($case["models"][$model]["curves"] as $run_curves) {
			if (!is_array($run_curves) || !count($run_curves)) {
				continue;
			}
			$first = $run_curves[0];
			if (is_array($first) && isset($first["best_so_far"]) && is_array($first["best_so_far"])) {
				return array(
					"values" => $first["best_so_far"],
					"mode" => isset($first["mode"]) ? (string)$first["mode"] : "min",
				);
			}
		}
		return array();
	}

	function ao_l_examples($case): void {
		if (!is_array($case) || !isset($case["examples"]) || !is_array($case["examples"])) {
			return;
		}
		$shown = 0;
		foreach ($case["examples"] as $example) {
			if (!is_array($example) || $shown >= 6) {
				continue;
			}
			$shown += 1;
			$title = isset($example["title"]) ? (string)$example["title"] : "Example";
			$kind = isset($example["kind"]) ? (string)$example["kind"] : "text";
			$text = isset($example["text"]) ? (string)$example["text"] : "";
			$url = isset($example["url"]) ? (string)$example["url"] : (isset($example["path"]) ? (string)$example["path"] : "");
			echo "<figure class='ao_l_example'>";
			if ($url !== "" && ($kind === "image" || $kind === "plot")) {
				echo "<img src='" . ao_l_escape($url) . "' alt='" . ao_l_escape($title) . "' loading='lazy'>";
			}
			if ($text !== "") {
				echo "<pre>" . ao_l_escape($text) . "</pre>";
			}
			echo "<figcaption><strong>" . ao_l_escape($title) . "</strong> <span>" . ao_l_escape($kind) . "</span></figcaption>";
			echo "</figure>";
		}
	}
?>
<style>
	.ao_l_page { max-width: 1500px; }
	.ao_l_hero { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 22px 0 30px; }
	.ao_l_stat { padding: 16px 18px; border-radius: 16px; background: linear-gradient(145deg, #0f172a, #1e293b); color: #e2e8f0; box-shadow: 0 10px 28px rgba(15, 23, 42, .18); }
	.ao_l_stat span { display: block; color: #93c5fd; font-size: 11px; letter-spacing: .11em; text-transform: uppercase; }
	.ao_l_stat strong { display: block; margin-top: 6px; font-size: 24px; color: #fff; }
	.ao_l_grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 20px; }
	.ao_l_card { position: relative; overflow: hidden; padding: 22px; border-radius: 20px; background: linear-gradient(180deg, #ffffff, #f8fafc); border: 1px solid #e2e8f0; box-shadow: 0 12px 34px rgba(15, 23, 42, .09); }
	.ao_l_card::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 4px; background: linear-gradient(90deg, #38bdf8, #818cf8, #f472b6); }
	.ao_l_card h3 { margin: 4px 0 2px; font-size: 22px; color: #0f172a; }
	.ao_l_eyebrow { color: #64748b; font-size: 10px; letter-spacing: .17em; text-transform: uppercase; }
	.ao_l_best { display: inline-flex; align-items: center; gap: 8px; padding: 5px 10px; border-radius: 999px; background: #ecfeff; color: #155e75; font-size: 12px; font-weight: 700; }
	.ao_l_head { display: flex; align-items: flex-start; justify-content: space-between; gap: 14px; }
	.ao_l_meta { display: flex; flex-wrap: wrap; gap: 7px; margin: 14px 0 16px; }
	.ao_l_chip { padding: 4px 9px; border-radius: 999px; background: #eef2ff; color: #3730a3; font-size: 11px; font-weight: 600; }
	.ao_l_chip.alt { background: #f0fdf4; color: #166534; }
	.ao_l_chip.warn { background: #fff7ed; color: #9a3412; }
	.ao_l_bars { display: grid; gap: 8px; }
	.ao_l_bar_row { display: grid; grid-template-columns: minmax(110px, 1.1fr) 2.3fr 42px; gap: 9px; align-items: center; font-size: 12px; }
	.ao_l_bar_row code { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
	.ao_l_bar { height: 9px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }
	.ao_l_bar i { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, #0ea5e9, #6366f1); }
	.ao_l_formula_grid { display: grid; gap: 10px; margin-top: 18px; }
	.ao_l_formula { padding: 12px 14px; border-radius: 14px; background: #f8fafc; border: 1px dashed #cbd5e1; overflow-x: auto; }
	.ao_l_formula h4 { margin: 0 0 7px; color: #475569; font-size: 11px; letter-spacing: .12em; text-transform: uppercase; }
	.ao_l_formula .ao_l_math { color: #0f172a; font-size: 15px; overflow-x: auto; }
	.ao_l_curves { display: grid; gap: 7px; margin-top: 17px; }
	.ao_l_curve_row { display: grid; grid-template-columns: minmax(100px, 1fr) 240px; gap: 10px; align-items: center; font-size: 11px; }
	.ao_l_spark { width: 240px; height: 50px; border-radius: 8px; background: #0f172a; padding: 3px; box-sizing: border-box; }
	.ao_l_examples { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
	.ao_l_example { margin: 0; width: 190px; padding: 9px; border-radius: 12px; background: #f1f5f9; border: 1px solid #e2e8f0; }
	.ao_l_example img { width: 100%; height: 108px; object-fit: cover; border-radius: 9px; background: #0f172a; }
	.ao_l_example pre { margin: 0; max-height: 108px; overflow: auto; white-space: pre-wrap; font-size: 10px; color: #334155; }
	.ao_l_example figcaption { margin-top: 7px; font-size: 10px; color: #64748b; }
	.ao_l_example figcaption strong { display: block; color: #0f172a; font-size: 11px; }
	.ao_l_table { width: 100%; border-collapse: collapse; margin-top: 10px; }
	.ao_l_table th { text-align: left; color: #64748b; font-size: 10px; letter-spacing: .1em; text-transform: uppercase; border-bottom: 1px solid #cbd5e1; padding: 8px; }
	.ao_l_table td { padding: 9px 8px; border-bottom: 1px solid #e2e8f0; color: #1e293b; font-size: 12px; }
	.ao_l_table code { color: #0f172a; }
	.ao_l_muted { color: #94a3b8; font-size: 12px; }
	.ao_l_note { color: #475569; max-width: 920px; }
	@media (max-width: 620px) {
		.ao_l_curve_row { grid-template-columns: 1fr; }
		.ao_l_spark { width: 100%; }
	}
</style>
<div class="content_box ao_l_page">
	<h1>AUTO learning lab</h1>
	<p class="ao_l_note">
		This page is generated from <code>.tools/auto_optimizer_learning.json</code>. It shows what AUTO measured on
		real and synthetic black-box problems: problem classes, optimizer rankings, early and late behavior, difficulty
		classes, formulas and example data. Everything is measurement driven; result names are intentionally not used as
		learning features.
	</p>
	<p><a href="auto_optimizer">← Back to AUTO runs</a></p>
	<?php
		$has_learning = is_array($learning) && (
			(isset($learning["groups"]) && is_array($learning["groups"]) && count($learning["groups"]))
			|| (isset($learning["provenance"]["cases"]) && is_array($learning["provenance"]["cases"]) && count($learning["provenance"]["cases"]))
			|| (isset($learning["difficulty_model_scores"]) && is_array($learning["difficulty_model_scores"]) && count($learning["difficulty_model_scores"]))
		);
	?>
	<?php if (!$has_learning): ?>
		<div class="ao_l_formula">
			<p><strong>No learning data yet.</strong> Start a quick training run with <code>./omniopt_auto_meta --profile quick</code>.
			AUTO runs also append their measurements automatically.</p>
		</div>
	<?php else: ?>
		<?php
			$groups = isset($learning["groups"]) && is_array($learning["groups"]) ? $learning["groups"] : array();
			$best_by_group = isset($learning["best_model_by_group"]) && is_array($learning["best_model_by_group"]) ? $learning["best_model_by_group"] : array();
			$cases_all = isset($learning["provenance"]["cases"]) && is_array($learning["provenance"]["cases"]) ? $learning["provenance"]["cases"] : array();
			$real_runs = isset($learning["real_runs"]) && is_array($learning["real_runs"]) ? $learning["real_runs"] : array();
			$score_mode = isset($learning["score_mode"]) ? (string)$learning["score_mode"] : "best_so_far";
			$model_count = isset($learning["models"]) && is_array($learning["models"]) ? count($learning["models"]) : 0;
			$curve_count = 0;
			foreach ($cases_all as $case_for_count) {
				if (is_array($case_for_count) && isset($case_for_count["models"]) && is_array($case_for_count["models"])) {
					foreach ($case_for_count["models"] as $model_for_count) {
						if (is_array($model_for_count) && isset($model_for_count["curves"]) && is_array($model_for_count["curves"])) {
							$curve_count += count($model_for_count["curves"]);
						}
					}
				}
			}
			$score_formula = "\\mathrm{score}(g,m)=\\frac{1}{N}\\sum_{i=1}^{N}\\operatorname{norm}\\left(\\operatorname{AUC}(\\mathrm{best\\ so\\ far}_{i,m})\\right)";
			if ($score_mode === "final") {
				$score_formula = "\\mathrm{score}(g,m)=\\frac{1}{N}\\sum_{i=1}^{N}\\operatorname{norm}\\left(\\mathrm{final}_{i,m}\\right)";
			} elseif ($score_mode === "both") {
				$score_formula = "\\mathrm{score}(g,m)=\\frac{1}{2}\\left(\\mathrm{score}_{\\mathrm{final}}(g,m)+\\mathrm{score}_{\\mathrm{AUC}}(g,m)\\right)";
			}
		?>
		<div class="ao_l_hero">
			<div class="ao_l_stat"><span>Problem classes</span><strong><?php echo ao_l_escape((string)count($groups)); ?></strong></div>
			<div class="ao_l_stat"><span>Optimizers measured</span><strong><?php echo ao_l_escape((string)$model_count); ?></strong></div>
			<div class="ao_l_stat"><span>Measured curves</span><strong><?php echo ao_l_escape((string)$curve_count); ?></strong></div>
			<div class="ao_l_stat"><span>Real AUTO runs</span><strong><?php echo ao_l_escape((string)count($real_runs)); ?></strong></div>
			<div class="ao_l_stat"><span>Score mode</span><strong style="font-size:17px"><?php echo ao_l_escape($score_mode); ?></strong></div>
		</div>

		<h2>Selection score</h2>
		<div class="ao_l_formula">
			<h4>Applied once to every measured problem class · <?php echo ao_l_escape($score_mode); ?></h4>
			<div class="ao_l_math"><?php echo ao_l_escape("\\[" . $score_formula . "\\]"); ?></div>
		</div>

		<h2>Problem classes</h2>
		<div class="ao_l_grid">
		<?php foreach ($groups as $group => $model_scores): ?>
			<?php
				$group = (string)$group;
				$top_models = ao_l_top_models($model_scores, 6);
				$best_model = isset($best_by_group[$group]) ? (string)$best_by_group[$group] : (count($top_models) ? $top_models[0]["model"] : "—");
				$cases = ao_l_cases($learning, $group);
				$param_counts = array();
				$objective_counts = array();
				$runtimes = array();
				$difficulties = array();
				foreach ($cases as $case_for_group) {
					if (isset($case_for_group["parameter_features"]["n_parameters"])) {
						$param_counts[] = (float)$case_for_group["parameter_features"]["n_parameters"];
					}
					if (isset($case_for_group["result_behavior"]["n_objectives"])) {
						$objective_counts[] = (float)$case_for_group["result_behavior"]["n_objectives"];
					}
					if (isset($case_for_group["average_runtime_seconds"])) {
						$runtimes[] = (float)$case_for_group["average_runtime_seconds"];
					}
					if (isset($case_for_group["difficulty"])) {
						$difficulties[$case_for_group["difficulty"]] = true;
					}
				}
				$avg_params = count($param_counts) ? array_sum($param_counts) / count($param_counts) : null;
				$avg_objectives = count($objective_counts) ? array_sum($objective_counts) / count($objective_counts) : null;
				$avg_runtime = count($runtimes) ? array_sum($runtimes) / count($runtimes) : null;
			?>
			<article class="ao_l_card">
				<div class="ao_l_head">
					<div>
						<div class="ao_l_eyebrow">Measured problem class</div>
						<h3><?php echo ao_l_escape($group); ?></h3>
					</div>
					<span class="ao_l_best">★ <?php echo ao_l_escape($best_model); ?></span>
				</div>
				<div class="ao_l_meta">
					<span class="ao_l_chip"><?php echo $avg_params === null ? "params —" : ao_l_number($avg_params, 1) . " params"; ?></span>
					<span class="ao_l_chip alt"><?php echo $avg_objectives === null ? "objectives —" : ao_l_number($avg_objectives, 1) . " objectives"; ?></span>
					<span class="ao_l_chip warn"><?php echo $avg_runtime === null ? "runtime —" : ao_l_number($avg_runtime, 1) . " s avg"; ?></span>
					<?php foreach (array_keys($difficulties) as $difficulty): ?>
						<span class="ao_l_chip"><?php echo ao_l_escape($difficulty); ?></span>
					<?php endforeach; ?>
					<span class="ao_l_chip"><?php echo ao_l_escape((string)count($cases)); ?> case<?php echo count($cases) === 1 ? "" : "s"; ?></span>
					<?php
						$group_runs = 0;
						$group_seeds = array();
						foreach ($cases as $case_for_counts) {
							if (!isset($case_for_counts["models"]) || !is_array($case_for_counts["models"])) {
								continue;
							}
							foreach ($case_for_counts["models"] as $model_for_counts) {
								if (is_array($model_for_counts) && isset($model_for_counts["runs"]) && is_array($model_for_counts["runs"])) {
									$group_runs += count($model_for_counts["runs"]);
								}
								if (is_array($model_for_counts) && isset($model_for_counts["seeds"]) && is_array($model_for_counts["seeds"])) {
									foreach ($model_for_counts["seeds"] as $seed_for_counts) {
										$group_seeds[(string)$seed_for_counts] = true;
									}
								}
							}
						}
					?>
					<span class="ao_l_chip alt"><?php echo ao_l_escape((string)$group_runs); ?> runs</span>
					<span class="ao_l_chip alt"><?php echo ao_l_escape((string)count($group_seeds)); ?> seed<?php echo count($group_seeds) === 1 ? "" : "s"; ?></span>
				</div>
				<div class="ao_l_bars">
					<?php foreach ($top_models as $row): ?>
						<div class="ao_l_bar_row">
							<code><?php echo ao_l_escape($row["model"]); ?></code>
							<div class="ao_l_bar"><i style="width: <?php echo ao_l_width($row["score"]); ?>%"></i></div>
							<span><?php echo ao_l_escape(number_format($row["score"], 3)); ?></span>
						</div>
					<?php endforeach; ?>
				</div>
				<div class="ao_l_formula_grid">
					<?php $formula_shown = 0; foreach ($cases as $case_for_formula): ?>
						<?php if ($formula_shown >= 2 || !isset($case_for_formula["formula"]) || trim((string)$case_for_formula["formula"]) === "") { continue; } $formula_shown += 1; ?>
						<div class="ao_l_formula">
							<h4>Test problem · <?php echo ao_l_escape(isset($case_for_formula["case_id"]) ? $case_for_formula["case_id"] : ""); ?></h4>
							<div class="ao_l_math"><?php echo ao_l_escape("\\[" . $case_for_formula["formula"] . "\\]"); ?></div>
						</div>
					<?php endforeach; ?>
				</div>
				<?php $spark_models = array_slice($top_models, 0, 3); $spark_case = count($cases) ? $cases[0] : null; ?>
				<?php if ($spark_case !== null && count($spark_models)): ?>
					<div class="ao_l_curves">
						<?php foreach ($spark_models as $spark_model): ?>
							<?php $curve = ao_l_curve($spark_case, $spark_model["model"]); ?>
							<div class="ao_l_curve_row">
								<code><?php echo ao_l_escape($spark_model["model"]); ?></code>
								<?php if (count($curve)): ?>
									<?php echo ao_l_svg_curve($curve["values"], $curve["mode"]); ?>
								<?php else: ?>
									<span class="ao_l_muted">no curve yet</span>
								<?php endif; ?>
							</div>
						<?php endforeach; ?>
					</div>
				<?php endif; ?>
				<?php if (count($cases)): ?>
					<div class="ao_l_examples">
						<?php foreach (array_slice($cases, 0, 2) as $case_for_examples): ?>
							<?php ao_l_examples($case_for_examples); ?>
						<?php endforeach; ?>
					</div>
				<?php endif; ?>
			</article>
		<?php endforeach; ?>
		</div>

		<h2>Difficulty classes</h2>
		<?php $difficulty_scores = ao_l_difficulty_scores($learning); ?>
		<?php if (!count($difficulty_scores)): ?>
			<p class="ao_l_muted">No difficulty classes measured yet.</p>
		<?php else: ?>
			<table class="ao_l_table">
				<thead><tr><th>Difficulty</th><th>Best optimizer</th><th>Runner-up</th><th>Models measured</th><th>Top score</th></tr></thead>
				<tbody>
				<?php foreach ($difficulty_scores as $difficulty => $scores): ?>
					<?php $ranked = ao_l_top_models($scores, 3); ?>
					<tr>
						<td><strong><?php echo ao_l_escape($difficulty); ?></strong></td>
						<td><code><?php echo count($ranked) ? ao_l_escape($ranked[0]["model"]) : "—"; ?></code></td>
						<td><code><?php echo count($ranked) > 1 ? ao_l_escape($ranked[1]["model"]) : "—"; ?></code></td>
						<td><?php echo ao_l_escape((string)count($scores)); ?></td>
						<td><?php echo count($ranked) ? ao_l_escape(number_format($ranked[0]["score"], 3)) : "—"; ?></td>
					</tr>
				<?php endforeach; ?>
				</tbody>
			</table>
		<?php endif; ?>

		<h2>Stages</h2>
		<?php $stage_groups = ao_l_stage_scores($learning); ?>
		<?php if (!count($stage_groups)): ?>
			<p class="ao_l_muted">No stage measurements yet.</p>
		<?php else: ?>
			<table class="ao_l_table">
				<thead><tr><th>Stage</th><th>Problem class</th><th>Best optimizer</th><th>Score</th></tr></thead>
				<tbody>
				<?php foreach ($stage_groups as $stage => $group_scores): ?>
					<?php foreach ((array)$group_scores as $group => $scores): ?>
						<?php $ranked = ao_l_top_models($scores, 1); ?>
						<tr>
							<td><?php echo ao_l_escape($stage); ?></td>
							<td><?php echo ao_l_escape($group); ?></td>
							<td><code><?php echo count($ranked) ? ao_l_escape($ranked[0]["model"]) : "—"; ?></code></td>
							<td><?php echo count($ranked) ? ao_l_escape(number_format($ranked[0]["score"], 3)) : "—"; ?></td>
						</tr>
					<?php endforeach; ?>
				<?php endforeach; ?>
				</tbody>
			</table>
		<?php endif; ?>

		<h2>Recent real AUTO measurements</h2>
		<?php if (!count($real_runs)): ?>
			<?php if (count($cases_all)): ?>
				<p class="ao_l_muted">No real AUTO runs yet. Showing the measured training cases that already contributed to this learning file.</p>
				<table class="ao_l_table">
					<thead><tr><th>Case</th><th>Class</th><th>Difficulty</th><th>Models</th><th>Runs</th><th>Avg. runtime</th></tr></thead>
					<tbody>
					<?php foreach ($cases_all as $training_case): ?>
						<?php
							if (!is_array($training_case)) {
								continue;
							}
							$training_models = isset($training_case["models"]) && is_array($training_case["models"]) ? $training_case["models"] : array();
							$training_runs = 0;
							foreach ($training_models as $training_model) {
								if (is_array($training_model) && isset($training_model["runs"]) && is_array($training_model["runs"])) {
									$training_runs += count($training_model["runs"]);
								}
							}
						?>
						<tr>
							<td><code><?php echo ao_l_escape(isset($training_case["case_id"]) ? $training_case["case_id"] : ""); ?></code></td>
							<td><?php echo ao_l_escape(isset($training_case["auto_groups"]) && is_array($training_case["auto_groups"]) ? implode(", ", $training_case["auto_groups"]) : ""); ?></td>
							<td><?php echo ao_l_escape(isset($training_case["difficulty"]) ? $training_case["difficulty"] : ""); ?></td>
							<td><?php echo ao_l_escape((string)count($training_models)); ?></td>
							<td><?php echo ao_l_escape((string)$training_runs); ?></td>
							<td><?php echo ao_l_number(isset($training_case["average_runtime_seconds"]) ? $training_case["average_runtime_seconds"] : null, 1); ?> s</td>
						</tr>
					<?php endforeach; ?>
					</tbody>
				</table>
			<?php else: ?>
				<p class="ao_l_muted">No real AUTO runs contributed measurements yet.</p>
			<?php endif; ?>
		<?php else: ?>
			<table class="ao_l_table">
				<thead><tr><th>Updated</th><th>Selected model</th><th>Class</th><th>Difficulty</th><th>Trials</th><th>Quality</th><th>Run</th></tr></thead>
				<tbody>
				<?php foreach (array_slice(array_reverse($real_runs), 0, 25) as $run): ?>
					<?php if (!is_array($run)) { continue; } ?>
					<tr>
						<td><?php echo ao_l_escape(isset($run["updated_at"]) ? $run["updated_at"] : ""); ?></td>
						<td><code><?php echo ao_l_escape(isset($run["selected_model"]) ? $run["selected_model"] : ""); ?></code></td>
						<td><?php echo ao_l_escape(isset($run["labels"]) && is_array($run["labels"]) ? implode(", ", array_slice($run["labels"], 0, 3)) : ""); ?></td>
						<td><?php echo ao_l_escape(isset($run["difficulty"]) ? $run["difficulty"] : ""); ?></td>
						<td><?php echo ao_l_escape(isset($run["n_observations"]) ? (string)$run["n_observations"] : ""); ?></td>
						<td><?php echo ao_l_number(isset($run["quality"]) ? $run["quality"] : null, 3); ?></td>
						<td><code><?php echo ao_l_escape(isset($run["run_folder"]) ? $run["run_folder"] : ""); ?></code></td>
					</tr>
				<?php endforeach; ?>
				</tbody>
			</table>
		<?php endif; ?>
	<?php endif; ?>
</div>
<script>
	(function () {
		function renderFormulas() {
			if (!window.MathJax || typeof window.MathJax.typesetPromise !== "function") {
				return false;
			}
			var nodes = Array.prototype.slice.call(document.querySelectorAll(".ao_l_math"));
			if (!nodes.length) {
				return true;
			}
			try {
				window.MathJax.typesetPromise(nodes).catch(function (error) {
					console.warn("AUTO learning formula rendering failed:", error);
				});
				return true;
			} catch (error) {
				console.warn("AUTO learning formula rendering failed:", error);
				return false;
			}
		}
		if (renderFormulas()) {
			return;
		}
		var attempts = 0;
		var timer = window.setInterval(function () {
			attempts += 1;
			if (renderFormulas() || attempts >= 150) {
				window.clearInterval(timer);
			}
		}, 100);
	})();
</script>
<?php
	include("footer.php");
?>
