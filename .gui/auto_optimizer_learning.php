<?php
	require "_header_base.php";
	require __DIR__ . "/auto_optimizer_security.php";

	$tools_dir = __DIR__ . "/../.tools";
	$learning_file = ao_safe_tools_file("auto_optimizer_learning.json", $tools_dir, 67108864);
	$learning = ao_read_json_file($learning_file, 67108864);
	$meta_file = ao_safe_tools_file("meta_runs.jsonl", $tools_dir, 8388608);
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
			if (isset($catalog_group["formula"]) && trim((string)$catalog_group["formula"]) !== "") {
				$case_to_enrich["formula"] = $catalog_group["formula"];
			}
			if (isset($catalog_group["examples"]) && is_array($catalog_group["examples"]) && count($catalog_group["examples"])) {
				$case_to_enrich["examples"] = $catalog_group["examples"];
			}
			if (isset($catalog_group["formula_symbols"]) && is_array($catalog_group["formula_symbols"]) && count($catalog_group["formula_symbols"])) {
				$case_to_enrich["formula_symbols"] = $catalog_group["formula_symbols"];
			}
			if (isset($catalog_group["description"]) && trim((string)$catalog_group["description"]) !== "") {
				$case_to_enrich["description"] = $catalog_group["description"];
			} elseif (isset($catalog_group["title"]) && ($case_id === "simulation_3d" || !isset($case_to_enrich["description"]) || trim((string)$case_to_enrich["description"]) === "")) {
				$case_to_enrich["description"] = $catalog_group["title"];
			}
			if (isset($catalog_group["test_protocol"]) && is_array($catalog_group["test_protocol"]) && count($catalog_group["test_protocol"])) {
				$case_to_enrich["test_protocol"] = $catalog_group["test_protocol"];
			}
			$parameter_count = null;
			if (isset($catalog_group["parameters"]) && is_array($catalog_group["parameters"])) {
				$parameter_count = count($catalog_group["parameters"]);
			}
			$catalog_parameters = isset($catalog_group["parameters"]) ? ao_l_parameters_from_catalog($catalog_group["parameters"]) : array();
			$force_catalog_parameters = ($case_id === "simulation_3d");
			if ($parameter_count !== null && ($force_catalog_parameters || !isset($case_to_enrich["parameter_features"]["n_parameters"]))) {
				if (!isset($case_to_enrich["parameter_features"]) || !is_array($case_to_enrich["parameter_features"])) {
					$case_to_enrich["parameter_features"] = array();
				}
				$case_to_enrich["parameter_features"]["n_parameters"] = $parameter_count;
			}
			if (count($catalog_parameters) && ($force_catalog_parameters || !isset($case_to_enrich["parameter_features"]["parameters"]) || !is_array($case_to_enrich["parameter_features"]["parameters"]) || !count($case_to_enrich["parameter_features"]["parameters"]))) {
				$case_to_enrich["parameter_features"]["parameters"] = $catalog_parameters;
				$kinds = array();
				foreach ($catalog_parameters as $catalog_parameter) {
					$kind = isset($catalog_parameter["kind"]) ? (string)$catalog_parameter["kind"] : "unknown";
					$kinds[$kind] = isset($kinds[$kind]) ? $kinds[$kind] + 1 : 1;
				}
				$case_to_enrich["parameter_features"]["kinds"] = $kinds;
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


	function ao_l_model_curves(array $case, string $model): array {
		if (!is_array($case) || !isset($case["models"][$model]["curves"]) || !is_array($case["models"][$model]["curves"])) {
			return array();
		}
		$curves = array();
		foreach ($case["models"][$model]["curves"] as $run_curves) {
			if (!is_array($run_curves) || !count($run_curves)) {
				continue;
			}
			$first = $run_curves[0];
			if (is_array($first) && isset($first["best_so_far"]) && is_array($first["best_so_far"])) {
				$values = array();
				foreach ($first["best_so_far"] as $value) {
					if ((is_int($value) || is_float($value)) && (!is_float($value) || is_finite($value))) {
						$values[] = (float)$value;
					}
				}
				if (count($values)) {
					$curves[] = array(
						"values" => $values,
						"mode" => isset($first["mode"]) ? (string)$first["mode"] : "min",
					);
				}
			}
		}
		return $curves;
	}

	function ao_l_dom_id(string $value): string {
		$safe = preg_replace('/[^A-Za-z0-9_-]+/', '_', $value);
		return "ao_l_plot_" . trim((string)$safe, "_");
	}

	function ao_l_curve_mean_median(array $curves): array {
		$max_length = 0;
		foreach ($curves as $curve) {
			if (isset($curve["values"]) && is_array($curve["values"])) {
				$max_length = max($max_length, count($curve["values"]));
			}
		}
		$mean = array();
		$median = array();
		for ($index = 0; $index < $max_length; $index++) {
			$values = array();
			foreach ($curves as $curve) {
				if (isset($curve["values"][$index]) && is_numeric($curve["values"][$index]) && is_finite((float)$curve["values"][$index])) {
					$values[] = (float)$curve["values"][$index];
				}
			}
			if (!count($values)) {
				continue;
			}
			$mean[] = array_sum($values) / count($values);
			sort($values, SORT_NUMERIC);
			$middle = (int)floor(count($values) / 2);
			$median[] = count($values) % 2 === 0 ? ($values[$middle - 1] + $values[$middle]) / 2.0 : $values[$middle];
		}
		return array("mean" => $mean, "median" => $median);
	}

	function ao_l_plot_payload(array $case, array $models): array {
		$palette = array("#0ea5e9", "#8b5cf6", "#f97316", "#10b981", "#ef4444", "#64748b", "#eab308", "#ec4899");
		$traces = array();
		$mode = "min";
		$model_index = 0;
		foreach ($models as $model) {
			$model = (string)$model;
			$curves = ao_l_model_curves($case, $model);
			if (!count($curves)) {
				$model_index += 1;
				continue;
			}
			$color = $palette[$model_index % count($palette)];
			foreach ($curves as $run_index => $curve) {
				$values = $curve["values"];
				if (isset($curve["mode"]) && trim((string)$curve["mode"]) !== "") {
					$mode = (string)$curve["mode"];
				}
				$x = array();
				for ($index = 0; $index < count($values); $index++) {
					$x[] = $index + 1;
				}
				$traces[] = array(
					"type" => "scatter",
					"mode" => "lines",
					"name" => $model . " · run " . ($run_index + 1),
					"x" => $x,
					"y" => $values,
					"legendgroup" => $model,
					"showlegend" => false,
					"opacity" => 0.18,
					"line" => array("color" => $color, "width" => 1.2),
					"hovertemplate" => "%{y:.6g}<extra>" . ao_l_escape($model) . " run " . ($run_index + 1) . "</extra>",
					"meta" => array("kind" => "run", "model" => $model),
				);
			}
			$stats = ao_l_curve_mean_median($curves);
			$x = array();
			for ($index = 0; $index < count($stats["mean"]); $index++) {
				$x[] = $index + 1;
			}
			if (count($stats["mean"])) {
				$traces[] = array(
					"type" => "scatter",
					"mode" => "lines",
					"name" => $model . " · mean",
					"x" => $x,
					"y" => $stats["mean"],
					"legendgroup" => $model,
					"showlegend" => true,
					"line" => array("color" => $color, "width" => 3.0),
					"hovertemplate" => "%{y:.6g}<extra>" . ao_l_escape($model) . " mean</extra>",
					"meta" => array("kind" => "mean", "model" => $model),
				);
				$traces[] = array(
					"type" => "scatter",
					"mode" => "lines",
					"name" => $model . " · median",
					"x" => $x,
					"y" => $stats["median"],
					"legendgroup" => $model . "|median",
					"showlegend" => true,
					"visible" => "legendonly",
					"line" => array("color" => $color, "width" => 2.0, "dash" => "dash"),
					"hovertemplate" => "%{y:.6g}<extra>" . ao_l_escape($model) . " median</extra>",
					"meta" => array("kind" => "median", "model" => $model),
				);
			}
			$model_index += 1;
		}
		return array(
			"case_id" => isset($case["case_id"]) ? (string)$case["case_id"] : "",
			"traces" => $traces,
			"layout" => array(
				"xaxis" => array("title" => array("text" => "Evaluation"), "gridcolor" => "#e2e8f0", "zeroline" => false),
				"yaxis" => array("title" => array("text" => $mode === "max" ? "Best reward so far" : "Best loss so far"), "gridcolor" => "#e2e8f0", "zeroline" => false),
				"hovermode" => "x unified",
			),
			"mode" => $mode,
		);
	}
	function ao_l_group_case_ids($learning, string $group): array {
		$cases = array();
		if (!isset($learning["provenance"]["cases"]) || !is_array($learning["provenance"]["cases"])) {
			return $cases;
		}
		foreach ($learning["provenance"]["cases"] as $case) {
			if (!is_array($case) || !isset($case["case_id"], $case["auto_groups"]) || !is_array($case["auto_groups"])) {
				continue;
			}
			if (in_array($group, $case["auto_groups"], true)) {
				$cases[] = (string)$case["case_id"];
			}
		}
		return $cases;
	}

	function ao_l_score_value($scores, string $case_id, string $model): ?float {
		if (!is_array($scores) || !isset($scores[$case_id]) || !is_array($scores[$case_id]) || !isset($scores[$case_id][$model])) {
			return null;
		}
		$value = $scores[$case_id][$model];
		return is_numeric($value) ? (float)$value : null;
	}

	function ao_l_breakdown_used_value(?float $final, ?float $auc, string $score_mode): ?float {
		if ($score_mode === "final") {
			return $final;
		}
		if ($score_mode === "both") {
			if ($final !== null && $auc !== null) {
				return ($final + $auc) / 2.0;
			}
			return $final !== null ? $final : $auc;
		}
		return $auc;
	}

	function ao_l_breakdown_rank($case_scores, $case_auc_scores, string $case_id, string $model, string $score_mode): ?int {
		$models = array();
		foreach (array($case_scores, $case_auc_scores) as $source) {
			if (is_array($source) && isset($source[$case_id]) && is_array($source[$case_id])) {
				foreach ($source[$case_id] as $candidate => $_score) {
					$models[(string)$candidate] = true;
				}
			}
		}
		if (!count($models)) {
			return null;
		}
		$ranked = array();
		foreach (array_keys($models) as $candidate) {
			$used = ao_l_breakdown_used_value(
				ao_l_score_value($case_scores, $case_id, (string)$candidate),
				ao_l_score_value($case_auc_scores, $case_id, (string)$candidate),
				$score_mode
			);
			if ($used !== null) {
				$ranked[] = array("model" => (string)$candidate, "score" => $used);
			}
		}
		usort($ranked, function ($left, $right) {
			return $right["score"] <=> $left["score"];
		});
		$rank = 0;
		$position = 0;
		$last_score = null;
		foreach ($ranked as $row) {
			$position += 1;
			if ($last_score === null || abs($row["score"] - $last_score) > 1e-12) {
				$rank = $position;
				$last_score = $row["score"];
			}
			if ($row["model"] === $model) {
				return $rank;
			}
		}
		return null;
	}

	function ao_l_case_run_count($case, string $model): int {
		if (!is_array($case) || !isset($case["models"][$model]) || !is_array($case["models"][$model])) {
			return 0;
		}
		$info = $case["models"][$model];
		if (isset($info["runs"]) && is_array($info["runs"])) {
			return count($info["runs"]);
		}
		if (isset($info["seeds"]) && is_array($info["seeds"])) {
			return count($info["seeds"]);
		}
		return 0;
	}

	function ao_l_render_score_breakdown($learning, string $group, string $model, string $panel_id): void {
		$score_mode = isset($learning["score_mode"]) ? (string)$learning["score_mode"] : "best_so_far";
		$case_scores = isset($learning["case_scores"]) && is_array($learning["case_scores"]) ? $learning["case_scores"] : array();
		$case_auc_scores = isset($learning["case_auc_scores"]) && is_array($learning["case_auc_scores"]) ? $learning["case_auc_scores"] : array();
		$case_ids = ao_l_group_case_ids($learning, $group);
		$case_lookup = array();
		if (isset($learning["provenance"]["cases"]) && is_array($learning["provenance"]["cases"])) {
			foreach ($learning["provenance"]["cases"] as $case) {
				if (is_array($case) && isset($case["case_id"])) {
					$case_lookup[(string)$case["case_id"]] = $case;
				}
			}
		}
		$metric_label = $score_mode === "final" ? "final score" : ($score_mode === "both" ? "final + best-so-far" : "best-so-far AUC");
		$total = 0.0;
		$count = 0;
		echo "<div class='ao_l_score_breakdown' id='" . ao_l_escape($panel_id) . "' data-score-panel='" . ao_l_escape($panel_id) . "'>";
		echo "<div class='ao_l_score_reason'><strong>Why " . ao_l_escape($model) . " gets this score</strong>";
		echo "<p>Inside each case, all measured models are min-max normalised to 0..1. 1 is the best value in that case, 0 is the worst. The group score is the mean of the used case scores for " . ao_l_escape($model) . "; seeds are averaged before the cases are combined.</p></div>";
		$has_case_data = false;
		foreach ($case_ids as $case_id) {
			if (ao_l_score_value($case_scores, $case_id, $model) !== null || ao_l_score_value($case_auc_scores, $case_id, $model) !== null) {
				$has_case_data = true;
				break;
			}
		}
		if ($has_case_data) {
			echo "<div class='ao_l_score_table_wrap'><table class='ao_l_table ao_l_score_table'><thead><tr><th>Case</th><th>Best so far</th><th>Final</th><th>Used</th><th>Rank</th><th>Runs</th></tr></thead><tbody>";
			foreach ($case_ids as $case_id) {
				$final = ao_l_score_value($case_scores, $case_id, $model);
				$auc = ao_l_score_value($case_auc_scores, $case_id, $model);
				$used = ao_l_breakdown_used_value($final, $auc, $score_mode);
				$rank = ao_l_breakdown_rank($case_scores, $case_auc_scores, $case_id, $model, $score_mode);
				$runs = isset($case_lookup[$case_id]) ? ao_l_case_run_count($case_lookup[$case_id], $model) : 0;
				echo "<tr><td><code>" . ao_l_escape($case_id) . "</code></td>";
				echo "<td>" . ($auc === null ? "<span class='ao_l_muted'>—</span>" : ao_l_escape(number_format($auc, 3))) . "</td>";
				echo "<td>" . ($final === null ? "<span class='ao_l_muted'>—</span>" : ao_l_escape(number_format($final, 3))) . "</td>";
				echo "<td>" . ($used === null ? "<span class='ao_l_muted'>—</span>" : "<strong>" . ao_l_escape(number_format($used, 3)) . "</strong>") . "</td>";
				echo "<td>" . ($rank === null ? "<span class='ao_l_muted'>—</span>" : "#" . ao_l_escape((string)$rank)) . "</td>";
				echo "<td>" . ao_l_escape((string)$runs) . "</td></tr>";
				if ($used !== null) {
					$total += $used;
					$count += 1;
				}
			}
			echo "</tbody></table></div>";
		} else {
			echo "<p class='ao_l_score_missing'>This learning file has no per-case score curves for this class, so the old per-case table would only show dashes. The group score is aggregate-only. The table below shows the data that does exist: the normalized group score, measured runs and rank.</p>";
			$group_metric_scores = isset($learning["groups_by_metric"][$score_mode][$group]) && is_array($learning["groups_by_metric"][$score_mode][$group]) ? $learning["groups_by_metric"][$score_mode][$group] : (isset($learning["groups"][$group]) && is_array($learning["groups"][$group]) ? $learning["groups"][$group] : array());
			$group_ranks = ao_l_score_rank_map($group_metric_scores);
			$group_evidence = isset($learning["group_evidence"][$group]) && is_array($learning["group_evidence"][$group]) ? $learning["group_evidence"][$group] : array();
			arsort($group_metric_scores);
			echo "<div class='ao_l_score_table_wrap'><table class='ao_l_table ao_l_score_table'><thead><tr><th>Model</th><th>Group score</th><th>Runs</th><th>Rank</th></tr></thead><tbody>";
			foreach ($group_metric_scores as $group_model => $group_model_score) {
				$group_model = (string)$group_model;
				$group_runs = isset($group_evidence[$group_model]) && is_numeric($group_evidence[$group_model]) ? (int)$group_evidence[$group_model] : 0;
				echo "<tr><td><code>" . ao_l_escape($group_model) . "</code></td><td>" . ao_l_escape(number_format((float)$group_model_score, 3)) . "</td><td>" . ao_l_escape((string)$group_runs) . "</td><td>" . (isset($group_ranks[$group_model]) ? "#" . ao_l_escape((string)$group_ranks[$group_model]) : "—") . "</td></tr>";
			}
			echo "</tbody></table></div>";
		}
		$group_score = null;
		if (isset($learning["groups_by_metric"][$score_mode][$group][$model]) && is_numeric($learning["groups_by_metric"][$score_mode][$group][$model])) {
			$group_score = (float)$learning["groups_by_metric"][$score_mode][$group][$model];
		} elseif (isset($learning["groups"][$group][$model]) && is_numeric($learning["groups"][$group][$model])) {
			$group_score = (float)$learning["groups"][$group][$model];
		}
		echo "<p class='ao_l_score_takeaway'><strong>Group score</strong> ";
		if ($count === 0) {
			echo $group_score === null ? "not available" : ao_l_escape(number_format($group_score, 3));
			echo ". No per-case scores are available for this group in the current learning file; the aggregate group score comes from the learning data. Add case measurements to unlock the full breakdown.</p>";
		} else {
			echo $group_score === null ? "not available" : ao_l_escape(number_format($group_score, 3));
			echo " from the mean of " . ao_l_escape((string)$count) . " used case score" . ($count === 1 ? "" : "s") . " (" . ao_l_escape($metric_label) . "). ";
			echo "Rank #1 means the model was the best measured model in that case.</p>";
		}
		echo "</div>";
	}

	function ao_l_radar_payload($learning, string $group): array {
		$groups = isset($learning["groups"]) && is_array($learning["groups"]) ? $learning["groups"] : array();
		$groups_by_metric = isset($learning["groups_by_metric"]) && is_array($learning["groups_by_metric"]) ? $learning["groups_by_metric"] : array();
		$score_mode = isset($learning["score_mode"]) ? (string)$learning["score_mode"] : "best_so_far";
		$metric_scores = isset($groups_by_metric[$score_mode][$group]) && is_array($groups_by_metric[$score_mode][$group]) ? $groups_by_metric[$score_mode][$group] : (isset($groups[$group]) && is_array($groups[$group]) ? $groups[$group] : array());
		$models = array_keys($metric_scores);
		usort($models, function ($left, $right) use ($metric_scores) {
			return ($metric_scores[$right] ?? 0) <=> ($metric_scores[$left] ?? 0);
		});
		$models = array_slice($models, 0, 6);
		$stage_groups = isset($learning["stage_groups"]) && is_array($learning["stage_groups"]) ? $learning["stage_groups"] : array();
		$stage_labels = array_keys($stage_groups);
		$early_stage = count($stage_labels) ? (string)$stage_labels[0] : "";
		$late_stage = count($stage_labels) ? (string)$stage_labels[count($stage_labels) - 1] : "";
		$evidence = isset($learning["group_evidence"][$group]) && is_array($learning["group_evidence"][$group]) ? $learning["group_evidence"][$group] : array();
		$max_evidence = count($evidence) ? max(array_map("floatval", array_values($evidence))) : 0.0;
		$palette = array(
			array("#0ea5e9", "rgba(14,165,233,0.13)"),
			array("#8b5cf6", "rgba(139,92,246,0.13)"),
			array("#f97316", "rgba(249,115,22,0.13)"),
			array("#10b981", "rgba(16,185,129,0.13)"),
			array("#ef4444", "rgba(239,68,68,0.13)"),
			array("#64748b", "rgba(100,116,139,0.13)"),
		);
		$labels = array("Best so far", "Final", "Early", "Late", "Evidence");
		$traces = array();
		$max_quality = 0.0;
		$model_index = 0;
		foreach ($models as $model) {
			$model = (string)$model;
			$best = isset($groups_by_metric["best_so_far"][$group][$model]) && is_numeric($groups_by_metric["best_so_far"][$group][$model]) ? (float)$groups_by_metric["best_so_far"][$group][$model] : 0.0;
			$final = isset($groups_by_metric["final"][$group][$model]) && is_numeric($groups_by_metric["final"][$group][$model]) ? (float)$groups_by_metric["final"][$group][$model] : 0.0;
			$early = $early_stage !== "" && isset($stage_groups[$early_stage][$group][$model]) && is_numeric($stage_groups[$early_stage][$group][$model]) ? (float)$stage_groups[$early_stage][$group][$model] : 0.0;
			$late = $late_stage !== "" && isset($stage_groups[$late_stage][$group][$model]) && is_numeric($stage_groups[$late_stage][$group][$model]) ? (float)$stage_groups[$late_stage][$group][$model] : 0.0;
			$run_count = isset($evidence[$model]) ? (float)$evidence[$model] : 0.0;
			$evidence_score = $max_evidence > 0.0 ? $run_count / $max_evidence : 0.0;
			$values = array(
				max(0.0, min(1.0, $best)),
				max(0.0, min(1.0, $final)),
				max(0.0, min(1.0, $early)),
				max(0.0, min(1.0, $late)),
				max(0.0, min(1.0, $evidence_score)),
			);
			$max_quality = max($max_quality, $values[0], $values[1], $values[2], $values[3]);
			$theta = $labels;
			$radius = $values;
			$theta[] = $labels[0];
			$radius[] = $values[0];
			$color = $palette[$model_index % count($palette)];
			$traces[] = array(
				"type" => "scatterpolar",
				"r" => $radius,
				"theta" => $theta,
				"fill" => "toself",
				"fillcolor" => $color[1],
				"name" => $model,
				"line" => array("color" => $color[0], "width" => 2),
				"hovertemplate" => "%{theta}: %{r:.3f}<extra>" . ao_l_escape($model) . "</extra>",
			);
			$model_index += 1;
		}
		if ($max_quality <= 0.0) {
			$traces = array();
		}
		return array(
			"kind" => "polar",
			"traces" => $traces,
			"layout" => array(
				"polar" => array(
					"radialaxis" => array("range" => array(0, 1), "tickvals" => array(0, 0.5, 1), "tickfont" => array("size" => 10), "gridcolor" => "#e2e8f0"),
					"angularaxis" => array("tickfont" => array("size" => 11), "gridcolor" => "#e2e8f0"),
				),
			),
		);
	}
	function ao_l_score_rank_map($scores): array {
		$ranked = array();
		foreach ($scores as $model => $score) {
			if (is_numeric($score)) {
				$ranked[(string)$model] = (float)$score;
			}
		}
		arsort($ranked);
		$ranks = array();
		$rank = 0;
		$position = 0;
		$last_score = null;
		foreach ($ranked as $model => $score) {
			$position += 1;
			if ($last_score === null || abs($score - $last_score) > 1e-12) {
				$rank = $position;
				$last_score = $score;
			}
			$ranks[(string)$model] = $rank;
		}
		return $ranks;
	}

	function ao_l_algorithm_rows($groups, $learning): array {
		$stage_groups = isset($learning["stage_groups"]) && is_array($learning["stage_groups"]) ? $learning["stage_groups"] : array();
		$stage_labels = array_keys($stage_groups);
		$early_stage = count($stage_labels) ? (string)$stage_labels[0] : "";
		$late_stage = count($stage_labels) ? (string)$stage_labels[count($stage_labels) - 1] : "";
		$evidence = isset($learning["group_evidence"]) && is_array($learning["group_evidence"]) ? $learning["group_evidence"] : array();
		$rows = array();
		foreach ($groups as $group => $scores) {
			if (!is_array($scores)) {
				continue;
			}
			$group = (string)$group;
			$ranks = ao_l_score_rank_map($scores);
			foreach ($scores as $model => $score) {
				if (!is_numeric($score)) {
					continue;
				}
				$model = (string)$model;
				if (!isset($rows[$model])) {
					$rows[$model] = array("model" => $model, "groups" => array(), "evidence_total" => 0);
				}
				$runs = isset($evidence[$group][$model]) && is_numeric($evidence[$group][$model]) ? (int)$evidence[$group][$model] : 0;
				$early = $early_stage !== "" && isset($stage_groups[$early_stage][$group][$model]) && is_numeric($stage_groups[$early_stage][$group][$model]) ? (float)$stage_groups[$early_stage][$group][$model] : null;
				$late = $late_stage !== "" && isset($stage_groups[$late_stage][$group][$model]) && is_numeric($stage_groups[$late_stage][$group][$model]) ? (float)$stage_groups[$late_stage][$group][$model] : null;
				$rows[$model]["groups"][$group] = array(
					"group" => $group,
					"score" => (float)$score,
					"rank" => isset($ranks[$model]) ? $ranks[$model] : null,
					"early" => $early,
					"late" => $late,
					"runs" => $runs,
				);
				$rows[$model]["evidence_total"] += $runs;
			}
		}
		foreach ($rows as $model => $row) {
			$group_rows = $row["groups"];
			uasort($group_rows, function ($left, $right) {
				return $right["score"] <=> $left["score"];
			});
			$rows[$model]["groups"] = $group_rows;
			$best = reset($group_rows);
			$rows[$model]["best_group"] = $best["group"];
			$rows[$model]["best_score"] = $best["score"];
			$scores = array_map(function ($entry) { return $entry["score"]; }, array_values($group_rows));
			$rows[$model]["avg_score"] = count($scores) ? array_sum($scores) / count($scores) : 0.0;
			$rows[$model]["when"] = ao_l_algorithm_when($rows[$model]);
		}
		uasort($rows, function ($left, $right) {
			if (abs($left["avg_score"] - $right["avg_score"]) > 1e-12) {
				return $right["avg_score"] <=> $left["avg_score"];
			}
			return $right["evidence_total"] <=> $left["evidence_total"];
		});
		return $rows;
	}

	function ao_l_algorithm_when(array $row): string {
		$best = $row["best_group"];
		$best_score = (float)$row["best_score"];
		$best_entry = $row["groups"][$best];
		$runs = (int)$row["evidence_total"];
		$class_count = count($row["groups"]);
		$early = $best_entry["early"];
		$late = $best_entry["late"];
		$parts = array();
		if ($best_score >= 0.75) {
			$parts[] = "Measured best or near-best on " . str_replace("_", " ", $best) . " (score " . number_format($best_score, 3) . ").";
		} elseif ($best_score >= 0.5) {
			$parts[] = "Competitive on " . str_replace("_", " ", $best) . " (score " . number_format($best_score, 3) . "), but not the leader.";
		} else {
			$parts[] = "Not the best measured choice on " . str_replace("_", " ", $best) . " (score " . number_format($best_score, 3) . ").";
		}
		$stage_entry = null;
		foreach ($row["groups"] as $candidate_entry) {
			if ($candidate_entry["early"] !== null && $candidate_entry["late"] !== null) {
				$stage_entry = $candidate_entry;
				break;
			}
		}
		if ($stage_entry !== null) {
			$stage_group = str_replace("_", " ", $stage_entry["group"]);
			$stage_early = (float)$stage_entry["early"];
			$stage_late = (float)$stage_entry["late"];
			if ($stage_early >= $stage_late + 0.08) {
				$parts[] = "On " . $stage_group . " it reached good values early and lost ground late, so it fits short budgets.";
			} elseif ($stage_late >= $stage_early + 0.08) {
				$parts[] = "On " . $stage_group . " it started slower and improved late, so it needs a larger budget.";
			} elseif ($stage_early >= 0.6 && $stage_late >= 0.6) {
				$parts[] = "On " . $stage_group . " it was strong in both the early and late stages.";
			}
		}
		$parts[] = "Evidence: " . $runs . " measured run" . ($runs === 1 ? "" : "s") . " across " . $class_count . " problem class" . ($class_count === 1 ? "" : "es") . ".";
		return implode(" ", $parts);
	}

	function ao_l_algorithm_reason(array $entry): string {
		$score = (float)$entry["score"];
		$rank = $entry["rank"];
		$early = $entry["early"];
		$late = $entry["late"];
		$runs = (int)$entry["runs"];
		if ($rank === 1) {
			return "best measured in this class";
		}
		if ($early !== null && $late !== null && $early >= $late + 0.08) {
			return "strong early, weaker late";
		}
		if ($early !== null && $late !== null && $late >= $early + 0.08) {
			return "slow start, stronger late";
		}
		if ($runs > 0 && $runs < 3) {
			return "only " . $runs . " run" . ($runs === 1 ? "" : "s") . ", weak evidence";
		}
		if ($score >= 0.6) {
			return "close to the class leader";
		}
		return "below the class leader";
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
				echo "<a class='ao_l_example_link' href='" . ao_l_escape($url) . "' data-lightbox='" . ao_l_escape($title) . "' aria-label='Open " . ao_l_escape($title) . " larger'>";
				echo "<img src='" . ao_l_escape($url) . "' alt='" . ao_l_escape($title) . "' loading='lazy'>";
				echo "</a>";
			}
			if ($text !== "") {
				echo "<pre>" . ao_l_escape($text) . "</pre>";
			}
			echo "<figcaption><strong>" . ao_l_escape($title) . "</strong> <span>" . ao_l_escape($kind) . "</span>";
			if ($url !== "" && ($kind === "image" || $kind === "plot")) {
				echo " <span class='ao_l_zoom_hint'>click to enlarge</span>";
			}
			echo "</figcaption>";
			echo "</figure>";
		}
	}

	function ao_l_parameters_from_catalog($rows): array {
		$parameters = array();
		if (!is_array($rows)) {
			return $parameters;
		}
		foreach ($rows as $tokens) {
			if (!is_array($tokens) || !count($tokens)) {
				continue;
			}
			$name = (string)$tokens[0];
			$kind = isset($tokens[1]) ? strtolower((string)$tokens[1]) : "unknown";
			$parameter = array("name" => $name, "kind" => $kind);
			if ($kind === "range" && count($tokens) >= 4) {
				$parameter["lower"] = (float)$tokens[2];
				$parameter["upper"] = (float)$tokens[3];
				$parameter["value_type"] = isset($tokens[4]) ? strtolower((string)$tokens[4]) : "float";
				if (isset($tokens[5])) {
					$parameter["log_scale"] = strtolower((string)$tokens[5]) === "true";
				}
			} elseif ($kind === "choice") {
				$parameter["values"] = array_map("strval", array_slice($tokens, 2));
				$parameter["value_count"] = count($parameter["values"]);
			}
			$parameters[] = $parameter;
		}
		return $parameters;
	}

	function ao_l_param_number($value): string {
		if (!is_int($value) && !is_float($value) && !(is_string($value) && is_numeric($value))) {
			return "—";
		}
		$number = (float)$value;
		if (!is_finite($number)) {
			return "—";
		}
		$absolute = abs($number);
		if (($absolute > 0.0 && $absolute < 0.001) || $absolute >= 10000.0) {
			return sprintf("%.3g", $number);
		}
		$text = number_format($number, 5, ".", "");
		$text = rtrim(rtrim($text, "0"), ".");
		return $text === "" || $text === "-0" ? "0" : $text;
	}

	function ao_l_param_bounds_text(array $param): string {
		$kind = isset($param["kind"]) ? strtolower((string)$param["kind"]) : "unknown";
		if ($kind === "range") {
			$left = isset($param["lower"]) ? ao_l_param_number($param["lower"]) : "?";
			$right = isset($param["upper"]) ? ao_l_param_number($param["upper"]) : "?";
			$type = isset($param["value_type"]) ? (string)$param["value_type"] : "float";
			return $left . " … " . $right . " (" . $type . ")";
		}
		if ($kind === "choice") {
			$values = isset($param["values"]) && is_array($param["values"]) ? $param["values"] : array();
			if (count($values)) {
				return implode(" | ", array_map("strval", $values));
			}
			return (isset($param["value_count"]) ? (string)$param["value_count"] : "?") . " choices";
		}
		return isset($param["kind"]) ? (string)$param["kind"] : "unknown";
	}

	function ao_l_param_value_text($value): string {
		if (is_int($value) || is_float($value) || (is_string($value) && is_numeric($value))) {
			return ao_l_param_number($value);
		}
		return ao_l_escape((string)$value);
	}

	function ao_l_model_best_parameters(array $case, string $model): array {
		$models = isset($case["models"]) && is_array($case["models"]) ? $case["models"] : array();
		if (!isset($models[$model]) || !is_array($models[$model])) {
			return array();
		}
		$model_data = $models[$model];
		$runs = isset($model_data["runs"]) && is_array($model_data["runs"]) ? $model_data["runs"] : array();
		$final = isset($model_data["final"]) && is_array($model_data["final"]) ? $model_data["final"] : array();
		$modes = isset($case["result_behavior"]["modes"]) && is_array($case["result_behavior"]["modes"]) ? $case["result_behavior"]["modes"] : array("min");
		$mode = isset($modes[0]) ? (string)$modes[0] : "min";
		$best_index = -1;
		$best_value = null;
		foreach ($runs as $index => $run) {
			$values = isset($final[$index]) && is_array($final[$index]) ? $final[$index] : array();
			$value = isset($values[0]) && is_numeric($values[0]) ? (float)$values[0] : null;
			if ($value === null) {
				continue;
			}
			if ($best_value === null || ($mode === "max" ? $value > $best_value : $value < $best_value)) {
				$best_value = $value;
				$best_index = (int)$index;
			}
		}
		if ($best_index < 0 && count($runs)) {
			$best_index = 0;
		}
		if ($best_index < 0 || !isset($runs[$best_index]["best_parameters"]) || !is_array($runs[$best_index]["best_parameters"])) {
			return array();
		}
		$best_parameters = $runs[$best_index]["best_parameters"];
		if (isset($best_parameters[0]) && is_array($best_parameters[0])) {
			return $best_parameters[0];
		}
		return is_array($best_parameters) ? $best_parameters : array();
	}

	function ao_l_model_layers(array $case): array {
		$summary = "";
		if (isset($case["examples"]) && is_array($case["examples"])) {
			foreach ($case["examples"] as $example) {
				if (is_array($example) && isset($example["kind"], $example["text"]) && (string)$example["kind"] === "model_summary" && trim((string)$example["text"]) !== "") {
					$summary = (string)$example["text"];
					break;
				}
			}
		}
		$parameters = isset($case["parameter_features"]["parameters"]) && is_array($case["parameter_features"]["parameters"]) ? $case["parameter_features"]["parameters"] : array();
		$parameter_lookup = array();
		foreach ($parameters as $parameter) {
			if (is_array($parameter) && isset($parameter["name"])) {
				$parameter_lookup[strtolower((string)$parameter["name"])] = $parameter;
			}
		}
		$aliases = array(
			"sequence length" => "seq_len",
			"learning rate" => "learning_rate",
			"image size" => "imgsz",
			"number of epochs" => "epochs",
			"batch size" => "batch_size",
			"weight decay" => "weight_decay",
			"top p" => "top_p",
			"latent dimension" => "latent_dim",
			"vocab size" => "vocab_size",
			"number of layers" => "layers",
			"hidden size" => "hidden",
			"dropout rate" => "dropout",
			"regularization" => "regularization"
		);
		$layers = array();
		$add_layer = function (string $label, string $value) use (&$layers, $parameter_lookup, $aliases): void {
			$haystack = strtolower($label . " " . $value);
			$matched = array();
			foreach ($parameter_lookup as $name => $parameter) {
				if ($name !== "" && strpos($haystack, $name) !== false) {
					$matched[$name] = $parameter;
				}
			}
			foreach ($aliases as $alias => $name) {
				if (strpos($haystack, $alias) !== false && isset($parameter_lookup[$name]) && !isset($matched[$name])) {
					$matched[$name] = $parameter_lookup[$name];
				}
			}
			if (!count($matched) && preg_match('/(configurable|tunable|range|choice|\.\.)/i', $value)) {
				foreach ($parameter_lookup as $name => $parameter) {
					if (strpos(strtolower($label), $name) !== false) {
						$matched[$name] = $parameter;
					}
				}
			}
			$layers[] = array("label" => $label, "value" => $value, "params" => array_values($matched));
		};
		if ($summary !== "") {
			foreach (preg_split('/\r?\n/', trim($summary)) as $line) {
				$line = trim($line);
				if ($line === "") {
					continue;
				}
				if (strpos($line, "->") !== false) {
					$prefix = "";
					if (strpos($line, ":") !== false) {
						list($prefix, $line) = explode(":", $line, 2);
						$prefix = trim($prefix);
					}
					$parts = array_values(array_filter(array_map("trim", explode("->", $line)), function ($part) {
						return $part !== "";
					}));
					$part_count = count($parts);
					foreach ($parts as $index => $part) {
						if (strpos($part, ":") !== false) {
							list($label, $value) = explode(":", $part, 2);
							$add_layer(trim($label), trim($value));
						} else {
							$label = $index === 0 ? "Input" : ($index === $part_count - 1 ? "Output" : "Layer " . $index);
							$add_layer($label, $part);
						}
					}
					if ($prefix !== "") {
						array_unshift($layers, array("label" => "Model", "value" => $prefix, "params" => array()));
					}
				} elseif (strpos($line, ":") !== false) {
					list($label, $value) = explode(":", $line, 2);
					$add_layer(trim($label), trim($value));
				} else {
					$add_layer("Model", $line);
				}
			}
		}
		if (!count($layers)) {
			$count = isset($case["parameter_features"]["n_parameters"]) ? (int)$case["parameter_features"]["n_parameters"] : count($parameters);
			$layers[] = array("label" => "Input", "value" => $count . " tunable dimensions", "params" => array());
			$layers[] = array("label" => "Model / objective", "value" => isset($case["description"]) ? (string)$case["description"] : "black-box model", "params" => array_values($parameter_lookup));
			$layers[] = array("label" => "Output", "value" => (isset($case["result_behavior"]["n_objectives"]) ? (int)$case["result_behavior"]["n_objectives"] : 1) . " objective(s)", "params" => array());
		}
		return $layers;
	}

	function ao_l_render_model_structure(array $case): void {
		$layers = ao_l_model_layers($case);
		echo "<div class='ao_l_anatomy ao_l_structure_panel'>";
		echo "<h4>Model summary</h4>";
		echo "<div class='ao_l_summary_wrap'>";
		echo "<table class='ao_l_table ao_l_model_summary'>";
		echo "<thead><tr><th>#</th><th>Layer</th><th>Details</th><th>Tunable</th></tr></thead><tbody>";
		foreach ($layers as $index => $layer) {
			$has_params = isset($layer["params"]) && is_array($layer["params"]) && count($layer["params"]);
			echo "<tr" . ($has_params ? " class='tunable'" : "") . ">";
			echo "<td class='ao_l_summary_index'>" . ao_l_escape((string)($index + 1)) . "</td>";
			echo "<td class='ao_l_summary_name'>" . ao_l_escape(isset($layer["label"]) ? $layer["label"] : "Layer") . "</td>";
			echo "<td class='ao_l_summary_detail'>" . ao_l_escape(isset($layer["value"]) ? $layer["value"] : "") . "</td>";
			echo "<td class='ao_l_summary_params'>";
			if ($has_params) {
				foreach ($layer["params"] as $parameter) {
					echo "<span class='ao_l_summary_param' title='" . ao_l_escape(ao_l_param_bounds_text($parameter)) . "'>" . ao_l_escape((string)$parameter["name"]) . "</span>";
				}
			} else {
				echo "<span class='ao_l_muted'>—</span>";
			}
			echo "</td>";
			echo "</tr>";
		}
		echo "</tbody></table>";
		echo "</div>";
		echo "</div>";
	}
	function ao_l_render_parameter_space(array $case, array $top_models, array $evidence = array()): void {
		$parameters = isset($case["parameter_features"]["parameters"]) && is_array($case["parameter_features"]["parameters"]) ? $case["parameter_features"]["parameters"] : array();
		if (!count($parameters)) {
			return;
		}
		$models = $top_models;
		$parameter_rows = array();
		$missing_rows = array();
		foreach ($models as $model_row) {
			$model = isset($model_row["model"]) ? (string)$model_row["model"] : "";
			$best_parameters = ao_l_model_best_parameters($case, $model);
			if (count($best_parameters)) {
				$parameter_rows[] = array(
					"model" => $model,
					"score" => isset($model_row["score"]) && is_numeric($model_row["score"]) ? (float)$model_row["score"] : null,
					"best" => $best_parameters,
				);
			} else {
				$missing_rows[] = $model;
			}
		}
		echo "<div class='ao_l_anatomy ao_l_param_panel'>";
		echo "<h4>" . (count($models) ? "Best observed values" : "Parameter bounds") . "</h4>";
		if (count($models) && !count($parameter_rows)) {
			echo "<p class='ao_l_muted'>No per-case parameter values are present in this learning file for this class. Showing the aggregate score evidence instead. Run the class with per-case measurements to fill the parameter values.</p>";
			echo "<div class='ao_l_param_table_wrap'><table class='ao_l_table ao_l_param_table ao_l_param_table_wide'>";
			echo "<thead><tr><th>Model</th><th>Group score</th><th>Runs</th><th>Rank</th></tr></thead><tbody>";
			$rank = 0;
			$position = 0;
			$last_score = null;
			foreach ($models as $model_row) {
				$position += 1;
				$score = isset($model_row["score"]) && is_numeric($model_row["score"]) ? (float)$model_row["score"] : null;
				if ($last_score === null || ($score !== null && abs($score - $last_score) > 1e-12)) {
					$rank = $position;
					$last_score = $score;
				}
				$model = isset($model_row["model"]) ? (string)$model_row["model"] : "";
				$runs = isset($evidence[$model]) && is_numeric($evidence[$model]) ? (int)$evidence[$model] : 0;
				echo "<tr><td class='ao_l_model_cell'><code>" . ao_l_escape($model) . "</code></td>";
				echo "<td class='ao_l_param_cell'>" . ($score === null ? "<span class='ao_l_muted'>—</span>" : ao_l_escape(number_format($score, 3))) . "</td>";
				echo "<td class='ao_l_param_cell'>" . ao_l_escape((string)$runs) . "</td>";
				echo "<td class='ao_l_param_cell'>#" . ao_l_escape((string)$rank) . "</td></tr>";
			}
			echo "</tbody></table></div>";
			echo "</div>";
			return;
		}
		echo "<div class='ao_l_param_table_wrap'><table class='ao_l_table ao_l_param_table ao_l_param_table_wide'>";
		echo "<thead><tr><th>Model</th>";
		foreach ($parameters as $parameter) {
			if (!is_array($parameter)) {
				continue;
			}
			$name = isset($parameter["name"]) ? (string)$parameter["name"] : "?";
			$kind = isset($parameter["kind"]) ? strtolower((string)$parameter["kind"]) : "unknown";
			echo "<th class='ao_l_param_header'><code>" . ao_l_escape($name) . "</code>";
			echo "<span class='ao_l_param_header_bounds'>" . ao_l_escape(ao_l_param_bounds_text($parameter)) . "</span>";
			echo "<span class='ao_l_param_kind'>" . ao_l_escape($kind) . "</span></th>";
		}
		echo "</tr></thead><tbody>";
		if (!count($models)) {
			echo "<tr><td class='ao_l_model_cell'><strong>Bounds</strong></td>";
			foreach ($parameters as $parameter) {
				if (!is_array($parameter)) {
					continue;
				}
				echo "<td class='ao_l_param_cell ao_l_param_bounds_cell'>" . ao_l_escape(ao_l_param_bounds_text($parameter)) . "</td>";
			}
			echo "</tr>";
		} else {
			foreach ($parameter_rows as $model_row) {
				$model = $model_row["model"];
				$score = $model_row["score"];
				$best_parameters = $model_row["best"];
				echo "<tr><td class='ao_l_model_cell'><code>" . ao_l_escape($model) . "</code>";
				if ($score !== null) {
					echo "<span class='ao_l_param_score'>score " . ao_l_escape(number_format($score, 3)) . "</span>";
				}
				echo "</td>";
				foreach ($parameters as $parameter) {
					if (!is_array($parameter)) {
						continue;
					}
					$name = isset($parameter["name"]) ? (string)$parameter["name"] : "?";
					$kind = isset($parameter["kind"]) ? strtolower((string)$parameter["kind"]) : "unknown";
					$value = array_key_exists($name, $best_parameters) ? $best_parameters[$name] : null;
					echo "<td class='ao_l_param_cell'>";
					if ($value === null) {
						echo "<span class='ao_l_muted'>—</span>";
					} elseif ($kind === "range" && is_numeric($value) && isset($parameter["lower"], $parameter["upper"]) && is_numeric($parameter["lower"]) && is_numeric($parameter["upper"])) {
						$lower = (float)$parameter["lower"];
						$upper = (float)$parameter["upper"];
						$percent = $upper > $lower ? ((float)$value - $lower) / ($upper - $lower) * 100.0 : 50.0;
						$percent = max(0.0, min(100.0, $percent));
						echo "<span class='ao_l_param_value'>" . ao_l_param_value_text($value) . "</span>";
						echo "<span class='ao_l_meter'><i style='left:" . number_format($percent, 2, ".", "") . "%'></i></span>";
					} else {
						echo "<span class='ao_l_param_value'>" . ao_l_param_value_text($value) . "</span>";
					}
					echo "</td>";
				}
				echo "</tr>";
			}
		}
		echo "</tbody></table></div>";
		if (count($missing_rows)) {
			echo "<p class='ao_l_muted'>No per-case parameter values for: " . ao_l_escape(implode(", ", $missing_rows)) . ".</p>";
		}
		echo "</div>";
	}

	function ao_l_strength_matrix_payload($learning, array $groups): array {
		$groups_by_metric = isset($learning["groups_by_metric"]) && is_array($learning["groups_by_metric"]) ? $learning["groups_by_metric"] : array();
		$score_mode = isset($learning["score_mode"]) ? (string)$learning["score_mode"] : "best_so_far";
		$metric_scores = isset($groups_by_metric[$score_mode]) && is_array($groups_by_metric[$score_mode]) ? $groups_by_metric[$score_mode] : $groups;
		if (!is_array($metric_scores) || !count($metric_scores)) {
			return array();
		}
		$stage_groups = isset($learning["stage_groups"]) && is_array($learning["stage_groups"]) ? $learning["stage_groups"] : array();
		$stage_labels = array_keys($stage_groups);
		$early_stage = count($stage_labels) ? (string)$stage_labels[0] : "";
		$late_stage = count($stage_labels) ? (string)$stage_labels[count($stage_labels) - 1] : "";
		$evidence = isset($learning["group_evidence"]) && is_array($learning["group_evidence"]) ? $learning["group_evidence"] : array();
		$group_names = array();
		$models = array();
		foreach ($metric_scores as $group => $scores) {
			if (!is_array($scores)) {
				continue;
			}
			$group = (string)$group;
			$group_names[] = $group;
			foreach ($scores as $model => $score) {
				if (is_numeric($score)) {
					$models[(string)$model] = true;
				}
			}
		}
		if (!count($group_names) || !count($models)) {
			return array();
		}
		$average = array();
		foreach (array_keys($models) as $model) {
			$values = array();
			foreach ($group_names as $group) {
				if (isset($metric_scores[$group][$model]) && is_numeric($metric_scores[$group][$model])) {
					$values[] = (float)$metric_scores[$group][$model];
				}
			}
			$average[$model] = count($values) ? array_sum($values) / count($values) : 0.0;
		}
		uksort($models, function ($left, $right) use ($average) {
			if (abs($average[$left] - $average[$right]) > 1e-12) {
				return $average[$right] <=> $average[$left];
			}
			return strcmp((string)$left, (string)$right);
		});
		$model_names = array_keys($models);
		$z = array();
		$custom = array();
		$text = array();
		foreach ($model_names as $model) {
			$row_z = array();
			$row_custom = array();
			$row_text = array();
			foreach ($group_names as $group) {
				$raw_score = isset($metric_scores[$group][$model]) && is_numeric($metric_scores[$group][$model]) ? (float)$metric_scores[$group][$model] : null;
				if ($raw_score === null) {
					$row_z[] = null;
					$row_custom[] = array(null, null, null, null, null, null);
					$row_text[] = "";
					continue;
				}
				$score = max(0.0, min(1.0, $raw_score));
				$best = isset($groups_by_metric["best_so_far"][$group][$model]) && is_numeric($groups_by_metric["best_so_far"][$group][$model]) ? (float)$groups_by_metric["best_so_far"][$group][$model] : null;
				$final = isset($groups_by_metric["final"][$group][$model]) && is_numeric($groups_by_metric["final"][$group][$model]) ? (float)$groups_by_metric["final"][$group][$model] : null;
				$early = $early_stage !== "" && isset($stage_groups[$early_stage][$group][$model]) && is_numeric($stage_groups[$early_stage][$group][$model]) ? (float)$stage_groups[$early_stage][$group][$model] : null;
				$late = $late_stage !== "" && isset($stage_groups[$late_stage][$group][$model]) && is_numeric($stage_groups[$late_stage][$group][$model]) ? (float)$stage_groups[$late_stage][$group][$model] : null;
				$runs = isset($evidence[$group][$model]) && is_numeric($evidence[$group][$model]) ? (int)$evidence[$group][$model] : 0;
				$row_z[] = $score;
				$row_custom[] = array($best, $final, $early, $late, $runs, $score);
				$row_text[] = number_format($score, 2);
			}
			$z[] = $row_z;
			$custom[] = $row_custom;
			$text[] = $row_text;
		}
		$height = max(420, count($model_names) * 38 + 150);
		return array(
			"kind" => "heatmap",
			"traces" => array(array(
				"type" => "heatmap",
				"z" => $z,
				"x" => $group_names,
				"y" => $model_names,
				"customdata" => $custom,
				"text" => $text,
				"texttemplate" => "%{text}",
				"textfont" => array("size" => 11, "color" => "#0f172a"),
				"colorscale" => array(
					array(0.0, "#b91c1c"),
					array(0.25, "#f97316"),
					array(0.5, "#facc15"),
					array(0.75, "#84cc16"),
					array(1.0, "#15803d"),
				),
				"zmin" => 0,
				"zmax" => 1,
				"hoverongaps" => false,
				"colorbar" => array(
					"title" => array("text" => "Score<br>0 worst · 1 best"),
					"thickness" => 14,
					"len" => 0.8,
				),
				"hovertemplate" => "<b>%{y}</b> · %{x}<br>Score: %{z:.3f} (0 = worst measured, 1 = best measured)<br>Best so far: %{customdata[0]:.3f}<br>Final: %{customdata[1]:.3f}<br>Early: %{customdata[2]:.3f}<br>Late: %{customdata[3]:.3f}<br>Runs: %{customdata[4]}<extra></extra>",
				"name" => "Model strengths",
			)),
			"layout" => array(
				"height" => $height,
				"margin" => array("l" => 170, "r" => 90, "t" => 20, "b" => 80),
				"xaxis" => array("title" => array("text" => "Problem class"), "side" => "bottom", "tickangle" => -18, "automargin" => true),
				"yaxis" => array("title" => array("text" => "Model"), "automargin" => true),
			),
		);
	}

	function ao_l_read_meta_runs(?string $meta_file): array {
		$entries = array();
		if ($meta_file === null) {
			return $entries;
		}
		$handle = fopen($meta_file, "r");
		if (!$handle) {
			return $entries;
		}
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
			if (is_array($entry)) {
				$entries[] = $entry;
			}
		}
		fclose($handle);
		return $entries;
	}

	function ao_l_result_specs_from_entry(array $entry): array {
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
			if ($result_name !== "") {
				$specs[] = array("name" => $result_name, "mode" => $mode === "max" ? "max" : "min");
			}
		}
		return $specs;
	}

	function ao_l_best_parameters_flat($parameters): array {
		if (!is_array($parameters)) {
			return array();
		}
		if (isset($parameters[0]) && is_array($parameters[0])) {
			return $parameters[0];
		}
		$flat = array();
		foreach ($parameters as $key => $value) {
			if (!is_array($value)) {
				$flat[$key] = $value;
			}
		}
		return $flat;
	}

	function ao_l_experiment_rows($learning, array $meta_entries): array {
		$rows = array();
		$meta_by_folder = array();
		$entry_counter = 0;
		foreach ($meta_entries as $entry) {
			if (!is_array($entry)) {
				continue;
			}
			$entry_counter += 1;
			$folder = isset($entry["run_folder"]) && is_string($entry["run_folder"]) ? trim($entry["run_folder"]) : "";
			if ($folder !== "") {
				$meta_by_folder[$folder] = $entry;
			}
			$model = isset($entry["selected_model"]) ? (string)$entry["selected_model"] : (isset($entry["model"]) ? (string)$entry["model"] : "");
			$seed = isset($entry["seed"]) && is_numeric($entry["seed"]) ? (int)$entry["seed"] : null;
			$setting = isset($entry["setting_id"]) ? (string)$entry["setting_id"] : "";
			$key = $folder !== "" ? ($folder . "\0" . $model . "\0" . (string)$seed . "\0" . $setting) : ("meta-missing-" . $entry_counter);
			$best_values = isset($entry["best_values"]) && is_array($entry["best_values"]) ? $entry["best_values"] : array();
			$explanation = isset($entry["explanation"]) && is_array($entry["explanation"]) ? implode(" ", array_map("strval", $entry["explanation"])) : (isset($entry["explanation"]) ? (string)$entry["explanation"] : "");
			$rows[$key] = array(
				"run_folder" => $folder,
				"case_id" => isset($entry["case_id"]) ? (string)$entry["case_id"] : "",
				"case_description" => isset($entry["case_description"]) ? (string)$entry["case_description"] : "",
				"model" => $model,
				"seed" => $seed,
				"setting_id" => $setting,
				"meta_run_name" => isset($entry["meta_run_name"]) ? (string)$entry["meta_run_name"] : "",
				"labels" => isset($entry["labels"]) && is_array($entry["labels"]) ? array_map("strval", $entry["labels"]) : array(),
				"n_observations" => isset($entry["n_observations"]) && is_numeric($entry["n_observations"]) ? (int)$entry["n_observations"] : null,
				"runtime_seconds" => isset($entry["runtime_seconds"]) && is_numeric($entry["runtime_seconds"]) ? (float)$entry["runtime_seconds"] : null,
				"success" => isset($entry["success"]) ? (bool)$entry["success"] : null,
				"exit_code" => isset($entry["exit_code"]) && is_numeric($entry["exit_code"]) ? (int)$entry["exit_code"] : null,
				"error" => isset($entry["error"]) ? (string)$entry["error"] : "",
				"best_values" => $best_values,
				"best_parameters" => array(),
				"result_specs" => ao_l_result_specs_from_entry($entry),
				"explanation" => $explanation,
				"source" => "meta index",
				"sort_key" => (isset($entry["meta_run_name"]) ? (string)$entry["meta_run_name"] : "") . " " . $setting . " " . $folder,
			);
		}

		$cases = isset($learning["provenance"]["cases"]) && is_array($learning["provenance"]["cases"]) ? $learning["provenance"]["cases"] : array();
		foreach ($cases as $case) {
			if (!is_array($case) || !isset($case["models"]) || !is_array($case["models"])) {
				continue;
			}
			$case_id = isset($case["case_id"]) ? (string)$case["case_id"] : "";
			$case_description = isset($case["description"]) ? (string)$case["description"] : "";
			$labels = isset($case["auto_groups"]) && is_array($case["auto_groups"]) ? array_map("strval", $case["auto_groups"]) : array();
			$modes = isset($case["result_behavior"]["modes"]) && is_array($case["result_behavior"]["modes"]) ? array_map("strval", $case["result_behavior"]["modes"]) : array("min");
			foreach ($case["models"] as $model => $model_info) {
				if (!is_array($model_info) || !isset($model_info["runs"]) || !is_array($model_info["runs"])) {
					continue;
				}
				$final_values = isset($model_info["final"]) && is_array($model_info["final"]) ? $model_info["final"] : array();
				foreach ($model_info["runs"] as $run_index => $run) {
					if (!is_array($run)) {
						continue;
					}
					$folder = isset($run["run_folder"]) && is_string($run["run_folder"]) ? trim($run["run_folder"]) : "";
					if ($folder === "") {
						continue;
					}
					$meta_entry = isset($meta_by_folder[$folder]) ? $meta_by_folder[$folder] : array();
					$seed = isset($run["seed"]) && is_numeric($run["seed"]) ? (int)$run["seed"] : null;
					$setting = isset($meta_entry["setting_id"]) ? (string)$meta_entry["setting_id"] : "";
					$key = $folder . "\0" . (string)$model . "\0" . (string)$seed . "\0" . $setting;
					$best_parameters = ao_l_best_parameters_flat(isset($run["best_parameters"]) ? $run["best_parameters"] : array());
					$best_values = array();
					if (isset($final_values[$run_index]) && is_array($final_values[$run_index])) {
						foreach ($final_values[$run_index] as $value_index => $value) {
							if (!is_numeric($value)) {
								continue;
							}
							$result_name = "result " . ((int)$value_index + 1);
							if (isset($meta_entry["result_names"]) && is_array($meta_entry["result_names"]) && isset($meta_entry["result_names"][$value_index])) {
								$specs = ao_l_result_specs_from_entry($meta_entry);
								if (isset($specs[$value_index]["name"])) {
									$result_name = $specs[$value_index]["name"];
								}
							}
							$best_values[$result_name] = (float)$value;
						}
					}
					if (isset($rows[$key])) {
						if (!count($rows[$key]["best_parameters"])) {
							$rows[$key]["best_parameters"] = $best_parameters;
						}
						if (!count($rows[$key]["best_values"])) {
							$rows[$key]["best_values"] = $best_values;
						}
						continue;
					}
					$rows[$key] = array(
						"run_folder" => $folder,
						"case_id" => $case_id,
						"case_description" => $case_description,
						"model" => (string)$model,
						"seed" => $seed,
						"setting_id" => $setting,
						"meta_run_name" => isset($meta_entry["meta_run_name"]) ? (string)$meta_entry["meta_run_name"] : "",
						"labels" => $labels,
						"n_observations" => isset($run["n_observations"]) && is_numeric($run["n_observations"]) ? (int)$run["n_observations"] : null,
						"runtime_seconds" => isset($run["runtime_seconds"]) && is_numeric($run["runtime_seconds"]) ? (float)$run["runtime_seconds"] : null,
						"success" => isset($run["success"]) ? (bool)$run["success"] : null,
						"exit_code" => null,
						"error" => "",
						"best_values" => $best_values,
						"best_parameters" => $best_parameters,
						"result_specs" => ao_l_result_specs_from_entry($meta_entry),
						"explanation" => "",
						"source" => "learning provenance",
						"sort_key" => $case_id . " " . (string)$model . " " . (string)$seed . " " . $folder,
					);
				}
			}
		}

		$real_runs = isset($learning["real_runs"]) && is_array($learning["real_runs"]) ? $learning["real_runs"] : array();
		foreach ($real_runs as $run) {
			if (!is_array($run)) {
				continue;
			}
			$folder = isset($run["run_folder"]) && is_string($run["run_folder"]) ? trim($run["run_folder"]) : "";
			if ($folder === "") {
				continue;
			}
			$model = isset($run["selected_model"]) ? (string)$run["selected_model"] : (isset($run["model"]) ? (string)$run["model"] : "");
			$seed = isset($run["seed"]) && is_numeric($run["seed"]) ? (int)$run["seed"] : null;
			$key = $folder . "\0" . $model . "\0" . (string)$seed . "\0";
			$best_values = array();
			$best_parameters = array();
			$measurements = isset($run["measurements"]) && is_array($run["measurements"]) ? $run["measurements"] : array();
			if (isset($measurements["results"]) && is_array($measurements["results"])) {
				foreach ($measurements["results"] as $result_index => $result) {
					if (!is_array($result)) {
						continue;
					}
					$value = isset($result["final_best"]) && is_numeric($result["final_best"]) ? (float)$result["final_best"] : null;
					if ($value !== null) {
						$best_values["result " . ((int)$result_index + 1)] = $value;
					}
					if (!count($best_parameters) && isset($result["best_parameters"]) && is_array($result["best_parameters"])) {
						$best_parameters = $result["best_parameters"];
					}
				}
			}
			if (isset($rows[$key])) {
				if (!count($rows[$key]["best_parameters"])) {
					$rows[$key]["best_parameters"] = $best_parameters;
				}
				continue;
			}
			$rows[$key] = array(
				"run_folder" => $folder,
				"case_id" => "",
				"case_description" => "",
				"model" => $model,
				"seed" => $seed,
				"setting_id" => "",
				"meta_run_name" => "",
				"labels" => isset($run["labels"]) && is_array($run["labels"]) ? array_map("strval", $run["labels"]) : array(),
				"n_observations" => isset($run["n_observations"]) && is_numeric($run["n_observations"]) ? (int)$run["n_observations"] : null,
				"runtime_seconds" => null,
				"success" => null,
				"exit_code" => null,
				"error" => "",
				"best_values" => $best_values,
				"best_parameters" => $best_parameters,
				"result_specs" => array(),
				"explanation" => "",
				"source" => "real AUTO run",
				"sort_key" => (isset($run["updated_at"]) ? (string)$run["updated_at"] : "") . " " . $folder,
			);
		}

		uasort($rows, function ($left, $right) {
			return strcmp((string)$right["sort_key"], (string)$left["sort_key"]);
		});
		return array_values($rows);
	}

	function ao_l_experiment_result_summary(array $row): string {
		$parts = array();
		foreach ($row["best_values"] as $name => $value) {
			$value_text = is_numeric($value) ? ao_l_param_number($value) : (string)$value;
			$parts[] = (string)$name . " = " . $value_text;
			if (count($parts) >= 3) {
				break;
			}
		}
		if (!count($parts) && count($row["best_parameters"])) {
			$parts[] = count($row["best_parameters"]) . " best parameter(s) recorded";
		}
		if (!count($parts)) {
			$parts[] = "open results.csv";
		}
		return implode(" · ", $parts);
	}
?>
<style>
	.ao_l_page { max-width: 1900px; }
	.ao_l_hero { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 22px 0 30px; }
	.ao_l_stat { padding: 16px 18px; border-radius: 16px; background: linear-gradient(145deg, #0f172a, #1e293b); color: #e2e8f0; box-shadow: 0 10px 28px rgba(15, 23, 42, .18); }
	.ao_l_stat span { display: block; color: #93c5fd; font-size: 11px; letter-spacing: .11em; text-transform: uppercase; }
	.ao_l_stat strong { display: block; margin-top: 6px; font-size: 24px; color: #fff; }
	.ao_l_grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(780px, 1fr)); gap: 22px; }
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
	.ao_l_bar_clickable { cursor: pointer; border-radius: 8px; padding: 3px 6px; margin: 0 -6px; transition: background .12s ease; }
	.ao_l_bar_clickable:hover { background: #f1f5f9; }
	.ao_l_bar_clickable.is-open { background: #e0f2fe; }
	.ao_l_bar_clickable:focus-visible { outline: 2px solid #0ea5e9; outline-offset: 2px; }
	.ao_l_score_breakdown { display: none; margin: 2px 0 10px; padding: 10px 12px; border-left: 3px solid #0ea5e9; background: #f8fafc; border-radius: 0 10px 10px 0; }
	.ao_l_score_breakdown.is-open { display: block; }
	.ao_l_score_reason strong { color: #0f172a; font-size: 12px; }
	.ao_l_score_reason p { margin: 4px 0 9px; color: #475569; font-size: 11px; line-height: 1.5; }
	.ao_l_score_table_wrap { overflow-x: auto; }
	.ao_l_score_table { margin-top: 0; width: 100%; min-width: 560px; }
	.ao_l_score_table th, .ao_l_score_table td { padding: 5px 7px; font-size: 10px; }
	.ao_l_score_takeaway { margin: 8px 0 0; color: #475569; font-size: 11px; line-height: 1.5; }
	.ao_l_score_takeaway strong { color: #0f172a; }
	.ao_l_bar { height: 9px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }
	.ao_l_bar i { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, #0ea5e9, #6366f1); }
	.ao_l_score_explainer { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 16px; padding: 16px 18px; margin: 0 0 18px; }
	.ao_l_score_explainer > p { margin: 0 0 10px; color: #334155; font-size: 13px; line-height: 1.55; }
	.ao_l_score_defs { margin: 10px 0 8px; padding-left: 20px; color: #334155; font-size: 12.5px; line-height: 1.55; }
	.ao_l_score_defs li { margin: 5px 0; }
	.ao_l_score_defs code { font-size: 11.5px; }
	.ao_l_score_missing { margin: 8px 0 10px; padding: 10px 12px; border-left: 3px solid #f59e0b; background: #fffbeb; color: #78350f; font-size: 12px; line-height: 1.5; border-radius: 0 10px 10px 0; }
	.ao_l_tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 24px 0 18px; border-bottom: 1px solid #e2e8f0; }
	.ao_l_tab_button { appearance: none; border: 1px solid #cbd5e1; border-bottom: 0; border-radius: 10px 10px 0 0; background: #f1f5f9; color: #475569; padding: 9px 14px; font-size: 12px; font-weight: 700; cursor: pointer; }
	.ao_l_tab_button.is-active { background: #0f172a; border-color: #0f172a; color: #fff; }
	.ao_l_tab_panel { display: none; }
	.ao_l_tab_panel.is-active { display: block; }
	.ao_l_algo_grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(720px, 1fr)); gap: 18px; }
	.ao_l_algo_when { margin: 10px 0 12px; padding: 10px 12px; border-left: 3px solid #0ea5e9; background: #f0f9ff; color: #0f172a; font-size: 12.5px; line-height: 1.5; border-radius: 0 10px 10px 0; }
	.ao_l_algo_note { color: #64748b; font-size: 12px; margin: 0 0 14px; }
	.ao_l_axis_table td { vertical-align: top; }
	.ao_l_axis_table code { font-size: 11.5px; }
	.ao_l_formula { margin: 8px 0 12px; overflow-x: auto; }
	.ao_l_formula h4 { margin: 0 0 7px; color: #475569; font-size: 11px; letter-spacing: .12em; text-transform: uppercase; }
	.ao_l_formula .ao_l_math { color: #0f172a; font-size: 15px; overflow-x: auto; }
	.ao_l_plot_section { margin-top: 18px; padding-top: 14px; border-top: 1px solid #e2e8f0; }
	.ao_l_plot_head { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 8px; }
	.ao_l_plot_head h4 { margin: 0; color: #0f172a; font-size: 15px; }
	.ao_l_plot_head span { display: block; margin-top: 2px; color: #64748b; font-size: 11px; }
	.ao_l_plot_badge { flex: none; padding: 3px 8px; border-radius: 999px; background: #ecfeff; color: #155e75; font-size: 10px; font-weight: 700; letter-spacing: .04em; }
	.ao_l_plot_controls { display: flex; flex-wrap: wrap; gap: 6px 14px; margin: 4px 0 8px; }
	.ao_l_plot_controls label { display: inline-flex; align-items: center; gap: 5px; color: #334155; font-size: 11px; cursor: pointer; }
	.ao_l_plot_controls input { accent-color: #0ea5e9; }
	.ao_l_plot { width: 100%; min-height: 330px; }
	.ao_l_plot .plot-container { border-radius: 12px; }
	.ao_l_examples { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
	.ao_l_example { margin: 0; width: 250px; padding: 9px; border-radius: 12px; background: #ffffff !important; border: 1px solid #cbd5e1; color: #0f172a !important; }
	.ao_l_example_link { display: block; cursor: zoom-in; }
	.ao_l_example img { display: block; width: 100%; height: auto; max-height: 180px; object-fit: contain; border-radius: 9px; background: #ffffff !important; border: 1px solid #e2e8f0; box-sizing: border-box; }
	.ao_l_zoom_hint { display: block; margin-top: 3px; color: #0ea5e9; font-size: 9px; font-weight: 600; letter-spacing: .02em; }
	.ao_l_lightbox { display: none; position: fixed; inset: 0; z-index: 10000; align-items: center; justify-content: center; padding: 28px; background: rgba(2,6,23,.78); backdrop-filter: blur(4px); }
	.ao_l_lightbox.is-open { display: flex; }
	.ao_l_lightbox img { max-width: 94vw; max-height: 88vh; border-radius: 12px; box-shadow: 0 24px 80px rgba(0,0,0,.45); background: #ffffff; }
	.ao_l_lightbox_close { position: fixed; top: 18px; right: 22px; width: 38px; height: 38px; border: 0; border-radius: 999px; background: rgba(255,255,255,.92); color: #0f172a; font-size: 22px; line-height: 1; cursor: pointer; }
	.ao_l_no_scroll { overflow: hidden; }
	.ao_l_example pre { margin: 0; max-height: 180px; overflow: auto; white-space: pre-wrap; font-size: 10px; line-height: 1.45; color: #0f172a !important; background: #f8fafc !important; border: 1px solid #e2e8f0; border-radius: 8px; padding: 7px; box-sizing: border-box; }
	.ao_l_example figcaption { margin-top: 7px; font-size: 10px; color: #475569 !important; }
	.ao_l_example figcaption strong { display: block; color: #0f172a !important; font-size: 11px; }
	.ao_l_case_anatomy { margin-top: 18px; padding-top: 14px; border-top: 1px dashed #cbd5e1; }
	.ao_l_case_head { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
	.ao_l_case_head h3 { margin: 0; color: #0f172a; font-size: 15px; }
	.ao_l_case_head span { color: #64748b; font-size: 11px; }
	.ao_l_case_formula { margin: 8px 0 12px; }
	.ao_l_formula_symbols { display: flex; flex-wrap: wrap; gap: 6px 12px; margin: 4px 0 6px; }
	.ao_l_formula_symbols span { color: #334155; font-size: 11px; }
	.ao_l_formula_symbols strong { color: #0f172a; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
	.ao_l_anatomy_pair { display: grid; grid-template-columns: 1fr; gap: 14px; align-items: start; }
	.ao_l_anatomy { margin-top: 0; padding: 12px; border-radius: 14px; background: #ffffff; border: 1px solid #e2e8f0; min-width: 0; }
	.ao_l_anatomy h4 { margin: 0 0 9px; color: #475569; font-size: 10px; letter-spacing: .12em; text-transform: uppercase; }
	.ao_l_summary_wrap { overflow-x: auto; }
	.ao_l_model_summary { margin-top: 0; width: 100%; min-width: 360px; }
	.ao_l_model_summary th, .ao_l_model_summary td { padding: 7px 8px; vertical-align: top; }
	.ao_l_model_summary tr.tunable td { background: #f0f9ff; }
	.ao_l_summary_index { width: 28px; color: #94a3b8; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px; }
	.ao_l_summary_name { width: 92px; color: #0f172a; font-weight: 700; white-space: nowrap; }
	.ao_l_summary_detail { color: #334155; line-height: 1.4; }
	.ao_l_summary_params { min-width: 92px; }
	.ao_l_summary_param { display: inline-block; margin: 1px 4px 1px 0; padding: 2px 6px; border-radius: 999px; background: #e0f2fe; color: #075985; font-size: 9px; font-weight: 700; white-space: nowrap; }
	.ao_l_param_table_wrap { overflow: auto; max-width: 100%; }
	.ao_l_param_table_wide { margin-top: 0; width: 100%; min-width: max-content; }
	.ao_l_param_table th, .ao_l_param_table td { padding: 7px 8px; vertical-align: middle; }
	.ao_l_param_table thead th { background: #0f172a !important; color: #f8fafc !important; border-bottom: 0; text-transform: none; letter-spacing: 0; vertical-align: top; min-width: 120px; }
	.ao_l_param_table thead th:first-child { min-width: 142px; }
	.ao_l_param_header code { display: block; color: #ffffff; font-size: 11px; font-weight: 700; }
	.ao_l_param_header_bounds { display: block; margin-top: 3px; color: #e2e8f0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 9px; font-weight: 500; white-space: normal; }
	.ao_l_param_header .ao_l_param_kind { color: #bfdbfe; }
	.ao_l_param_kind { display: block; margin-top: 2px; color: #64748b; font-size: 9px; text-transform: uppercase; letter-spacing: .06em; }
	.ao_l_model_cell { background: #f8fafc; border-right: 1px solid #e2e8f0; min-width: 142px; }
	.ao_l_model_cell code { display: block; font-size: 11px; }
	.ao_l_param_score { display: block; margin-top: 3px; color: #64748b; font-size: 9px; }
	.ao_l_param_cell { min-width: 120px; }
	.ao_l_param_bounds_cell { color: #475569; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px; }
	.ao_l_param_value { display: block; color: #0f172a; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10px; font-weight: 700; }
	.ao_l_meter { position: relative; display: block; height: 7px; margin-top: 4px; border-radius: 999px; background: linear-gradient(90deg, #e2e8f0, #cbd5e1); }
	.ao_l_meter i { position: absolute; top: -2px; width: 3px; height: 11px; border-radius: 2px; background: #0ea5e9; box-shadow: 0 0 0 1px #ffffff; transform: translateX(-50%); }
	.ao_l_table { width: 100%; border-collapse: collapse; margin-top: 10px; }
	.ao_l_table th { text-align: left; background: #0f172a !important; color: #f8fafc !important; font-size: 10px; letter-spacing: .1em; text-transform: uppercase; border-bottom: 0; padding: 8px; }
	.ao_l_table td { padding: 9px 8px; border-bottom: 1px solid #e2e8f0; color: #1e293b; font-size: 12px; }
	.ao_l_table tbody code { color: #0f172a; }
	.ao_l_param_table thead th code { color: #f8fafc; }
	.ao_l_muted { color: #94a3b8; font-size: 12px; }
	.ao_l_note { color: #475569; max-width: 920px; }
	.ao_l_experiment_toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin: 12px 0; }
	.ao_l_experiment_toolbar label { display: inline-flex; align-items: center; gap: 7px; color: #475569; font-size: 12px; }
	.ao_l_experiment_toolbar input { min-width: 280px; padding: 7px 10px; border: 1px solid #cbd5e1; border-radius: 9px; color: #0f172a; background: #fff; font-size: 12px; }
	.ao_l_experiment_wrap { overflow: auto; max-height: 72vh; border: 1px solid #e2e8f0; border-radius: 12px; }
	.ao_l_experiment_table { margin-top: 0; min-width: 1240px; }
	.ao_l_experiment_table thead th { position: sticky; top: 0; z-index: 2; }
	.ao_l_experiment_row.is-hidden { display: none; }
	.ao_l_experiment_sub { display: block; margin-top: 3px; color: #94a3b8; font-size: 10px; }
	.ao_l_run_folder { display: block; max-width: 300px; white-space: normal; word-break: break-all; font-size: 10px; }
	.ao_l_run_toggle { appearance: none; border: 1px solid #0ea5e9; border-radius: 8px; background: #f0f9ff; color: #075985; padding: 6px 9px; font-size: 11px; font-weight: 700; cursor: pointer; white-space: nowrap; }
	.ao_l_run_toggle:hover { background: #e0f2fe; }
	.ao_l_run_toggle[aria-expanded="true"] { background: #0f172a; border-color: #0f172a; color: #fff; }
	.ao_l_run_detail > td { background: #f8fafc !important; padding: 14px; }
	.ao_l_run_result { display: grid; gap: 8px; }
	.ao_l_run_error { padding: 10px 12px; border-left: 3px solid #dc2626; border-radius: 0 9px 9px 0; background: #fef2f2; color: #991b1b; font-size: 12px; }
	.ao_l_run_note { margin: 0; color: #475569; font-size: 11px; line-height: 1.5; }
	.ao_l_result_scroll { overflow: auto; max-height: 55vh; border: 1px solid #cbd5e1; border-radius: 10px; background: #fff; }
	.ao_l_result_table { margin: 0; min-width: max-content; }
	.ao_l_result_table th, .ao_l_result_table td { padding: 5px 7px; font-size: 10px; white-space: nowrap; }
	.ao_l_result_table tr.is-best td { background: #dcfce7; color: #14532d; font-weight: 700; }
	.ao_l_method_grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; margin: 14px 0 20px; }
	.ao_l_method_card { padding: 14px 16px; border: 1px solid #e2e8f0; border-radius: 14px; background: #ffffff; }
	.ao_l_method_card h3 { margin: 0 0 8px; color: #0f172a; font-size: 14px; }
	.ao_l_method_card .ao_l_math { font-size: 13px; overflow-x: auto; color: #0f172a; }
	.ao_l_protocol_list { display: grid; gap: 10px; margin: 16px 0 0; }
	.ao_l_protocol { border: 1px solid #e2e8f0; border-radius: 14px; background: #ffffff; overflow: hidden; }
	.ao_l_protocol > summary { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 8px 16px; padding: 12px 14px; background: #f8fafc; cursor: pointer; }
	.ao_l_protocol > summary:hover { background: #f1f5f9; }
	.ao_l_protocol[open] > summary { border-bottom: 1px solid #e2e8f0; }
	.ao_l_protocol_title { display: flex; align-items: baseline; gap: 9px; min-width: 0; }
	.ao_l_protocol_title code { color: #0f172a; font-size: 11px; font-weight: 700; }
	.ao_l_protocol_title strong { color: #0f172a; font-size: 13px; }
	.ao_l_protocol_facts { color: #64748b; font-size: 11px; white-space: nowrap; }
	.ao_l_protocol_body { padding: 14px; }
	.ao_l_protocol_desc { margin: 0 0 12px; color: #334155; font-size: 13px; line-height: 1.55; }
	.ao_l_protocol_steps { margin: 0 0 14px; padding-left: 22px; color: #334155; font-size: 12px; line-height: 1.55; }
	.ao_l_protocol_steps li { margin: 5px 0; }
	.ao_l_protocol_steps strong { color: #0f172a; }
	.ao_l_protocol_subhead { margin: 14px 0 6px; color: #475569; font-size: 10px; letter-spacing: .12em; text-transform: uppercase; }
	.ao_l_protocol_meta { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-top: 12px; }
	.ao_l_protocol_command { display: block; margin-top: 6px; padding: 9px 10px; border-radius: 9px; background: #f8fafc; border: 1px solid #e2e8f0; color: #0f172a; font-size: 10px; line-height: 1.45; word-break: break-all; white-space: pre-wrap; }
	.ao_l_protocol_outputs { margin: 0; padding-left: 20px; color: #334155; font-size: 12px; line-height: 1.5; }
	.ao_l_protocol_outputs code { font-size: 11px; }
	.ao_l_protocol_param_wrap { overflow: auto; max-width: 100%; }
	.ao_l_protocol .ao_l_table { margin-top: 8px; }
	.ao_l_protocol .ao_l_table th, .ao_l_protocol .ao_l_table td { padding: 6px 7px; font-size: 11px; }
	@media (max-width: 900px) {
		.ao_l_anatomy_pair { grid-template-columns: 1fr; }
	}
	@media (max-width: 620px) {
		.ao_l_grid { grid-template-columns: 1fr; }
		.ao_l_card { padding: 16px; }
		.ao_l_plot { min-height: 300px; }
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
			Developer-controlled AUTO runs with an explicit defaults file append their measurements automatically.</p>
		</div>
	<?php else: ?>
		<?php
			$groups = isset($learning["groups"]) && is_array($learning["groups"]) ? $learning["groups"] : array();
			$best_by_group = isset($learning["best_model_by_group"]) && is_array($learning["best_model_by_group"]) ? $learning["best_model_by_group"] : array();
			$cases_all = isset($learning["provenance"]["cases"]) && is_array($learning["provenance"]["cases"]) ? $learning["provenance"]["cases"] : array();
			$case_primary_group = array();
			foreach (array_keys($groups) as $group_for_primary) {
				foreach ($cases_all as $case_for_primary) {
					if (!is_array($case_for_primary) || !isset($case_for_primary["case_id"], $case_for_primary["auto_groups"]) || !is_array($case_for_primary["auto_groups"])) {
						continue;
					}
					$case_id_for_primary = (string)$case_for_primary["case_id"];
					if (!isset($case_primary_group[$case_id_for_primary]) && in_array((string)$group_for_primary, $case_for_primary["auto_groups"], true)) {
						$case_primary_group[$case_id_for_primary] = (string)$group_for_primary;
					}
				}
			}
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
		<div class="ao_l_tabs" role="tablist" aria-label="Learning page grouping">
			<button type="button" class="ao_l_tab_button is-active" data-learning-tab="overview" role="tab" aria-selected="true">Overview</button>
			<button type="button" class="ao_l_tab_button" data-learning-tab="classes" role="tab" aria-selected="false">Problem classes</button>
			<button type="button" class="ao_l_tab_button" data-learning-tab="protocols" role="tab" aria-selected="false">Test protocols</button>
			<button type="button" class="ao_l_tab_button" data-learning-tab="algos" role="tab" aria-selected="false">Algorithms</button>
			<button type="button" class="ao_l_tab_button" data-learning-tab="comparison" role="tab" aria-selected="false">Model comparison</button>
			<button type="button" class="ao_l_tab_button" data-learning-tab="experiments" role="tab" aria-selected="false">Single experiments</button>
		</div>

		<section class="ao_l_tab_panel is-active" data-tab-panel="overview">
		<div class="ao_l_hero">
			<div class="ao_l_stat"><span>Problem classes</span><strong><?php echo ao_l_escape((string)count($groups)); ?></strong></div>
			<div class="ao_l_stat"><span>Optimizers measured</span><strong><?php echo ao_l_escape((string)$model_count); ?></strong></div>
			<div class="ao_l_stat"><span>Measured curves</span><strong><?php echo ao_l_escape((string)$curve_count); ?></strong></div>
			<div class="ao_l_stat"><span>Real AUTO runs</span><strong><?php echo ao_l_escape((string)count($real_runs)); ?></strong></div>
			<div class="ao_l_stat"><span>Score mode</span><strong style="font-size:17px"><?php echo ao_l_escape($score_mode); ?></strong></div>
		</div>

		<h2>Selection score</h2>
		<div class="ao_l_score_explainer">
			<p><strong>What this score means.</strong> The page compares optimizers on measured problem classes. It does not reward a model because its name sounds suitable; it only uses the observed best-so-far curves and final values from the runs.</p>
			<div class="ao_l_formula">
				<h4>Applied once to every measured problem class · <?php echo ao_l_escape($score_mode); ?></h4>
				<div class="ao_l_math"><?php echo ao_l_escape("\\[" . $score_formula . "\\]"); ?></div>
			</div>
			<ul class="ao_l_score_defs">
				<li><strong>g</strong> = problem class (a group such as <code>cheap_local</code> or <code>smooth_low_dimensional</code>).</li>
				<li><strong>m</strong> = optimizer/model (for example <code>BO_MIXED</code>).</li>
				<li><strong>i</strong> = one measured case inside that class (for example <code>math</code> or <code>tabular</code>). <strong>N</strong> = number of cases in the class.</li>
				<li><strong>best so far<sub>i,m</sub></strong> = after each trial, the best objective value seen so far for case i with model m. The curve is converted so that higher is always better.</li>
				<li><strong>AUC</strong> = area under that best-so-far curve. A high AUC means the model reaches good values early and keeps them, not just at the last trial.</li>
				<li><strong>norm</strong> = min-max normalization across the measured models for the same case: best model becomes 1, worst becomes 0. This removes different units and difficulty between cases.</li>
				<li><strong>score(g,m)</strong> = average normalized case score. 1 = consistently best in this class, 0 = consistently worst, 0.5 = middle of the measured field.</li>
			</ul>
			<p class="ao_l_muted">The <code>final</code> mode uses the normalized final value instead of the AUC. The <code>both</code> mode averages the final score and the best-so-far score. A dash in the breakdown means that this exact model/case combination has no measurement in the current learning file, not that it scored zero.</p>
		</div>


		</section>

		<section class="ao_l_tab_panel" data-tab-panel="classes">
		<h2>Problem classes</h2>
		<div class="ao_l_grid">
		<?php foreach ($groups as $group => $model_scores): ?>
			<?php
				$group = (string)$group;
				$top_models = ao_l_top_models($model_scores, 6);
				$best_model = isset($best_by_group[$group]) ? (string)$best_by_group[$group] : (count($top_models) ? $top_models[0]["model"] : "—");
				$cases = ao_l_cases($learning, $group);
				$case_details = array();
				$case_elsewhere = array();
				foreach ($cases as $case_for_detail) {
					$case_id_for_detail = is_array($case_for_detail) && isset($case_for_detail["case_id"]) ? (string)$case_for_detail["case_id"] : "";
					$primary_group_for_case = $case_id_for_detail !== "" && isset($case_primary_group[$case_id_for_detail]) ? $case_primary_group[$case_id_for_detail] : $group;
					if ($primary_group_for_case === $group) {
						$case_details[] = $case_for_detail;
					} else {
						$case_elsewhere[] = $case_for_detail;
					}
				}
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
						<?php $score_panel_id = ao_l_dom_id("score_" . $group . "_" . $row["model"]); ?>
						<div class="ao_l_bar_row ao_l_bar_clickable" role="button" tabindex="0" data-score-toggle="<?php echo ao_l_escape($score_panel_id); ?>" aria-expanded="false" title="Click for the score breakdown">
							<code><?php echo ao_l_escape($row["model"]); ?></code>
							<div class="ao_l_bar"><i style="width: <?php echo ao_l_width($row["score"]); ?>%"></i></div>
							<span><?php echo ao_l_escape(number_format($row["score"], 3)); ?></span>
						</div>
						<?php ao_l_render_score_breakdown($learning, $group, (string)$row["model"], $score_panel_id); ?>
					<?php endforeach; ?>
				</div>
				<?php $anatomy_shown = 0; foreach ($case_details as $case_for_anatomy): ?>
					<?php if ($anatomy_shown >= 2) { break; } $anatomy_shown += 1; ?>
					<div class="ao_l_case_anatomy">
						<div class="ao_l_case_head">
							<h3><?php echo ao_l_escape(isset($case_for_anatomy["case_id"]) ? $case_for_anatomy["case_id"] : "Case"); ?></h3>
							<span><?php echo ao_l_escape(isset($case_for_anatomy["description"]) ? $case_for_anatomy["description"] : ""); ?></span>
						</div>
						<?php if (isset($case_for_anatomy["formula_symbols"]) && is_array($case_for_anatomy["formula_symbols"]) && count($case_for_anatomy["formula_symbols"])): ?>
							<div class="ao_l_formula_symbols">
								<?php foreach ($case_for_anatomy["formula_symbols"] as $formula_symbol): ?>
									<?php if (!is_array($formula_symbol) || !isset($formula_symbol["symbol"], $formula_symbol["name"])) { continue; } ?>
									<span><strong><?php echo ao_l_escape($formula_symbol["symbol"]); ?></strong> = <?php echo ao_l_escape($formula_symbol["name"]); ?></span>
								<?php endforeach; ?>
							</div>
						<?php endif; ?>
						<?php if (isset($case_for_anatomy["formula"]) && trim((string)$case_for_anatomy["formula"]) !== ""): ?>
							<div class="ao_l_formula ao_l_case_formula">
								<div class="ao_l_math"><?php echo ao_l_escape("\\[" . $case_for_anatomy["formula"] . "\\]"); ?></div>
							</div>
						<?php endif; ?>
						<div class="ao_l_anatomy_pair">
							<?php ao_l_render_model_structure($case_for_anatomy); ?>
							<?php ao_l_render_parameter_space($case_for_anatomy, $top_models, isset($learning["group_evidence"][$group]) && is_array($learning["group_evidence"][$group]) ? $learning["group_evidence"][$group] : array()); ?>
						</div>
					</div>
				<?php endforeach; ?>
				<?php if (count($case_elsewhere)): ?>
					<p class="ao_l_muted">Case details for <?php
						$elsewhere_names = array();
						foreach ($case_elsewhere as $case_for_elsewhere) {
							$case_id_for_elsewhere = is_array($case_for_elsewhere) && isset($case_for_elsewhere["case_id"]) ? (string)$case_for_elsewhere["case_id"] : "";
							$primary_for_elsewhere = $case_id_for_elsewhere !== "" && isset($case_primary_group[$case_id_for_elsewhere]) ? $case_primary_group[$case_id_for_elsewhere] : "";
							$elsewhere_names[] = $case_id_for_elsewhere . ($primary_for_elsewhere !== "" ? " (" . $primary_for_elsewhere . ")" : "");
						}
						echo ao_l_escape(implode(", ", $elsewhere_names));
					?> are shown only once under their primary class.</p>
				<?php endif; ?>
				<?php $plot_models = array_map(function ($row) { return (string)$row["model"]; }, array_slice($top_models, 0, 6)); $spark_case = count($case_details) ? $case_details[0] : null; ?>
				<?php if ($spark_case !== null && count($plot_models)): ?>
					<?php $plot_payload = ao_l_plot_payload($spark_case, $plot_models); ?>
					<?php if (count($plot_payload["traces"])): ?>
						<?php
							$plot_json = json_encode($plot_payload, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
							if ($plot_json === false) {
								$plot_json = "{}";
							}
							$plot_case_id = isset($spark_case["case_id"]) ? (string)$spark_case["case_id"] : "case";
							$plot_id = ao_l_dom_id($group . "_" . $plot_case_id);
						?>
						<div class="ao_l_plot_section">
							<div class="ao_l_plot_head">
								<div>
									<h4>Best so far · <?php echo ao_l_escape($plot_case_id); ?></h4>
									<span>Faint lines are individual runs; bold lines are the mean; dashed lines are the median. Click a model in the legend to hide it.</span>
								</div>
								<span class="ao_l_plot_badge">Plotly</span>
							</div>
							<div class="ao_l_plot_controls" data-plot-controls="<?php echo ao_l_escape($plot_id); ?>">
								<label><input type="checkbox" data-kind="run" checked> Individual runs</label>
								<label><input type="checkbox" data-kind="mean" checked> Mean</label>
								<label><input type="checkbox" data-kind="median"> Median</label>
							</div>
							<div class="ao_l_plot" id="<?php echo ao_l_escape($plot_id); ?>" data-plot="<?php echo ao_l_escape($plot_json); ?>"></div>
						</div>
					<?php else: ?>
						<p class="ao_l_muted">No curve data yet for this class.</p>
					<?php endif; ?>
				<?php endif; ?>
				<?php
					$example_cases = array();
					foreach (array_slice($case_details, 0, 2) as $case_for_examples) {
						if (is_array($case_for_examples) && isset($case_for_examples["examples"]) && is_array($case_for_examples["examples"]) && count($case_for_examples["examples"])) {
							$example_cases[] = $case_for_examples;
						}
					}
				?>
				<?php if (count($example_cases)): ?>
					<div class="ao_l_examples">
						<?php foreach ($example_cases as $case_for_examples): ?>
							<?php ao_l_examples($case_for_examples); ?>
						<?php endforeach; ?>
					</div>
				<?php endif; ?>
			</article>
		<?php endforeach; ?>
		</div>

		</section>

		<section class="ao_l_tab_panel" data-tab-panel="comparison">
			<h2>Model comparison</h2>
			<div class="ao_l_score_explainer">
				<p><strong>One colour matrix for all problem classes.</strong> Each row is an optimizer and each column is a measured problem class. The colour is the same selection score used everywhere on this page: <strong>1 = best measured model in that class</strong>, <strong>0 = worst measured model in that class</strong>, <strong>0.5 = the middle of the measured field</strong>. It is a relative score, not an absolute quality score, so a model can be 1.0 in an easy class and still be a poor choice for a different class.</p>
				<p><strong>What “best so far” means.</strong> After every trial, “best so far” is the best objective value seen <em>from the start of the run up to that trial</em>. For a loss it is the running minimum; for a reward it is the running maximum. It is not only the final value. The default score averages this running best over the budget, so finding a good value early scores better than finding it only at the last trial.</p>
				<div class="ao_l_formula">
					<h4>Worked example · minimization</h4>
					<div class="ao_l_math"><?php echo ao_l_escape("\\[\\text{observed loss}=20,15,15,12 \\quad\\Rightarrow\\quad \\text{best so far}=20,15,15,12\\]"); ?></div>
				</div>
				<p class="ao_l_muted">If three models reached final losses 10, 20 and 30 in one case, their final scores are 1.0, 0.5 and 0.0 for that case. The class score is the mean of these per-case scores. Empty cells mean “not measured”, not zero. Hover a cell to see best-so-far, final, early, late and run count.</p>
				<table class="ao_l_table ao_l_axis_table">
					<thead><tr><th>Field</th><th>What it means</th><th>How it is normalized</th><th>Higher means</th></tr></thead>
					<tbody>
						<tr><td><strong>Score / colour</strong></td><td>The selection score used by AUTO for this model in this problem class</td><td>Mean of per-case min-max scores; each case maps the best measured model to 1 and the worst to 0</td><td>Better relative choice for that class</td></tr>
						<tr><td><strong>Best so far</strong></td><td>How early and consistently the model reached good values</td><td>Normalized area under the running-best curve, averaged over the class cases</td><td>Better early progress</td></tr>
						<tr><td><strong>Final</strong></td><td>Quality at the end of the measured budget</td><td>Normalized final objective, averaged over the class cases</td><td>Better final result</td></tr>
						<tr><td><strong>Early</strong></td><td>Performance in the first measured stage</td><td>Normalized score in the first stage</td><td>Good very early</td></tr>
						<tr><td><strong>Late</strong></td><td>Performance in the last measured stage</td><td>Normalized score in the last stage</td><td>Good after more trials</td></tr>
						<tr><td><strong>Runs</strong></td><td>How much evidence supports the cell</td><td>Raw measured run count, not normalized</td><td>More measurements</td></tr>
					</tbody>
				</table>
			</div>
			<?php $strength_payload = ao_l_strength_matrix_payload($learning, $groups); ?>
			<?php if (count($strength_payload) && isset($strength_payload["traces"]) && count($strength_payload["traces"])): ?>
				<?php
					$strength_json = json_encode($strength_payload, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
					$strength_id = ao_l_dom_id("strength_matrix");
				?>
				<?php if ($strength_json !== false): ?>
					<div class="ao_l_plot_section">
						<div class="ao_l_plot_head">
							<div>
								<h4>All measured problem classes at once</h4>
								<span>Rows are models, columns are classes, colour is the 0..1 score. Hover a cell for all underlying values.</span>
							</div>
							<span class="ao_l_plot_badge">Plotly</span>
						</div>
						<div class="ao_l_plot" id="<?php echo ao_l_escape($strength_id); ?>" data-plot="<?php echo ao_l_escape($strength_json); ?>"></div>
					</div>
				<?php endif; ?>
			<?php else: ?>
				<p class="ao_l_muted">No class-level scores are available for the combined comparison plot.</p>
			<?php endif; ?>
		</section>

		<?php $algorithm_rows = ao_l_algorithm_rows($groups, $learning); ?>
		<?php if (count($algorithm_rows)): ?>
		<section class="ao_l_tab_panel" data-tab-panel="algos">
			<h2>By algorithm</h2>
			<p class="ao_l_algo_note">The index is now the algorithm, not the problem class. Every row shows the measured evidence behind the summary: normalized class score, rank, early/late stage score and run count. Scores are normalized within each class, so they compare models there and are not raw runtimes.</p>
			<div class="ao_l_algo_grid">
				<?php foreach ($algorithm_rows as $algorithm_row): ?>
					<article class="ao_l_card ao_l_algo_card">
						<div class="ao_l_head">
							<div>
								<span class="ao_l_eyebrow">Algorithm</span>
								<h3><?php echo ao_l_escape($algorithm_row["model"]); ?></h3>
								<div class="ao_l_meta">
									<span class="ao_l_chip">best class: <?php echo ao_l_escape(str_replace("_", " ", $algorithm_row["best_group"])); ?> · <?php echo ao_l_escape(number_format((float)$algorithm_row["best_score"], 3)); ?></span>
									<span class="ao_l_chip alt">avg score <?php echo ao_l_escape(number_format((float)$algorithm_row["avg_score"], 3)); ?></span>
									<span class="ao_l_chip alt"><?php echo ao_l_escape((string)$algorithm_row["evidence_total"]); ?> runs</span>
								</div>
							</div>
						</div>
						<p class="ao_l_algo_when"><strong>Use when:</strong> <?php echo ao_l_escape($algorithm_row["when"]); ?></p>
						<div class="ao_l_param_table_wrap"><table class="ao_l_table ao_l_param_table ao_l_param_table_wide">
							<thead><tr><th>Problem class</th><th>Score</th><th>Rank</th><th>Early</th><th>Late</th><th>Runs</th><th>What the data says</th></tr></thead>
							<tbody>
								<?php foreach ($algorithm_row["groups"] as $algorithm_group): ?>
									<tr>
										<td><code><?php echo ao_l_escape($algorithm_group["group"]); ?></code></td>
										<td><?php echo ao_l_escape(number_format((float)$algorithm_group["score"], 3)); ?></td>
										<td><?php echo $algorithm_group["rank"] === null ? "<span class='ao_l_muted'>—</span>" : "#" . ao_l_escape((string)$algorithm_group["rank"]); ?></td>
										<td><?php echo $algorithm_group["early"] === null ? "<span class='ao_l_muted'>—</span>" : ao_l_escape(number_format((float)$algorithm_group["early"], 3)); ?></td>
										<td><?php echo $algorithm_group["late"] === null ? "<span class='ao_l_muted'>—</span>" : ao_l_escape(number_format((float)$algorithm_group["late"], 3)); ?></td>
										<td><?php echo ao_l_escape((string)$algorithm_group["runs"]); ?></td>
										<td><?php echo ao_l_escape(ao_l_algorithm_reason($algorithm_group)); ?></td>
									</tr>
								<?php endforeach; ?>
							</tbody>
						</table></div>
					</article>
				<?php endforeach; ?>
			</div>
		</section>
		<?php endif; ?>

		<section class="ao_l_tab_panel" data-tab-panel="classes">
		<?php
			$preview_groups = array();
			if (isset($catalog["problem_groups"]) && is_array($catalog["problem_groups"])) {
				foreach ($catalog["problem_groups"] as $preview_id => $preview_group) {
					if (!is_array($preview_group) || isset($case_primary_group[(string)$preview_id])) {
						continue;
					}
					$has_image_example = false;
					if (isset($preview_group["examples"]) && is_array($preview_group["examples"])) {
						foreach ($preview_group["examples"] as $preview_example) {
							if (is_array($preview_example) && isset($preview_example["kind"]) && in_array((string)$preview_example["kind"], array("image", "plot"), true)) {
								$has_image_example = true;
								break;
							}
						}
					}
					if ($has_image_example) {
						$preview_groups[(string)$preview_id] = $preview_group;
					}
				}
			}
		?>
		<?php if (count($preview_groups)): ?>
			<h2>Problem catalog preview</h2>
			<p class="ao_l_muted">These catalog families have visual examples. Run them to populate measured curves and model scores.</p>
			<div class="ao_l_grid">
				<?php foreach ($preview_groups as $preview_id => $preview_group): ?>
					<?php
						$preview_parameters = isset($preview_group["parameters"]) ? ao_l_parameters_from_catalog($preview_group["parameters"]) : array();
						$preview_modes = array();
						if (isset($preview_group["result_names"]) && is_array($preview_group["result_names"])) {
							foreach ($preview_group["result_names"] as $preview_result) {
								$parts = explode("=", (string)$preview_result, 2);
								$preview_modes[] = isset($parts[1]) ? $parts[1] : "min";
							}
						}
						$preview_case = array(
							"case_id" => $preview_id,
							"description" => isset($preview_group["title"]) ? (string)$preview_group["title"] : $preview_id,
							"formula" => isset($preview_group["formula"]) ? (string)$preview_group["formula"] : "",
							"formula_symbols" => isset($preview_group["formula_symbols"]) && is_array($preview_group["formula_symbols"]) ? $preview_group["formula_symbols"] : array(),
							"auto_groups" => isset($preview_group["auto_groups"]) && is_array($preview_group["auto_groups"]) ? $preview_group["auto_groups"] : array(),
							"parameter_features" => array("n_parameters" => count($preview_parameters), "parameters" => $preview_parameters),
							"result_behavior" => array("n_objectives" => count($preview_modes), "modes" => $preview_modes),
							"examples" => isset($preview_group["examples"]) && is_array($preview_group["examples"]) ? $preview_group["examples"] : array(),
							"models" => array(),
						);
					?>
					<article class="ao_l_card">
						<span class="ao_l_eyebrow">Not measured yet</span>
						<div class="ao_l_head">
							<div>
								<h3><?php echo ao_l_escape(isset($preview_group["title"]) ? $preview_group["title"] : $preview_id); ?></h3>
								<div class="ao_l_meta">
									<span class="ao_l_chip"><?php echo ao_l_escape(isset($preview_group["family"]) ? $preview_group["family"] : $preview_id); ?></span>
									<span class="ao_l_chip alt"><?php echo ao_l_escape((string)count($preview_parameters)); ?> parameters</span>
								</div>
							</div>
						</div>
						<div class="ao_l_case_anatomy">
							<div class="ao_l_case_head">
								<h3><?php echo ao_l_escape($preview_id); ?></h3>
								<span><?php echo ao_l_escape(isset($preview_group["title"]) ? $preview_group["title"] : ""); ?></span>
							</div>
							<?php if (isset($preview_case["formula_symbols"]) && is_array($preview_case["formula_symbols"]) && count($preview_case["formula_symbols"])): ?>
								<div class="ao_l_formula_symbols">
									<?php foreach ($preview_case["formula_symbols"] as $formula_symbol): ?>
										<?php if (!is_array($formula_symbol) || !isset($formula_symbol["symbol"], $formula_symbol["name"])) { continue; } ?>
										<span><strong><?php echo ao_l_escape($formula_symbol["symbol"]); ?></strong> = <?php echo ao_l_escape($formula_symbol["name"]); ?></span>
									<?php endforeach; ?>
								</div>
							<?php endif; ?>
							<?php if (isset($preview_case["formula"]) && trim((string)$preview_case["formula"]) !== ""): ?>
								<div class="ao_l_formula ao_l_case_formula">
									<div class="ao_l_math"><?php echo ao_l_escape("\[" . $preview_case["formula"] . "\]"); ?></div>
								</div>
							<?php endif; ?>
							<div class="ao_l_anatomy_pair">
								<?php ao_l_render_model_structure($preview_case); ?>
								<?php ao_l_render_parameter_space($preview_case, array()); ?>
							</div>
							<div class="ao_l_examples"><?php ao_l_examples($preview_case); ?></div>
						</div>
					</article>
				<?php endforeach; ?>
			</div>
		<?php endif; ?>

		</section>

		<section class="ao_l_tab_panel" data-tab-panel="protocols">
		<h2>Test protocols</h2>
		<p class="ao_l_note">This tab documents every catalog case: what is optimized, which data and model are used, how the measurement is scored, and how a local run is executed. The summaries are generated from <code>.tools/meta_optimizer_catalog.json</code>; the formulas are written only to make the objective checkable, not to replace the evaluator.</p>

		<h3>Common scoring method</h3>
		<p class="ao_l_note">The same scoring pipeline is applied to every case and every optimizer. It uses only measured values, never the model name or the case label.</p>
		<div class="ao_l_method_grid">
			<div class="ao_l_method_card">
				<h3>1. Running best and AUC</h3>
				<div class="ao_l_math"><?php echo ao_l_escape('\\[b_{i,m,s,t}=\\min_{1\\le \\tau \\le t} y_{i,m,s,\\tau}\\quad\\text{(minimize)}\\qquad b_{i,m,s,t}=\\max_{1\\le \\tau \\le t} y_{i,m,s,\\tau}\\quad\\text{(maximize)}\\]'); ?></div>
				<div class="ao_l_math"><?php echo ao_l_escape('\\[a_{i,m,s}=\\frac{1}{T}\\sum_{t=1}^{T} b_{i,m,s,t}\\qquad f_{i,m,s}=b_{i,m,s,T}\\]'); ?></div>
			</div>
			<div class="ao_l_method_card">
				<h3>2. Average over seeds</h3>
				<div class="ao_l_math"><?php echo ao_l_escape('\\[v_{i,m,q}=\\frac{1}{S}\\sum_{s=1}^{S} a_{i,m,s}\\quad\\text{(best-so-far mode)}\\qquad v_{i,m,q}=\\frac{1}{S}\\sum_{s=1}^{S} f_{i,m,s}\\quad\\text{(final mode)}\\]'); ?></div>
			</div>
			<div class="ao_l_method_card">
				<h3>3. Normalize per result</h3>
				<div class="ao_l_math"><?php echo ao_l_escape('\\[z_{i,m,q}=\\operatorname{clip}\\!\\left(\\frac{\\max_{m\\prime} v_{i,m\\prime,q}-v_{i,m,q}}{\\max_{m\\prime} v_{i,m\\prime,q}-\\min_{m\\prime} v_{i,m\\prime,q}},0,1\\right)\\quad\\text{(minimize)}\\]'); ?></div>
				<div class="ao_l_math"><?php echo ao_l_escape('\\[z_{i,m,q}=\\operatorname{clip}\\!\\left(\\frac{v_{i,m,q}-\\min_{m\\prime} v_{i,m\\prime,q}}{\\max_{m\\prime} v_{i,m\\prime,q}-\\min_{m\\prime} v_{i,m\\prime,q}},0,1\\right)\\quad\\text{(maximize)}\\]'); ?></div>
				<div class="ao_l_math"><?php echo ao_l_escape('\\[\\max_{m\\prime} v_{i,m\\prime,q}=\\min_{m\\prime} v_{i,m\\prime,q}\\;\\Longrightarrow\\;z_{i,m,q}=0.5\\quad\\text{(all measured models tied)}\\]'); ?></div>
			</div>
			<div class="ao_l_method_card">
				<h3>4. Case and group score</h3>
				<div class="ao_l_math"><?php echo ao_l_escape('\\[c_{i,m}=\\frac{1}{Q_i}\\sum_{q=1}^{Q_i} z_{i,m,q}\\qquad \\mathrm{score}(g,m)=\\frac{1}{N_g}\\sum_{i\\in g} c_{i,m}\\qquad \\hat{m}(g)=\\arg\\max_m \\mathrm{score}(g,m)\\]'); ?></div>
				<div class="ao_l_math"><?php echo ao_l_escape('\\[\\mathrm{score}_{\\mathrm{both}}(g,m)=\\frac{1}{2}\\left(\\mathrm{score}_{\\mathrm{best\\ so\\ far}}(g,m)+\\mathrm{score}_{\\mathrm{final}}(g,m)\\right)\\]'); ?></div>
			</div>
		</div>

		<h3>Notation</h3>
		<ul class="ao_l_score_defs">
			<li><strong>J</strong> = objective printed by a case formula. It is minimized unless the matching result name says <code>=max</code>.</li>
			<li><strong>y<sub>i,m,s,t</sub></strong> = measured objective value for case <code>i</code>, model <code>m</code>, seed <code>s</code> and trial <code>t</code>. <strong>T</strong> = trials per seed, <strong>S</strong> = seeds, <strong>q</strong> = one result/objective of the case, <strong>Q<sub>i</sub></strong> = number of results of case i.</li>
			<li><strong>b</strong> = running best so far, <strong>a</strong> = area under the best-so-far curve divided by T (AUC), <strong>f</strong> = final running best, <strong>v</strong> = mean over seeds, <strong>z</strong> = normalized value, <strong>c</strong> = case score, <strong>g</strong> = problem class, <strong>N<sub>g</sub></strong> = measured cases in class g.</li>
			<li><strong>Functions:</strong> <code>min</code>, <code>max</code>, <code>|x|</code> = absolute value, <code>sqrt(x)</code> = square root, <code>exp(x)=e<sup>x</sup></code>, <code>ln(x)</code> = natural logarithm, <code>log2</code>, <code>log10</code>, <code>sin</code>, <code>cos</code>, <code>floor(x)</code> = largest integer not above x, <code>clip(x,l,u)=min(max(x,l),u)</code>, <code>R<sup>n</sup></code> = n-dimensional real vector, <code>N(mu,sigma<sup>2</sup>)</code> = normal distribution.</li>
			<li><strong>Direction:</strong> every <code>result_names</code> entry is interpreted as written. <code>loss=min</code> is better when smaller; <code>reward=max</code> is better when larger. A dash in a score means “not measured”, not zero.</li>
		</ul>

		<h3>Per-case protocols</h3>
		<p class="ao_l_note">Each entry lists the exact parameter bounds, the data/model construction, the evaluator objective and the output names used by the scoring pipeline. Symbols that occur only in one objective are defined directly under that objective.</p>
		<?php
			$protocol_catalog_groups = isset($catalog["problem_groups"]) && is_array($catalog["problem_groups"]) ? $catalog["problem_groups"] : array();
			ksort($protocol_catalog_groups);
		?>
		<?php if (!count($protocol_catalog_groups)): ?>
			<p class="ao_l_muted">The catalog is not available on this host.</p>
		<?php else: ?>
			<div class="ao_l_protocol_list">
			<?php foreach ($protocol_catalog_groups as $protocol_id => $protocol_group): ?>
				<?php
					if (!is_array($protocol_group)) {
						continue;
					}
					$protocol_id = (string)$protocol_id;
					$protocol_title = isset($protocol_group["title"]) ? (string)$protocol_group["title"] : $protocol_id;
					$protocol_description = isset($protocol_group["description"]) ? (string)$protocol_group["description"] : "";
					$protocol_steps = isset($protocol_group["test_protocol"]) && is_array($protocol_group["test_protocol"]) ? $protocol_group["test_protocol"] : array();
					$protocol_formula = isset($protocol_group["formula"]) ? trim((string)$protocol_group["formula"]) : "";
					$protocol_symbols = isset($protocol_group["formula_symbols"]) && is_array($protocol_group["formula_symbols"]) ? $protocol_group["formula_symbols"] : array();
					$protocol_parameters = isset($protocol_group["parameters"]) && is_array($protocol_group["parameters"]) ? $protocol_group["parameters"] : array();
					$protocol_defaults = isset($protocol_group["parameter_defaults"]) && is_array($protocol_group["parameter_defaults"]) ? $protocol_group["parameter_defaults"] : array();
					$protocol_results = isset($protocol_group["result_names"]) && is_array($protocol_group["result_names"]) ? $protocol_group["result_names"] : array();
					$protocol_command = isset($protocol_group["run_program"]) ? (string)$protocol_group["run_program"] : "";
					$protocol_facts = array(count($protocol_parameters) . " parameters");
					if (count($protocol_results)) {
						$protocol_facts[] = implode(", ", array_map("strval", $protocol_results));
					}
				?>
				<details class="ao_l_protocol">
					<summary>
						<span class="ao_l_protocol_title"><code><?php echo ao_l_escape($protocol_id); ?></code><strong><?php echo ao_l_escape($protocol_title); ?></strong></span>
						<span class="ao_l_protocol_facts"><?php echo ao_l_escape(implode(" · ", $protocol_facts)); ?></span>
					</summary>
					<div class="ao_l_protocol_body">
						<?php if ($protocol_description !== ""): ?>
							<p class="ao_l_protocol_desc"><?php echo ao_l_escape($protocol_description); ?></p>
						<?php endif; ?>
						<?php if (count($protocol_steps)): ?>
							<h4 class="ao_l_protocol_subhead">How the measurement is made</h4>
							<ol class="ao_l_protocol_steps">
								<?php foreach ($protocol_steps as $protocol_step): ?>
									<li><?php echo nl2br(ao_l_escape((string)$protocol_step)); ?></li>
								<?php endforeach; ?>
							</ol>
						<?php endif; ?>
						<?php if ($protocol_formula !== ""): ?>
							<h4 class="ao_l_protocol_subhead">Evaluator objective</h4>
							<?php if (count($protocol_symbols)): ?>
								<div class="ao_l_formula_symbols">
									<?php foreach ($protocol_symbols as $protocol_symbol): ?>
										<?php
											if (!is_array($protocol_symbol)) {
												continue;
											}
											$symbol_text = isset($protocol_symbol["symbol"]) ? (string)$protocol_symbol["symbol"] : "";
											$symbol_name = isset($protocol_symbol["name"]) ? (string)$protocol_symbol["name"] : "";
										?>
										<span><strong><?php echo ao_l_escape($symbol_text); ?></strong> = <?php echo ao_l_escape($symbol_name); ?></span>
									<?php endforeach; ?>
								</div>
							<?php endif; ?>
							<div class="ao_l_formula"><div class="ao_l_math"><?php echo ao_l_escape("\\[" . $protocol_formula . "\\]"); ?></div></div>
						<?php endif; ?>
						<div class="ao_l_protocol_meta">
							<div>
								<h4 class="ao_l_protocol_subhead">Parameters and bounds</h4>
								<?php if (count($protocol_parameters)): ?>
									<div class="ao_l_protocol_param_wrap">
										<table class="ao_l_table">
											<thead><tr><th>Parameter</th><th>Kind</th><th>Range or choices</th><th>Default</th></tr></thead>
											<tbody>
											<?php foreach ($protocol_parameters as $protocol_parameter): ?>
												<?php
													if (!is_array($protocol_parameter) || !count($protocol_parameter)) {
														continue;
													}
													$parameter_name = isset($protocol_parameter[0]) ? (string)$protocol_parameter[0] : "";
													$parameter_kind = isset($protocol_parameter[1]) ? strtolower((string)$protocol_parameter[1]) : "unknown";
													$parameter_default = array_key_exists($parameter_name, $protocol_defaults) ? (string)$protocol_defaults[$parameter_name] : "—";
													if ($parameter_kind === "range" && count($protocol_parameter) >= 5) {
														$parameter_bounds = (string)$protocol_parameter[2] . " – " . (string)$protocol_parameter[3] . " (" . (string)$protocol_parameter[4] . ")";
														if (isset($protocol_parameter[5]) && strtolower((string)$protocol_parameter[5]) === "true") {
															$parameter_bounds .= ", log scale";
														}
													} else {
														$parameter_bounds = implode(", ", array_map("strval", array_slice($protocol_parameter, 2)));
													}
												?>
												<tr>
													<td><code><?php echo ao_l_escape($parameter_name); ?></code></td>
													<td><?php echo ao_l_escape($parameter_kind); ?></td>
													<td><?php echo ao_l_escape($parameter_bounds); ?></td>
													<td><code><?php echo ao_l_escape($parameter_default); ?></code></td>
												</tr>
											<?php endforeach; ?>
											</tbody>
										</table>
									</div>
								<?php else: ?>
									<p class="ao_l_muted">No tuned parameters.</p>
								<?php endif; ?>
							</div>
							<div>
								<h4 class="ao_l_protocol_subhead">Outputs and execution</h4>
								<ul class="ao_l_protocol_outputs">
									<li><strong>Result names:</strong> <?php echo count($protocol_results) ? ao_l_escape(implode(", ", array_map("strval", $protocol_results))) : "—"; ?></li>
									<li><strong>Score direction:</strong> <?php echo ao_l_escape(count($protocol_results) ? "parsed from each result name (=min or =max)" : "no result name declared"); ?></li>
									<li><strong>Run program:</strong><code class="ao_l_protocol_command"><?php echo ao_l_escape($protocol_command); ?></code></li>
								</ul>
							</div>
						</div>
					</div>
				</details>
			<?php endforeach; ?>
			</div>
		<?php endif; ?>
		</section>

		<section class="ao_l_tab_panel" data-tab-panel="overview">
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

		</section>

		<section class="ao_l_tab_panel" data-tab-panel="experiments">
			<h2>Single experiments</h2>
			<p class="ao_l_note">Each row is one measured run from the meta index, the learning provenance, or a recorded real AUTO run. The run folder is the authoritative location. Use <strong>Show parameter/results CSV</strong> to load that run's <code>results.csv</code> as a table. If the folder is not present on this host, the table says so instead of inventing values.</p>
			<?php
				$meta_entries = ao_l_read_meta_runs($meta_file);
				$experiments = ao_l_experiment_rows($learning, $meta_entries);
			?>
			<?php if (count($experiments)): ?>
				<div class="ao_l_experiment_toolbar">
					<span class="ao_l_chip"><?php echo ao_l_escape((string)count($experiments)); ?> experiments</span>
					<label>Filter <input type="search" id="ao_l_experiment_filter" placeholder="model, case, setting or run folder"></label>
				</div>
				<div class="ao_l_experiment_wrap">
					<table class="ao_l_table ao_l_experiment_table" id="ao_l_experiment_table">
						<thead><tr><th>Case</th><th>Model</th><th>Seed</th><th>Setting / meta run</th><th>Best recorded result</th><th>Trials</th><th>Runtime</th><th>Status</th><th>Run folder</th><th>CSV</th></tr></thead>
						<tbody>
						<?php foreach ($experiments as $experiment): ?>
							<?php
								$search_text = strtolower(implode(" ", array(
									$experiment["case_id"],
									$experiment["case_description"],
									$experiment["model"],
									$experiment["setting_id"],
									$experiment["meta_run_name"],
									$experiment["run_folder"],
									implode(" ", $experiment["labels"]),
								)));
								$status_text = $experiment["success"] === true ? "success" : ($experiment["success"] === false ? "failed" : "unknown");
								if ($experiment["exit_code"] !== null) {
									$status_text .= " (exit " . $experiment["exit_code"] . ")";
								}
							?>
							<tr class="ao_l_experiment_row" data-search="<?php echo ao_l_escape($search_text); ?>">
								<td><code><?php echo ao_l_escape($experiment["case_id"] !== "" ? $experiment["case_id"] : "—"); ?></code><?php if ($experiment["case_description"] !== ""): ?><span class="ao_l_experiment_sub"><?php echo ao_l_escape($experiment["case_description"]); ?></span><?php endif; ?></td>
								<td><code><?php echo ao_l_escape($experiment["model"] !== "" ? $experiment["model"] : "—"); ?></code></td>
								<td><?php echo $experiment["seed"] === null ? "<span class='ao_l_muted'>—</span>" : ao_l_escape((string)$experiment["seed"]); ?></td>
								<td><?php echo ao_l_escape($experiment["setting_id"] !== "" ? $experiment["setting_id"] : "—"); ?><span class="ao_l_experiment_sub"><?php echo ao_l_escape($experiment["meta_run_name"]); ?></span></td>
								<td><?php echo ao_l_escape(ao_l_experiment_result_summary($experiment)); ?></td>
								<td><?php echo $experiment["n_observations"] === null ? "<span class='ao_l_muted'>—</span>" : ao_l_escape((string)$experiment["n_observations"]); ?></td>
								<td><?php echo $experiment["runtime_seconds"] === null ? "<span class='ao_l_muted'>—</span>" : ao_l_number($experiment["runtime_seconds"], 1) . " s"; ?></td>
								<td><?php echo ao_l_escape($status_text); ?></td>
								<td><code class="ao_l_run_folder"><?php echo $experiment["run_folder"] !== "" ? ao_l_escape($experiment["run_folder"]) : "<span class='ao_l_muted'>not recorded</span>"; ?></code></td>
								<td><?php if ($experiment["run_folder"] !== ""): ?><button type="button" class="ao_l_run_toggle" data-run="<?php echo ao_l_escape(rawurlencode($experiment["run_folder"])); ?>">Show parameter/results CSV</button><?php else: ?><span class="ao_l_muted">no results.csv</span><?php endif; ?></td>
							</tr>
						<?php endforeach; ?>
						</tbody>
					</table>
				</div>
			<?php else: ?>
				<p class="ao_l_muted">No single experiments are recorded yet. Run the learning benchmark or a real AUTO run to populate this list.</p>
			<?php endif; ?>
		</section>	<?php endif; ?>
</div>
<?php js("libs/plotly-latest.min.js"); ?>
<script>
	(function () {
		function renderPlots() {
			if (!window.Plotly || typeof window.Plotly.newPlot !== "function") {
				window.setTimeout(renderPlots, 100);
				return;
			}
			var nodes = Array.prototype.slice.call(document.querySelectorAll(".ao_l_plot[data-plot]"));
			nodes.forEach(function (node) {
				if (node.dataset.plotRendered === "1") {
					return;
				}
				var payload;
				try {
					payload = JSON.parse(node.getAttribute("data-plot") || "{}");
				} catch (error) {
					node.textContent = "Could not read plot data.";
					return;
				}
				if (!payload || !Array.isArray(payload.traces) || !payload.traces.length) {
					return;
				}
				var layout = payload.layout || {};
				var isPolar = payload.kind === "polar" || (payload.traces[0] && payload.traces[0].type === "scatterpolar");
				var isHeatmap = payload.kind === "heatmap";
				layout.autosize = true;
				if (!layout.height) {
					layout.height = isPolar ? 390 : (isHeatmap ? 560 : 330);
				}
				if (!layout.margin) {
					layout.margin = isPolar ? {l: 30, r: 178, t: 18, b: 28} : (isHeatmap ? {l: 170, r: 90, t: 20, b: 80} : {l: 58, r: 178, t: 22, b: 48});
				}
				if (!isHeatmap) {
					layout.legend = {
						orientation: "v",
						x: 1.02,
						y: 1,
						xanchor: "left",
						yanchor: "top",
						font: {size: 11},
						bgcolor: "rgba(255,255,255,0.92)",
						bordercolor: "#e2e8f0",
						borderwidth: 1
					};
				} else {
					layout.legend = {showlegend: false};
				}
				layout.paper_bgcolor = "rgba(0,0,0,0)";
				layout.plot_bgcolor = "#ffffff";
				layout.font = {color: "#334155", size: 12};
				var applyControls = function () {
					var controls = document.querySelector('[data-plot-controls="' + node.id + '"]');
					if (!controls) {
						return;
					}
					var boxes = Array.prototype.slice.call(controls.querySelectorAll("input[data-kind]"));
					var update = function () {
						var enabled = {run: true, mean: true, median: false};
						boxes.forEach(function (box) {
							enabled[box.getAttribute("data-kind")] = box.checked;
						});
						var visible = payload.traces.map(function (trace) {
							var kind = trace.meta && trace.meta.kind ? trace.meta.kind : "run";
							if (kind === "median") {
								return enabled.median ? true : "legendonly";
							}
							return !!enabled[kind];
						});
						Plotly.restyle(node, {visible: visible});
					};
					boxes.forEach(function (box) {
						box.addEventListener("change", update);
					});
					update();
				};
				try {
					var plotted = Plotly.newPlot(node, payload.traces, layout, {
						responsive: true,
						displaylogo: false,
						modeBarButtonsToRemove: ["lasso2d", "select2d"]
					});
					if (plotted && typeof plotted.then === "function") {
						plotted.then(function () {
							node.dataset.plotRendered = "1";
							applyControls();
						}).catch(function (error) {
							console.warn("AUTO learning Plotly render failed:", error);
							node.textContent = "Could not render this Plotly chart.";
						});
					} else {
						node.dataset.plotRendered = "1";
						applyControls();
					}
				} catch (error) {
					console.warn("AUTO learning Plotly render failed:", error);
					node.textContent = "Could not render this Plotly chart.";
				}
			});
		}
		if (document.readyState === "loading") {
			document.addEventListener("DOMContentLoaded", renderPlots);
		} else {
			renderPlots();
		}
	})();
	(function () {
		var buttons = Array.prototype.slice.call(document.querySelectorAll("[data-learning-tab]"));
		var panels = Array.prototype.slice.call(document.querySelectorAll("[data-tab-panel]"));
		if (!buttons.length || !panels.length) {
			return;
		}
		function activate(name) {
			buttons.forEach(function (button) {
				var active = button.getAttribute("data-learning-tab") === name;
				button.classList.toggle("is-active", active);
				button.setAttribute("aria-selected", active ? "true" : "false");
			});
			panels.forEach(function (panel) {
				panel.classList.toggle("is-active", panel.getAttribute("data-tab-panel") === name);
			});
		}
		buttons.forEach(function (button) {
			button.addEventListener("click", function () {
				activate(button.getAttribute("data-learning-tab"));
			});
		});
		var initiallyActive = document.querySelector("[data-learning-tab].is-active") || buttons[0];
		if (initiallyActive) {
			activate(initiallyActive.getAttribute("data-learning-tab"));
		}
	})();
	(function () {
		function closeScorePanels(except) {
			Array.prototype.slice.call(document.querySelectorAll(".ao_l_score_breakdown.is-open")).forEach(function (panel) {
				if (panel === except) {
					return;
				}
				panel.classList.remove("is-open");
				var toggle = document.querySelector('[data-score-toggle="' + panel.id + '"]');
				if (toggle) {
					toggle.classList.remove("is-open");
					toggle.setAttribute("aria-expanded", "false");
				}
			});
		}
		function toggleScore(row) {
			var panelId = row.getAttribute("data-score-toggle");
			var panel = panelId ? document.getElementById(panelId) : null;
			if (!panel) {
				return;
			}
			var opening = !panel.classList.contains("is-open");
			closeScorePanels(opening ? panel : null);
			panel.classList.toggle("is-open", opening);
			row.classList.toggle("is-open", opening);
			row.setAttribute("aria-expanded", opening ? "true" : "false");
		}
		document.addEventListener("click", function (event) {
			var row = event.target.closest(".ao_l_bar_clickable");
			if (row) {
				toggleScore(row);
			}
		});
		document.addEventListener("keydown", function (event) {
			if (event.key !== "Enter" && event.key !== " ") {
				return;
			}
			var row = document.activeElement && document.activeElement.closest ? document.activeElement.closest(".ao_l_bar_clickable") : null;
			if (row) {
				event.preventDefault();
				toggleScore(row);
			}
		});
	})();
	(function () {
		var overlay = document.createElement("div");
		overlay.className = "ao_l_lightbox";
		overlay.setAttribute("role", "dialog");
		overlay.setAttribute("aria-modal", "true");
		overlay.innerHTML = "<button type='button' class='ao_l_lightbox_close' aria-label='Close enlarged image'>×</button><img alt=''>";
		document.body.appendChild(overlay);
		var image = overlay.querySelector("img");
		var previousFocus = null;
		function closeLightbox() {
			overlay.classList.remove("is-open");
			document.body.classList.remove("ao_l_no_scroll");
			image.removeAttribute("src");
			if (previousFocus && previousFocus.focus) {
				previousFocus.focus();
			}
		}
		function openLightbox(link) {
			var source = link.getAttribute("href");
			if (!source) {
				return;
			}
			previousFocus = link;
			image.src = source;
			var thumb = link.querySelector("img");
			image.alt = link.getAttribute("data-lightbox") || (thumb ? thumb.alt : "") || "Enlarged example";
			overlay.classList.add("is-open");
			document.body.classList.add("ao_l_no_scroll");
			overlay.querySelector(".ao_l_lightbox_close").focus();
		}
		document.addEventListener("click", function (event) {
			var link = event.target.closest(".ao_l_example_link");
			if (link) {
				event.preventDefault();
				openLightbox(link);
				return;
			}
			if (event.target === overlay || event.target.closest(".ao_l_lightbox_close")) {
				closeLightbox();
			}
		});
		document.addEventListener("keydown", function (event) {
			if (event.key === "Escape" && overlay.classList.contains("is-open")) {
				closeLightbox();
			}
		});
	})();
</script>
<script>
	(function () {
		var filter = document.getElementById("ao_l_experiment_filter");
		if (filter) {
			var rows = Array.prototype.slice.call(document.querySelectorAll(".ao_l_experiment_row"));
			filter.addEventListener("input", function () {
				var query = (filter.value || "").toLowerCase().trim();
				rows.forEach(function (row) {
					var haystack = row.getAttribute("data-search") || "";
					row.classList.toggle("is-hidden", query !== "" && haystack.indexOf(query) === -1);
				});
			});
		}
	})();
	(function () {
		function textCell(value, tag) {
			var cell = document.createElement(tag || "td");
			cell.textContent = value === null || value === undefined ? "" : String(value);
			return cell;
		}
		function renderResultTable(payload) {
			var wrap = document.createElement("div");
			wrap.className = "ao_l_run_result";
			var summary = document.createElement("p");
			summary.className = "ao_l_run_note";
			var parts = [];
			if (payload.case_id) parts.push("case " + payload.case_id);
			if (payload.model) parts.push("model " + payload.model);
			if (payload.seed !== null && payload.seed !== undefined) parts.push("seed " + payload.seed);
			parts.push(payload.row_count + " CSV row" + (payload.row_count === 1 ? "" : "s"));
			if (payload.best_index !== null && payload.best_index !== undefined) parts.push("best row highlighted");
			if (payload.truncated) parts.push("showing first " + payload.row_count + " rows");
			summary.textContent = parts.join(" · ");
			wrap.appendChild(summary);
			if (payload.explanation) {
				var explanation = document.createElement("p");
				explanation.className = "ao_l_run_note";
				explanation.textContent = payload.explanation;
				wrap.appendChild(explanation);
			}
			var scroll = document.createElement("div");
			scroll.className = "ao_l_result_scroll";
			var table = document.createElement("table");
			table.className = "ao_l_table ao_l_result_table";
			var thead = document.createElement("thead");
			var headRow = document.createElement("tr");
			payload.columns.forEach(function (column) {
				var label = column.label || column.key;
				if (column.kind === "result" && column.mode) {
					label += " (" + column.mode + ")";
				}
				headRow.appendChild(textCell(label, "th"));
			});
			thead.appendChild(headRow);
			table.appendChild(thead);
			var tbody = document.createElement("tbody");
			payload.rows.forEach(function (row, index) {
				var tr = document.createElement("tr");
				if (payload.best_index === index) {
					tr.className = "is-best";
				}
				payload.columns.forEach(function (column) {
					tr.appendChild(textCell(row[column.key]));
				});
				tbody.appendChild(tr);
			});
			table.appendChild(tbody);
			scroll.appendChild(table);
			wrap.appendChild(scroll);
			return wrap;
		}
		function showRunError(host, message) {
			var error = document.createElement("div");
			error.className = "ao_l_run_error";
			error.textContent = message;
			host.replaceChildren(error);
		}
		document.addEventListener("click", function (event) {
			var button = event.target.closest(".ao_l_run_toggle");
			if (!button) {
				return;
			}
			var row = button.closest("tr");
			if (!row) {
				return;
			}
			var next = row.nextElementSibling;
			if (next && next.classList.contains("ao_l_run_detail")) {
				next.remove();
				button.setAttribute("aria-expanded", "false");
				button.textContent = "Show parameter/results CSV";
				return;
			}
			var detail = document.createElement("tr");
			detail.className = "ao_l_run_detail";
			var cell = document.createElement("td");
			cell.colSpan = row.children.length;
			var host = document.createElement("div");
			host.className = "ao_l_run_result";
			host.textContent = "Loading results.csv ...";
			cell.appendChild(host);
			detail.appendChild(cell);
			row.parentNode.insertBefore(detail, row.nextSibling);
			button.setAttribute("aria-expanded", "true");
			button.textContent = "Hide parameter/results CSV";
			var token = button.getAttribute("data-run") || "";
			fetch("auto_optimizer_results.php?run=" + token, {cache: "no-store"})
				.then(function (response) {
					return response.json().then(function (data) {
						return {ok: response.ok, data: data};
					}).catch(function () {
						return {ok: false, data: {error: "The results endpoint returned no valid JSON."}};
					});
				})
				.then(function (result) {
					if (!result.data || !result.data.ok) {
						showRunError(host, (result.data && result.data.error) ? result.data.error : "Could not load results.csv.");
						return;
					}
					host.replaceWith(renderResultTable(result.data));
				})
				.catch(function (error) {
					showRunError(host, "Could not load results.csv: " + error);
				});
		});
	})();
</script>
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
