<?php
	require "_header_base.php";
	require __DIR__ . "/auto_optimizer_security.php";

	$tools_dir = __DIR__ . "/../.tools";
	$meta_file = ao_safe_tools_file("meta_runs.jsonl", $tools_dir);
	$stats_file = ao_safe_tools_file("meta_run_stats.json", $tools_dir);
	$defaults_file = ao_safe_tools_file("auto_optimizer_defaults.json", $tools_dir);
	$learning_file = ao_safe_tools_file("auto_optimizer_learning.json", $tools_dir, 67108864);
	$stats = ao_read_json_file($stats_file);
	$learning = ao_read_json_file($learning_file, 67108864);
?>
<div class="content_box">
	<h1>AUTO optimizer runs</h1>
	<p>
		This page lists developer meta runs and runs that used <code>--model AUTO</code>. Each entry points to a
		normal OmniOpt run folder. Every AUTO run keeps <code>decision.csv</code>, <code>metrics.jsonl</code>
		and <code>auto_optimizer_meta.json</code> in its run folder, so sharing the run sends the explanation with it.
		Developer runs with an explicit <code>--auto_optimizer_defaults_file</code> also write these files next to that
		configuration so benchmark runs can be aggregated.
	</p>
	<p>New to AUTO? Read the <a href="tutorials?tutorial=auto_optimizer">practical AUTO tutorial</a>.</p>
	<?php if ($defaults_file): ?>
		<p>Central defaults: <code>.tools/auto_optimizer_defaults.json</code></p>
	<?php else: ?>
		<p>No AUTO defaults file was found. Create <code>.tools/auto_optimizer_defaults.json</code> to edit the defaults.</p>
	<?php endif; ?>
	<?php if ($learning_file): ?>
		<p>Measured model knowledge: <code>.tools/auto_optimizer_learning.json</code> · <a href="auto_optimizer_learning">open the learning lab</a></p>
		<?php if (is_array($learning) && isset($learning["best_model_by_group"]) && is_array($learning["best_model_by_group"]) && count($learning["best_model_by_group"])): ?>
			<ul>
			<?php foreach ($learning["best_model_by_group"] as $group_name => $model_name): ?>
				<li><code><?php echo ao_escape($group_name); ?></code>: <strong><?php echo ao_escape($model_name); ?></strong></li>
			<?php endforeach; ?>
			</ul>
		<?php endif; ?>
	<?php else: ?>
		<p>No measured AUTO learning file exists yet. The multi-run training phase creates <code>.tools/auto_optimizer_learning.json</code>.</p>
	<?php endif; ?>
	<p>Per-run files: <code>decision.csv</code>, <code>metrics.jsonl</code> and <code>auto_optimizer_meta.json</code> inside the run folder.</p>
	<h2>Meta-run statistics</h2>
	<?php if (!is_array($stats) || !isset($stats["meta_runs"]) || !is_array($stats["meta_runs"]) || !count($stats["meta_runs"])): ?>
		<p>No meta-run statistics exist yet. Start one with <code>./omniopt_auto_meta</code>.</p>
	<?php else: ?>
		<p>The table compares AUTO settings and measured optimizer classes across seeds. Positive improvement is better than the baseline setting.</p>
		<table class="display">
			<thead>
				<tr>
					<th>Meta run</th>
					<th>Case</th>
					<th>Setting</th>
					<th>Result</th>
					<th>Runs</th>
					<th>Success</th>
					<th>Mean</th>
					<th>Std</th>
					<th>95% CI</th>
					<th>Best</th>
					<th>Improvement</th>
					<th>Relative %</th>
				</tr>
			</thead>
			<tbody>
			<?php
				$meta_runs = array_slice($stats["meta_runs"], -20);
				$stats_rows = 0;
				foreach ($meta_runs as $meta) {
					if (!is_array($meta) || !isset($meta["groups"]) || !is_array($meta["groups"])) {
						continue;
					}
					$meta_label = isset($meta["meta_run_name"]) ? $meta["meta_run_name"] : "";
					$baseline_label = isset($meta["baseline_setting"]) ? $meta["baseline_setting"] : "";
					foreach ($meta["groups"] as $group) {
						if (!is_array($group) || !isset($group["results"]) || !is_array($group["results"])) {
							continue;
						}
						foreach ($group["results"] as $result_name => $result_stats) {
							if ($stats_rows >= 500) {
								break 3;
							}
							$stats_rows += 1;
							$total = isset($group["total"]) ? ao_int($group["total"]) : 0;
							$success_count = isset($group["success_count"]) ? ao_int($group["success_count"]) : 0;
							$success_rate = isset($group["success_rate"]) ? ao_float($group["success_rate"]) * 100.0 : 0.0;
							echo "<tr>";
							$baseline_text = $baseline_label !== "" ? ("baseline " . ao_string($baseline_label)) : "";
							echo "<td>" . ao_escape($meta_label) . "<br><small>" . ao_escape($baseline_text) . "</small></td>";
							echo "<td>" . ao_escape(isset($group["case_id"]) ? $group["case_id"] : "") . "</td>";
							echo "<td>" . ao_escape(isset($group["setting_id"]) ? $group["setting_id"] : "") . "</td>";
							echo "<td>" . ao_escape($result_name) . " (" . ao_escape(isset($result_stats["mode"]) ? $result_stats["mode"] : "") . ")</td>";
							echo "<td>" . ao_escape($success_count . "/" . $total) . "</td>";
							echo "<td>" . ao_number($success_rate, 1) . "%</td>";
							echo "<td>" . ao_number(isset($result_stats["mean"]) ? $result_stats["mean"] : null) . "</td>";
							echo "<td>" . ao_number(isset($result_stats["std"]) ? $result_stats["std"] : null) . "</td>";
							echo "<td>" . ao_number(isset($result_stats["ci95"]) ? $result_stats["ci95"] : null) . "</td>";
							echo "<td>" . ao_number(isset($result_stats["best"]) ? $result_stats["best"] : null) . "</td>";
							echo "<td>" . ao_number(isset($result_stats["improvement"]) ? $result_stats["improvement"] : null) . "</td>";
							echo "<td>" . ao_number(isset($result_stats["relative_improvement_pct"]) ? $result_stats["relative_improvement_pct"] : null, 2) . "%</td>";
							echo "</tr>";
						}
					}
				}
			?>
			</tbody>
		</table>
	<?php endif; ?>
	<?php if (!$meta_file): ?>
		<p>No developer AUTO meta-run index exists yet. Normal AUTO runs keep their files in their run folder.</p>
	<?php else: ?>
		<table class="display">
			<thead>
				<tr>
					<th>Meta run</th>
					<th>Case</th>
					<th>Setting</th>
					<th>Seed</th>
					<th>Experiment</th>
					<th>Run folder</th>
					<th>Model</th>
					<th>Problem group</th>
					<th>Trials</th>
					<th>Site</th>
					<th>Explanation</th>
				</tr>
			</thead>
			<tbody>
			<?php
				$entries = array();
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
						$run_folder = isset($entry["run_folder"]) && is_string($entry["run_folder"]) ? $entry["run_folder"] : "";
						$entries[$run_folder !== "" ? $run_folder : ("line-" . $line_count)] = $entry;
					}
					fclose($handle);
				}
				foreach ($entries as $entry) {
					$explanation = isset($entry["explanation"]) && is_array($entry["explanation"]) ? implode(" ", array_map("ao_string", $entry["explanation"])) : "";
					$run_folder = isset($entry["run_folder"]) && is_string($entry["run_folder"]) ? $entry["run_folder"] : "";
					$labels = isset($entry["labels"]) && is_array($entry["labels"]) ? implode(", ", array_map("ao_string", $entry["labels"])) : "";
					echo "<tr>";
					echo "<td>" . ao_escape(isset($entry["meta_run_name"]) ? $entry["meta_run_name"] : "") . "</td>";
					echo "<td>" . ao_escape(isset($entry["case_id"]) ? $entry["case_id"] : "") . "</td>";
					echo "<td>" . ao_escape(isset($entry["setting_id"]) ? $entry["setting_id"] : "") . "</td>";
					echo "<td>" . ao_escape(isset($entry["seed"]) ? $entry["seed"] : "") . "</td>";
					echo "<td>" . ao_escape(isset($entry["experiment_name"]) ? $entry["experiment_name"] : "") . "</td>";
					echo "<td><code>" . ao_escape($run_folder) . "</code></td>";
					echo "<td>" . ao_escape(isset($entry["selected_model"]) ? $entry["selected_model"] : "") . "</td>";
					echo "<td>" . ao_escape($labels !== "" ? $labels : (isset($entry["top_group"]) ? $entry["top_group"] : "")) . "</td>";
					echo "<td>" . ao_escape(isset($entry["n_observations"]) ? $entry["n_observations"] : "") . "</td>";
					echo "<td><code>" . ao_escape(isset($entry["site_signature"]) ? $entry["site_signature"] : "") . "</code></td>";
					echo "<td>" . ao_escape($explanation) . "</td>";
					echo "</tr>";
				}
			?>
			</tbody>
		</table>
	<?php endif; ?>
	<?php
		$last_generated = "";
		if (is_array($stats) && isset($stats["meta_runs"]) && is_array($stats["meta_runs"])) {
			foreach ($stats["meta_runs"] as $meta_entry) {
				if (is_array($meta_entry) && isset($meta_entry["generated_at"])) {
					$last_generated = ao_string($meta_entry["generated_at"]);
				}
			}
		}
	?>
	<div id="auto_live_status" data-last="<?php echo ao_escape($last_generated); ?>">Live statistics every five seconds.</div>
	<script>
		(function () {
			const statusElement = document.getElementById("auto_live_status");
			if (!statusElement) {
				return;
			}
			const initialStamp = statusElement.getAttribute("data-last") || "";
			async function pollLiveStatistics() {
				try {
					const response = await fetch("auto_optimizer_live.php", {cache: "no-store"});
					if (!response.ok) {
						throw new Error("HTTP " + response.status);
					}
					const data = await response.json();
					const runs = Array.isArray(data.meta_runs) ? data.meta_runs : [];
					const lastRun = runs.length ? runs[runs.length - 1] : null;
					const stamp = lastRun && lastRun.generated_at ? String(lastRun.generated_at) : "";
					if (!stamp) {
						statusElement.textContent = "No live meta statistics yet.";
						return;
					}
					statusElement.textContent = "Live statistics updated: " + stamp;
					if (initialStamp && stamp !== initialStamp) {
						window.location.reload();
					}
				} catch (error) {
					statusElement.textContent = "Live statistics could not be loaded.";
				}
			}
			window.setInterval(pollLiveStatistics, 5000);
			pollLiveStatistics();
		})();
	</script>
</div>
<?php
	include("footer.php");
?>
