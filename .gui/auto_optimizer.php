<?php
	require "_header_base.php";
	require __DIR__ . "/auto_optimizer_security.php";

	$tools_dir = __DIR__ . "/../.tools";
	$meta_file = ao_safe_tools_file("meta_runs.jsonl", $tools_dir);
	$defaults_file = ao_safe_tools_file("auto_optimizer_defaults.json", $tools_dir);
	$decision_file = ao_safe_tools_file("decision.csv", $tools_dir);
?>
<div class="content_box">
	<h1>AUTO optimizer runs</h1>
	<p>
		This page lists runs that used <code>--model AUTO</code>. Each entry points to a normal
		OmniOpt run folder and to the decision and metric files that explain the choices.
		The same index can be used to build a meta run from many individual runs.
	</p>
	<?php if ($defaults_file): ?>
		<p>Central defaults: <code><?php echo ao_escape($defaults_file); ?></code></p>
	<?php else: ?>
		<p>No AUTO defaults file was found. Create <code>.tools/auto_optimizer_defaults.json</code> to edit the defaults.</p>
	<?php endif; ?>
	<?php if ($decision_file): ?>
		<p>Decision log: <code><?php echo ao_escape($decision_file); ?></code></p>
	<?php endif; ?>
	<?php if (!$meta_file): ?>
		<p>No AUTO meta run index exists yet. Start a run with <code>--model AUTO</code>.</p>
	<?php else: ?>
		<table class="display">
			<thead>
				<tr>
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
					$explanation = isset($entry["explanation"]) && is_array($entry["explanation"]) ? implode(" ", $entry["explanation"]) : "";
					$run_folder = isset($entry["run_folder"]) && is_string($entry["run_folder"]) ? $entry["run_folder"] : "";
					$labels = isset($entry["labels"]) && is_array($entry["labels"]) ? implode(", ", $entry["labels"]) : "";
					echo "<tr>";
					echo "<td>" . ao_escape(isset($entry["experiment_name"]) ? $entry["experiment_name"] : "") . "</td>";
					echo "<td><code>" . ao_escape($run_folder) . "</code></td>";
					echo "<td>" . ao_escape(isset($entry["selected_model"]) ? $entry["selected_model"] : "") . "</td>";
					echo "<td>" . ao_escape($labels !== "" ? $labels : (isset($entry["top_group"]) ? $entry["top_group"] : "")) . "</td>";
					echo "<td>" . ao_escape(isset($entry["n_observations"]) ? (string)$entry["n_observations"] : "") . "</td>";
					echo "<td><code>" . ao_escape(isset($entry["site_signature"]) ? $entry["site_signature"] : "") . "</code></td>";
					echo "<td>" . ao_escape($explanation) . "</td>";
					echo "</tr>";
				}
			?>
			</tbody>
		</table>
	<?php endif; ?>
</div>
<?php
	include("footer.php");
?>
