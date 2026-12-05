<?php
	require "_header_base.php";

	$meta_file = realpath(__DIR__ . "/../.tools/meta_runs.jsonl");
	$defaults_file = realpath(__DIR__ . "/../.tools/auto_optimizer_defaults.json");
	$decision_file = realpath(__DIR__ . "/../.tools/decision.csv");
?>
<div class="content_box">
	<h1>AUTO optimizer runs</h1>
	<p>
		This page lists runs that used <code>--model AUTO</code>. Each entry points to a normal
		OmniOpt run folder and to the decision and metric files that explain the choices.
		The same index can be used to build a meta run from many individual runs.
	</p>
	<?php if ($defaults_file): ?>
		<p>Central defaults: <code><?php echo htmlspecialchars($defaults_file); ?></code></p>
	<?php else: ?>
		<p>No AUTO defaults file was found. Create <code>.tools/auto_optimizer_defaults.json</code> to edit the defaults.</p>
	<?php endif; ?>
	<?php if ($decision_file): ?>
		<p>Decision log: <code><?php echo htmlspecialchars($decision_file); ?></code></p>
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
				$handle = fopen($meta_file, "r");
				if ($handle) {
					while (($line = fgets($handle)) !== false) {
						$line = trim($line);
						if ($line === "") {
							continue;
						}
						$entry = json_decode($line, true);
						if (!is_array($entry)) {
							continue;
						}
						$explanation = isset($entry["explanation"]) && is_array($entry["explanation"]) ? implode(" ", $entry["explanation"]) : "";
						$run_folder = isset($entry["run_folder"]) ? $entry["run_folder"] : "";
						$labels = isset($entry["labels"]) && is_array($entry["labels"]) ? implode(", ", $entry["labels"]) : "";
						echo "<tr>";
						echo "<td>" . htmlspecialchars(isset($entry["experiment_name"]) ? $entry["experiment_name"] : "") . "</td>";
						echo "<td><code>" . htmlspecialchars($run_folder) . "</code></td>";
						echo "<td>" . htmlspecialchars(isset($entry["selected_model"]) ? $entry["selected_model"] : "") . "</td>";
						echo "<td>" . htmlspecialchars($labels !== "" ? $labels : (isset($entry["top_group"]) ? $entry["top_group"] : "")) . "</td>";
						echo "<td>" . htmlspecialchars(isset($entry["n_observations"]) ? (string)$entry["n_observations"] : "") . "</td>";
						echo "<td><code>" . htmlspecialchars(isset($entry["site_signature"]) ? $entry["site_signature"] : "") . "</code></td>";
						echo "<td>" . htmlspecialchars($explanation) . "</td>";
						echo "</tr>";
					}
					fclose($handle);
				}
			?>
			</tbody>
		</table>
	<?php endif; ?>
</div>
<?php
	include("footer.php");
?>
