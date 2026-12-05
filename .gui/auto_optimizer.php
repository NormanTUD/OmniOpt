<?php
	require "_header_base.php";

	function ao_safe_tools_file(string $name, string $base): ?string {
		$base_real = realpath($base);
		if ($base_real === false) {
			return null;
		}
		$candidate = realpath($base_real . DIRECTORY_SEPARATOR . $name);
		if ($candidate === false) {
			return null;
		}
		$prefix = rtrim($base_real, DIRECTORY_SEPARATOR) . DIRECTORY_SEPARATOR;
		if (strpos($candidate, $prefix) !== 0) {
			return null;
		}
		if (is_link($base_real . DIRECTORY_SEPARATOR . $name) || !is_file($candidate)) {
			return null;
		}
		$size = filesize($candidate);
		if ($size === false || $size > 8 * 1024 * 1024) {
			return null;
		}
		return $candidate;
	}

	$tools_dir = __DIR__ . "/../.tools";
	$meta_file = ao_safe_tools_file("meta_runs.jsonl", $tools_dir);
	$defaults_file = ao_safe_tools_file("auto_optimizer_defaults.json", $tools_dir);
	$decision_file = ao_safe_tools_file("decision.csv", $tools_dir);
	function ao_h($value): string {
		return htmlspecialchars((string)$value, ENT_QUOTES | ENT_SUBSTITUTE, "UTF-8");
	}
?>
<div class="content_box">
	<h1>AUTO optimizer runs</h1>
	<p>
		This page lists runs that used <code>--model AUTO</code>. Each entry points to a normal
		OmniOpt run folder and to the decision and metric files that explain the choices.
		The same index can be used to build a meta run from many individual runs.
	</p>
	<?php if ($defaults_file): ?>
		<p>Central defaults: <code><?php echo ao_h($defaults_file); ?></code></p>
	<?php else: ?>
		<p>No AUTO defaults file was found. Create <code>.tools/auto_optimizer_defaults.json</code> to edit the defaults.</p>
	<?php endif; ?>
	<?php if ($decision_file): ?>
		<p>Decision log: <code><?php echo ao_h($decision_file); ?></code></p>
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
					echo "<td>" . ao_h(isset($entry["experiment_name"]) ? $entry["experiment_name"] : "") . "</td>";
					echo "<td><code>" . ao_h($run_folder) . "</code></td>";
					echo "<td>" . ao_h(isset($entry["selected_model"]) ? $entry["selected_model"] : "") . "</td>";
					echo "<td>" . ao_h($labels !== "" ? $labels : (isset($entry["top_group"]) ? $entry["top_group"] : "")) . "</td>";
					echo "<td>" . ao_h(isset($entry["n_observations"]) ? (string)$entry["n_observations"] : "") . "</td>";
					echo "<td><code>" . ao_h(isset($entry["site_signature"]) ? $entry["site_signature"] : "") . "</code></td>";
					echo "<td>" . ao_h($explanation) . "</td>";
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
