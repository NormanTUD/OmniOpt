<?php
	require __DIR__ . "/auto_optimizer_security.php";

	$tools_dir = __DIR__ . "/../.tools";
	$stats_file = ao_safe_tools_file("meta_run_stats.json", $tools_dir);
	$stats = ao_read_json_file($stats_file);
	if (!is_array($stats)) {
		$stats = array("version" => 1, "meta_runs" => array());
	}

	header("Content-Type: application/json; charset=utf-8");
	header("X-Content-Type-Options: nosniff");
	header("Cache-Control: no-store, max-age=0");
	echo json_encode($stats, JSON_HEX_TAG | JSON_HEX_AMP | JSON_HEX_APOS | JSON_HEX_QUOT | JSON_UNESCAPED_SLASHES);
?>
