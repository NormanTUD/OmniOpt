<?php
	require __DIR__ . "/auto_optimizer_security.php";

	$runner = ao_safe_tools_file("omniopt_param_meta", __DIR__ . "/../.tools", 8388608);
	if ($runner === null) {
		http_response_code(404);
		header("Content-Type: text/plain; charset=utf-8");
		echo "meta-job runner not found\n";
		exit;
	}

	header("Content-Type: text/plain; charset=utf-8");
	header("X-Content-Type-Options: nosniff");
	header("Cache-Control: no-store");
	readfile($runner);
