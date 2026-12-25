<?php
	require_once __DIR__ . '/_functions.php';
	require_once __DIR__ . '/share_functions.php';

	$file = get_get("file");

	if (!is_string($file) || $file === "") {
		http_response_code(400);
		header('Content-Type: text/plain; charset=utf-8');
		echo "Invalid path";
		exit;
	}

	$shares_real = realpath($GLOBALS["sharesPath"]);
	$real = realpath($file);
	if ($shares_real === false || $real === false || !is_file($real)
		|| strpos($real, rtrim($shares_real, DIRECTORY_SEPARATOR) . DIRECTORY_SEPARATOR) !== 0
		|| basename($real) !== "profile_svg"
		|| !is_valid_svg_file($real)) {
		http_response_code(404);
		header('Content-Type: text/plain; charset=utf-8');
		echo "Invalid path";
		exit;
	}

	if (!share_authenticate_run(dirname($real), get_get("password"))) {
		http_response_code(403);
		header('Content-Type: text/plain; charset=utf-8');
		header('X-Content-Type-Options: nosniff');
		echo "Password required";
		exit;
	}

	header('Content-Type: image/svg+xml');
	header('X-Content-Type-Options: nosniff');
	header("Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; sandbox");
	header('Cache-Control: no-store');
	echo file_get_contents($real);
?>
