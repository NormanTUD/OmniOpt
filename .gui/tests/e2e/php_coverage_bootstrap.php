<?php
$omniopt_e2e_cov_dir = getenv('OMNIOPT_E2E_COVERAGE_DIR');
if (!$omniopt_e2e_cov_dir && isset($_SERVER['OMNIOPT_E2E_COVERAGE_DIR'])) $omniopt_e2e_cov_dir = $_SERVER['OMNIOPT_E2E_COVERAGE_DIR'];
if (PHP_SAPI === 'cli' || !$omniopt_e2e_cov_dir || !extension_loaded('xdebug') || !function_exists('xdebug_start_code_coverage')) {
	return;
}
if (!is_dir($omniopt_e2e_cov_dir)) {
	@mkdir($omniopt_e2e_cov_dir, 0777, true);
}
$omniopt_e2e_flags = 0;
if (defined('XDEBUG_CC_UNUSED')) $omniopt_e2e_flags |= XDEBUG_CC_UNUSED;
if (defined('XDEBUG_CC_DEAD_CODE')) $omniopt_e2e_flags |= XDEBUG_CC_DEAD_CODE;
xdebug_start_code_coverage($omniopt_e2e_flags);
register_shutdown_function(function () use ($omniopt_e2e_cov_dir) {
	if (!function_exists('xdebug_get_code_coverage')) return;
	$data = xdebug_get_code_coverage();
	$file = rtrim($omniopt_e2e_cov_dir, '/') . '/coverage-e2e-' . getmypid() . '-' . bin2hex(random_bytes(4)) . '.json';
	@file_put_contents($file, json_encode($data));
});
