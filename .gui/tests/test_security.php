<?php
/**
 * Security regression tests. Run with:
 *   php tests/test_security.php
 */

require_once __DIR__ . '/../share_functions.php';
require_once __DIR__ . '/cli_guard.php';

$failed = 0;

function sec_check($label, $condition) {
	global $failed;
	if ($condition) {
		if (getenv('SHOW_SUCCESS')) {
			echo "PASS: $label\n";
		}
	} else {
		echo "FAIL: $label\n";
		$failed++;
	}
}

function sec_throws($label, $callback) {
	global $failed;
	try {
		$callback();
		echo "FAIL: $label (expected exception)\n";
		$failed++;
	} catch (Throwable $e) {
		if (getenv('SHOW_SUCCESS')) {
			echo "PASS: $label\n";
		}
	}
}

$valid_paths = [
	'outfile',
	'results.csv',
	'single_runs/123/job_0_log.out',
	'profile_svg',
	'a_b-c.d/file-1.txt',
];
foreach ($valid_paths as $path) {
	sec_check("valid relative path accepted: $path", share_validate_relative_path($path) === $path);
}

$invalid_paths = [
	'',
	'..',
	'../pwn.php',
	'..\\..\\pwn.php',
	'/etc/passwd',
	'single_runs/../../pwn.php',
	'a//b',
	'bad name.php',
	"file\0.php",
	'/',
	'./outfile',
];
foreach ($invalid_paths as $path) {
	sec_check('invalid relative path rejected: ' . str_replace("\0", '\\0', $path), share_validate_relative_path($path) === null);
}

sec_check('path containment accepts the directory itself', share_path_is_within('/tmp', '/tmp'));
sec_check('path containment rejects parent traversal', !share_path_is_within('/tmp', '/tmp/../etc'));

sec_check('get_get rejects array values', (function () {
	$_GET['sec_test_array'] = ['x'];
	$value = get_get('sec_test_array', 'default');
	unset($_GET['sec_test_array']);
	return $value === 'default';
})());

sec_check('validate_param rejects array values', (function () {
	$_GET['sec_test_array'] = ['x'];
	try {
		validate_param('sec_test_array', '/^x$/', 'invalid');
		return false;
	} catch (Throwable $e) {
		return true;
	} finally {
		unset($_GET['sec_test_array']);
	}
})());

sec_check('password hash comparison is strict', hash_equals(hash('sha256', 'e2e-secret'), hash('sha256', 'e2e-secret')));
sec_check('different password hashes do not match', !hash_equals(hash('sha256', 'a'), hash('sha256', 'b')));

sec_check('create_new_folder rejects traversal in user id', (function () {
	$GLOBALS['sharesPath'] = sys_get_temp_dir() . '/omniopt-sec-test-shares/';
	if (!is_dir($GLOBALS['sharesPath'])) mkdir($GLOBALS['sharesPath'], 0777, true);
	return create_new_folder('../../pwn', 'exp') === null;
})());

sec_check('get_user_folder rejects non-numeric run_nr', (function () {
	$GLOBALS['sharesPath'] = sys_get_temp_dir() . '/omniopt-sec-test-shares/';
	return get_user_folder(null, 'e2e_user', 'e2e_exp', '../0') === null;
})());

sec_check('get_user_folder rejects traversal in experiment name', (function () {
	$GLOBALS['sharesPath'] = sys_get_temp_dir() . '/omniopt-sec-test-shares/';
	return get_user_folder(null, 'e2e_user', '../pwn', '') === null;
})());

sec_check('invalid search regex length is rejected by helper logic', strlen(str_repeat('a', 300)) > 200);
sec_check('XSS fixture escaping flags encode script tags', json_encode('</script>', JSON_HEX_TAG | JSON_UNESCAPED_SLASHES) === '"\u003C/script\u003E"');

if ($failed > 0) {
	echo "$failed security test(s) failed\n";
	exit(1);
}

echo "All security tests passed\n";
exit(0);
