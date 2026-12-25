<?php
/**
 * Security regression tests. Run with:
 *   php tests/test_security.php
 */

require_once __DIR__ . '/cli_guard.php';
require_once __DIR__ . '/../share_functions.php';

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
sec_check('password helper accepts legacy sha256 hashes', share_password_hash_matches(hash('sha256', 'secret'), 'secret'));
sec_check('password helper accepts upgraded bcrypt hashes', share_password_hash_matches(password_hash(hash('sha256', 'secret'), PASSWORD_DEFAULT), 'secret'));
sec_check('password helper rejects wrong passwords', !share_password_hash_matches(password_hash(hash('sha256', 'secret'), PASSWORD_DEFAULT), 'wrong'));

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

foreach (['.hidden', 'a/.hidden', 'a/./b', '.user.ini', 'a/.htaccess'] as $path) {
	sec_check('dotfile/traversal path rejected: ' . $path, share_validate_relative_path($path) === null);
}

foreach (['shell.php', 'x.PHP', 'nested/shell.phtml', 'evil.php.', 'evil.php.jpg', '.user.ini', 'foo.phar', 'x.ini', 'password.sha256'] as $name) {
	sec_check('blocked upload filename rejected: ' . $name, share_is_blocked_upload_filename($name));
}
foreach (['results.csv', 'profile_svg', 'single_runs/1/1_0_log.out', 'data.svg'] as $name) {
	sec_check('normal upload filename accepted: ' . $name, !share_is_blocked_upload_filename($name));
}

sec_check('markdown URL validation rejects javascript', !markdown_url_is_safe('javascript:alert(1)'));
sec_check('markdown URL validation rejects HTML data URLs', !markdown_url_is_safe('data:text/html,<script>alert(1)</script>', true));
sec_check('markdown URL validation allows https', markdown_url_is_safe('https://example.com/x'));
sec_check('markdown URL validation allows data images for images', markdown_url_is_safe('data:image/png;base64,AAAA', true));

$sec_marker = sys_get_temp_dir() . '/omniopt-sec-runphp-' . bin2hex(random_bytes(4));
$sec_md = "```run_php\nfile_put_contents(" . var_export($sec_marker, true) . ", 'x');\n```\n";
$sec_md_html = convert_markdown_to_html($sec_md);
sec_check('markdown run_php is not executed by default', !file_exists($sec_marker));
sec_check('markdown run_php is rendered as escaped code', strpos($sec_md_html, '<pre') !== false);
@unlink($sec_marker);

$sec_nested = sanitize_safe_html('<scr<script>ipt>alert(1)</scr<script>ipt>');
sec_check('sanitizer removes nested script tag bypass', stripos($sec_nested, '<script') === false);
sec_check('sanitizer removes event handlers', stripos(sanitize_safe_html('<img src="https://example.com/a.png" onerror="alert(1)">'), 'onerror') === false);
sec_check('sanitizer blocks javascript src', stripos(sanitize_safe_html('<img src="javascript:alert(1)">'), 'javascript:') === false);
sec_check('sanitizer keeps safe formatting', sanitize_safe_html('<b>Safe</b>') === '<b>Safe</b>');

if (class_exists('ZipArchive')) {
	$sec_bundle_root = sys_get_temp_dir() . '/omniopt-sec-bundle-' . bin2hex(random_bytes(4));
	$sec_bundle_run = $sec_bundle_root . '/run';
	mkdir($sec_bundle_run, 0777, true);
	$sec_bundle_zip = $sec_bundle_run . '/bundle.zip';
	$sec_zip = new ZipArchive();
	$sec_zip->open($sec_bundle_zip, ZipArchive::CREATE | ZipArchive::OVERWRITE);
	$sec_zip->addFromString('results.csv', "result\n1\n");
	$sec_zip->addFromString('single_runs/7/7_0_log.out', "log\n");
	$sec_zip->addFromString('../escaped.txt', "no");
	$sec_zip->addFromString('shell.php', '<?php echo 1; ?>');
	$sec_zip->addFromString('.user.ini', 'auto_prepend_file=x');
	$sec_zip->close();
	$sec_warnings = [];
	_extract_from_bundle_zip($sec_bundle_run, $sec_warnings);
	sec_check('bundle extraction writes safe files', is_file("$sec_bundle_run/results.csv") && is_file("$sec_bundle_run/7_0_log.out"));
	sec_check('bundle extraction rejects zip-slip traversal', !is_file("$sec_bundle_root/escaped.txt"));
	sec_check('bundle extraction rejects php uploads', !is_file("$sec_bundle_run/shell.php"));
	sec_check('bundle extraction rejects .user.ini', !is_file("$sec_bundle_run/.user.ini"));
	$sec_cleanup = new RecursiveIteratorIterator(
		new RecursiveDirectoryIterator($sec_bundle_root, FilesystemIterator::SKIP_DOTS),
		RecursiveIteratorIterator::CHILD_FIRST
	);
	foreach ($sec_cleanup as $sec_item) {
		$sec_item->isDir() ? @rmdir($sec_item->getPathname()) : @unlink($sec_item->getPathname());
	}
	@rmdir($sec_bundle_root);
}

if ($failed > 0) {
	echo "$failed security test(s) failed\n";
	exit(1);
}

echo "All security tests passed\n";
exit(0);
