<?php
require_once __DIR__ . '/../cli_guard.php';

$root = dirname(__DIR__, 2);
$shares = $root . '/shares';
$tools = getenv('E2E_TOOLS_DIR') ?: (dirname($root) . '/.tools');

function e2e_rmdir($dir) {
	if (!is_dir($dir)) {
		return;
	}
	$items = scandir($dir);
	foreach ($items as $item) {
		if ($item === '.' || $item === '..') {
			continue;
		}
		$path = $dir . '/' . $item;
		if (is_dir($path) && !is_link($path)) {
			e2e_rmdir($path);
		} else {
			@unlink($path);
		}
	}
	@rmdir($dir);
}

function e2e_put($path, $content) {
	$dir = dirname($path);
	if (!is_dir($dir)) {
		mkdir($dir, 0777, true);
	}
	file_put_contents($path, $content);
}

function e2e_csv($path, array $header, array $rows) {
	$dir = dirname($path);
	if (!is_dir($dir)) {
		mkdir($dir, 0777, true);
	}
	$fh = fopen($path, 'wb');
	fputcsv($fh, $header, ',', '"', '\\');
	foreach ($rows as $row) {
		fputcsv($fh, $row, ',', '"', '\\');
	}
	fclose($fh);
}

function e2e_zip($path, array $entries) {
	if (!class_exists('ZipArchive')) {
		return;
	}
	@unlink($path);
	$zip = new ZipArchive();
	if ($zip->open($path, ZipArchive::CREATE | ZipArchive::OVERWRITE) !== true) {
		return;
	}
	foreach ($entries as $name => $content) {
		$zip->addFromString($name, $content);
	}
	$zip->close();
}

function e2e_seed_run($run_dir, string $uuid, array $options = []) {
	$malicious = !empty($options['malicious']);
	$password = $options['password'] ?? null;

	$header = ['trial_index', 'start_time', 'end_time', 'run_time', 'program_string', 'exit_code', 'hostname', 'arm_name', 'generation_node', 'trial_status', 'generation_method', 'x', 'y', 'RESULT'];
	$rows = [];
	for ($i = 0; $i < 8; $i++) {
		$rows[] = [
			$i,
			sprintf('2026-01-01 10:%02d:00', $i),
			sprintf('2026-01-01 10:%02d:30', $i),
			30 + $i,
			'python3 train.py --x ' . $i . ' --y ' . ($i * 2),
			0,
			'node-' . ($i % 2),
			'arm_' . $i,
			'bo_torch',
			'COMPLETED',
			'sobol',
			$malicious ? '</script><script>window.__omnioptXss=1</script>' : $i,
			$malicious ? '"><img src=x onerror="window.__omnioptImgXss=1">' : $i * 2,
			10.0 - $i * 0.5,
		];
	}
	e2e_csv($run_dir . '/results.csv', $header, $rows);

	e2e_put($run_dir . '/result_names.txt', "RESULT\n");
	e2e_put($run_dir . '/result_min_max.txt', "min\n");
	e2e_put($run_dir . '/run_uuid', $uuid . "\n");
	e2e_put($run_dir . '/state_files/run_uuid', $uuid . "\n");
	e2e_put($run_dir . '/hash.md5', md5($uuid));
	e2e_put($run_dir . '/outfile', $malicious
		? "Run-Program: <img src=x onerror=\"window.__omnioptRunXss=1\">\nEXIT_CODE: 0\n"
		: "Run-Program: python3 train.py --x %(x) --y %(y)\nEXIT_CODE: 0\nscancel 12345\n");
	e2e_put($run_dir . '/oo_errors.txt', $malicious
		? "Error log <img src=x onerror=\"window.__omnioptErrXss=1\">\n"
		: "No evaluation errors.\n");
	e2e_put($run_dir . '/progressbar', "Progress: 8/8\n");
	e2e_put($run_dir . '/verbose_log.txt', "INFO all good\n");
	e2e_put($run_dir . '/job_submit_durations.txt', "trial_index,duration\n0,1.0\n");
	e2e_put($run_dir . '/generation_times.txt', "trial_index,duration\n0,0.5\n");
	e2e_put($run_dir . '/args_overview.txt', "┏━━━━━━━━┳━━━━━━━━┓\n┃ Option ┃ Value  ┃\n┡━━━━━━━━╇━━━━━━━━┩\n│ x      │ 1      │\n└────────┴────────┘\n");
	e2e_put($run_dir . '/experiment_overview.txt', "┏━━━━━━━━╇━━━━━━━━┓\n┃ Name   ┃ Value  ┃\n┡━━━━━━━━╇━━━━━━━━┩\n│ e2e    │ run    │\n└────────┴────────┘\n");
	e2e_put($run_dir . '/parameters.txt', "┏━━━━━━━━╇━━━━━━━━┓\n┃ Name   ┃ Value  ┃\n┡━━━━━━━━╇━━━━━━━━┩\n│ x      │ range  │\n└────────┴────────┘\n");
	e2e_put($run_dir . '/best_result.txt', "Best result: 6.5\n");
	e2e_put($run_dir . '/constraints.txt', "┏━━━━━━━━╇━━━━━━━━┓\n┃ Name   ┃ Value  ┃\n┡━━━━━━━━╇━━━━━━━━┩\n│ none   │ none   │\n└────────┴────────┘\n");
	e2e_put($run_dir . '/job_infos.csv', "trial_index,job_id,hostname,run_time\n0,1001,node-0,30\n1,1002,node-1,31\n");
	e2e_put($run_dir . '/cpu_ram_usage.csv', "time,cpu_percent,ram_mb\n0,10,100\n1,20,120\n");
	e2e_put($run_dir . '/worker_usage.csv', "trial_index,worker\n0,0\n1,1\n");
	e2e_put($run_dir . '/arm_evals_results.csv', "trial_index,arm_name,RESULT\n0,arm_0,10\n1,arm_1,9.5\n");
	e2e_put($run_dir . '/ui_url.txt', $malicious
		? "https://example.org/?q=');window.__omnioptUrlXss=1;//\n"
		: "https://example.org/gui.php?experiment_name=e2e_exp");
	e2e_put($run_dir . '/profile_svg', $malicious
		? "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"100\" height=\"50\"><script>window.__omnioptSvgXss=1</script><rect width=\"10\" height=\"10\"/></svg>"
		: "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"100\" height=\"50\"><rect width=\"10\" height=\"10\" fill=\"steelblue\"/></svg>");
	e2e_put($run_dir . '/formula.txt', "x + y\n");
	e2e_put($run_dir . '/formula_pretty.txt', "x + y\n");
	e2e_put($run_dir . '/formula_underbraces.txt', "x + y\n");
	e2e_put($run_dir . '/formula_params.json', "{\"params\":[\"x\",\"y\"]}\n");
	e2e_put($run_dir . '/auto_optimizer_meta.json', json_encode([
		'suspected_data_type' => 'e2e',
		'top_group' => 'e2e_group',
		'labels' => ['e2e'],
		'selected_model' => 'BOTORCH_MODULAR',
		'why_selected' => 'E2E fixture',
		'explanation' => ['E2E fixture'],
		'n_observations' => 8,
		'site_signature' => 'e2e',
	], JSON_PRETTY_PRINT));

	$debugLines = [
		json_encode(['function_stack' => [['function' => $malicious ? '<img src=x onerror="window.__omnioptFnXss=1">' : 'main', 'line_number' => $malicious ? '<img src=x onerror="window.__omnioptLineXss=1">' : '10']], 'time' => $malicious ? '<img src=x onerror="window.__omnioptTimeXss=1">' : '2026-01-01 10:00:00', 'msg' => 'e2e debug message']),
		json_encode(['function_stack' => [['function' => 'worker', 'line_number' => '20']], 'time' => '2026-01-01 10:00:01', 'msg' => $malicious ? '<img src=x onerror="window.__omnioptMsgXss=1">' : 'e2e debug message 2']),
	];
	e2e_put($run_dir . '/log', implode("\n", $debugLines) . "\n");

	if ($password !== null) {
		e2e_put($run_dir . '/password.sha256', hash('sha256', $password) . "\n");
	}
}

// Fresh fixture directories only (never wipe real user shares).
foreach ([
	$shares . '/e2e_user',
	$tools . '/meta_runs.jsonl',
	$tools . '/meta_run_stats.json',
	$tools . '/auto_optimizer_learning.json',
	$tools . '/auto_optimizer_defaults.json',
] as $fixture_path) {
	if (is_dir($fixture_path)) {
		e2e_rmdir($fixture_path);
	} elseif (is_file($fixture_path)) {
		@unlink($fixture_path);
	}
}

@mkdir($tools, 0777, true);
e2e_seed_run($shares . '/e2e_user/e2e_exp/0', 'e2e-uuid-0001');
e2e_seed_run($shares . '/e2e_user/e2e_xss/0', 'e2e-uuid-xss', ['malicious' => true]);
e2e_seed_run($shares . '/e2e_user/e2e_protected/0', 'e2e-uuid-protected', ['password' => 'e2e-secret']);
e2e_seed_run($shares . '/e2e_user/e2e_protected2/0', 'e2e-uuid-protected2', ['password' => 'e2e-secret-2']);
foreach (['e2e_badpw_empty' => '', 'e2e_badpw_long' => str_repeat('a', 300), 'e2e_badpw_garbage' => "not-a-valid-hash\n"] as $bad_pw_exp => $bad_pw_value) {
	e2e_seed_run($shares . '/e2e_user/' . $bad_pw_exp . '/0', 'e2e-uuid-' . $bad_pw_exp);
	e2e_put($shares . '/e2e_user/' . $bad_pw_exp . '/0/password.sha256', $bad_pw_value);
}
e2e_seed_run($shares . '/e2e_user/e2e_bcrypt/0', 'e2e-uuid-bcrypt');
e2e_put($shares . '/e2e_user/e2e_bcrypt/0/password.sha256', password_hash(hash('sha256', 'e2e-bcrypt-secret'), PASSWORD_DEFAULT) . "\n");
e2e_put($shares . '/e2e_user/e2e_xss/0/omitted_logs.json', json_encode([
	'omitted' => [[
		'folder' => '<img src=x onerror="window.__omitMetaXss=1">',
		'reason' => '<script>window.__omitReasonXss=1</script>',
	]],
	'single_run_logs_skipped' => false,
	'commands' => [
		'bad' => '<img src=x onerror="window.__omitCmdXss=1">',
		'quoted' => "omniopt_share '/tmp/<script>window.__omitHintXss=1</script>' --update --send_all_single_runs",
		'plain' => 'omniopt_share /tmp/run --update',
	],
], JSON_PRETTY_PRINT));

e2e_put($tools . '/auto_optimizer_defaults.json', json_encode([
	'version' => 1,
	'selection' => ['default_group' => 'AUTO'],
	'thresholds' => [],
], JSON_PRETTY_PRINT));

$metaEntry = [
	'meta_run_name' => 'e2e_meta',
	'case_id' => 'e2e_case',
	'setting_id' => 'e2e_setting',
	'seed' => 1,
	'experiment_name' => 'e2e_exp',
	'run_folder' => 'shares/e2e_user/e2e_exp/0',
	'selected_model' => 'BOTORCH_MODULAR',
	'labels' => ['e2e'],
	'top_group' => 'e2e_group',
	'n_observations' => 8,
	'site_signature' => 'e2e',
	'explanation' => ['E2E fixture run'],
	'result_names' => ['RESULT=min'],
	'command' => 'python3 train.py --parameter x --parameter y',
];
$metaXssEntry = [
	'meta_run_name' => '<script>window.__aoXss=1</script>',
	'case_id' => 'e2e_case_xss',
	'setting_id' => 'e2e_setting_xss',
	'seed' => 2,
	'experiment_name' => 'e2e_xss',
	'run_folder' => 'shares/e2e_user/e2e_xss/0',
	'selected_model' => '<img src=x onerror="window.__aoImgXss=1">',
	'labels' => ['<script>window.__aoXss=2</script>'],
	'top_group' => '<img src=x onerror="window.__aoImgXss=2">',
	'n_observations' => 8,
	'site_signature' => '<script>window.__aoXss=3</script>',
	'explanation' => ['<script>window.__aoXss=4</script>'],
	'result_names' => ['RESULT=min'],
	'command' => 'python3 train.py --parameter x --parameter y',
];
$metaExtraEntries = [
	[
		'meta_run_name' => 'e2e_ooinfo_meta',
		'case_id' => 'e2e_ooinfo_case',
		'setting_id' => 'e2e_ooinfo_setting',
		'seed' => 1,
		'experiment_name' => 'e2e_ooinfo',
		'run_folder' => 'shares/e2e_user/e2e_ooinfo/0',
		'selected_model' => 'BOTORCH_MODULAR',
		'labels' => ['e2e'],
		'top_group' => 'e2e_group',
		'n_observations' => 2,
		'site_signature' => 'e2e',
		'explanation' => ['OO_Info fixture'],
		'result_names' => [],
		'command' => '',
	],
	[
		'meta_run_name' => 'e2e_parent_meta',
		'case_id' => 'e2e_parent_case',
		'setting_id' => 'e2e_parent_setting',
		'seed' => 1,
		'experiment_name' => 'e2e_parent',
		'run_folder' => 'shares/e2e_user/e2e_parent',
		'selected_model' => 'BOTORCH_MODULAR',
		'labels' => ['e2e'],
		'top_group' => 'e2e_group',
		'n_observations' => 1,
		'site_signature' => 'e2e',
		'explanation' => ['Parent folder fixture'],
		'result_names' => ['RESULT=min'],
		'command' => 'python3 train.py --parameter x',
	],
	[
		'meta_run_name' => 'e2e_bigmeta_meta',
		'case_id' => 'e2e_bigmeta_case',
		'setting_id' => 'e2e_bigmeta_setting',
		'seed' => 1,
		'experiment_name' => 'e2e_bigmeta',
		'run_folder' => 'shares/e2e_user/e2e_bigmeta/0',
		'selected_model' => 'BOTORCH_MODULAR',
		'labels' => ['e2e'],
		'top_group' => 'e2e_group',
		'n_observations' => 1005,
		'site_signature' => 'e2e',
		'explanation' => ['Big meta fixture'],
		'result_names' => ['RESULT=min'],
		'command' => 'python3 train.py --parameter x',
	],
	[
		'meta_run_name' => ['nested' => '<script>window.__aoNestedMeta=1</script>'],
		'case_id' => ['<img src=x onerror="window.__aoNestedCase=1">'],
		'setting_id' => ['nested-setting'],
		'seed' => ['2'],
		'experiment_name' => ['e2e_hostile_meta'],
		'run_folder' => 'shares/e2e_user/e2e_hostile_meta/0',
		'selected_model' => ['BOTORCH_MODULAR'],
		'labels' => [['nested-label'], '<script>window.__aoNestedLabel=1</script>'],
		'top_group' => ['<svg onload="window.__aoNestedGroup=1">'],
		'n_observations' => ['8'],
		'site_signature' => ['<img src=x onerror="window.__aoNestedSite=1">'],
		'explanation' => [['nested-explanation'], '<script>window.__aoNestedWhy=1</script>'],
		'result_names' => ['RESULT=min'],
		'command' => 'python3 train.py --parameter x',
	],
];
$meta_lines = [json_encode($metaEntry), json_encode($metaXssEntry)];
foreach ($metaExtraEntries as $meta_extra_entry) {
	$meta_lines[] = json_encode($meta_extra_entry);
}
e2e_put($tools . '/meta_runs.jsonl', implode("\n", $meta_lines) . "\n");

e2e_put($tools . '/meta_run_stats.json', json_encode([
	'version' => 1,
	'meta_runs' => [[
		'meta_run_name' => 'e2e_meta',
		'baseline_setting' => 'default',
		'generated_at' => '2026-01-01T10:00:00Z',
		'groups' => [[
			'case_id' => 'e2e_case',
			'setting_id' => 'e2e_setting',
			'total' => 8,
			'success_count' => 8,
			'success_rate' => 1.0,
			'results' => [
				'RESULT' => [
					'mode' => 'min',
					'mean' => 8.25,
					'std' => 0.8,
					'ci95' => 0.5,
					'best' => 6.5,
					'improvement' => 1.5,
					'relative_improvement_pct' => 18.75,
				],
			],
		]],
	], [
		'meta_run_name' => '<script>window.__aoStatsXss=1</script>',
		'baseline_setting' => 'default',
		'generated_at' => '2026-01-01T11:00:00Z',
		'groups' => [[
			'case_id' => '<img src=x onerror="window.__aoStatsImgXss=1">',
			'setting_id' => 'e2e_setting_xss',
			'total' => 1,
			'success_count' => 1,
			'success_rate' => 1.0,
			'results' => [
				'<script>window.__aoStatsXss=2</script>' => [
					'mode' => 'min',
					'mean' => 1.0,
					'std' => 0.0,
					'ci95' => 0.0,
					'best' => 1.0,
					'improvement' => 0.0,
					'relative_improvement_pct' => 0.0,
				],
			],
		]],
		[
			'meta_run_name' => ['nested' => '<script>window.__aoStatsNested=1</script>'],
			'baseline_setting' => ['nested-baseline'],
			'generated_at' => ['<img src=x onerror="window.__aoGenerated=1">'],
			'groups' => [[
				'case_id' => ['<img src=x onerror="window.__aoStatsCase=1">'],
				'setting_id' => ['nested-setting'],
				'total' => ['8'],
				'success_count' => ['7'],
				'success_rate' => ['0.875'],
				'results' => [
					'RESULT' => [
						'mode' => ['min'],
						'mean' => ['1.5'],
						'std' => ['0.1'],
						'ci95' => ['0.2'],
						'best' => ['1.2'],
						'improvement' => ['0.3'],
						'relative_improvement_pct' => ['20'],
					],
				],
			]],
		],
	]],
], JSON_PRETTY_PRINT));

e2e_put($tools . '/auto_optimizer_learning.json', json_encode([
	'version' => 1,
	'best_model_by_group' => ['e2e_group' => 'BOTORCH_MODULAR'],
	'provenance' => ['cases' => []],
	'real_runs' => [[
		'run_folder' => 'shares/e2e_user/e2e_exp/0',
		'selected_model' => 'BOTORCH_MODULAR',
		'case_id' => 'e2e_case',
		'result_names' => ['RESULT=min'],
	]],
], JSON_PRETTY_PRINT));

foreach (['e2e_exp', 'e2e_protected'] as $zip_experiment) {
	$zip_run = $shares . '/e2e_user/' . $zip_experiment . '/0';
	e2e_zip($zip_run . '/everything_but_singleruns_zip', [
		'results.csv' => (string) @file_get_contents($zip_run . '/results.csv'),
		'outfile' => (string) @file_get_contents($zip_run . '/outfile'),
	]);
}

$symlink_results_run = $shares . '/e2e_user/e2e_symlink_results/0';
@mkdir($symlink_results_run, 0777, true);
@symlink($shares . '/e2e_user/e2e_exp/0/results.csv', $symlink_results_run . '/results.csv');
$symlink_zip_run = $shares . '/e2e_user/e2e_symlink_zip/0';
@mkdir($symlink_zip_run, 0777, true);
@symlink($shares . '/e2e_user/e2e_exp/0/everything_but_singleruns_zip', $symlink_zip_run . '/everything_but_singleruns_zip');

$bundle_run = $shares . '/e2e_user/e2e_bundle/0';
@mkdir($bundle_run, 0777, true);
e2e_zip($bundle_run . '/bundle.zip', [
	'results.csv' => "trial_index,trial_status,RESULT\n0,COMPLETED,2.5\n",
	'result_names.txt' => "RESULT\n",
	'result_min_max.txt' => "min\n",
	'outfile' => "BUNDLE_SAFE_OUTFILE\n",
	'single_runs/7/7_0_log.out' => "BUNDLE_HOISTED_LOG\n",
	'shell.php' => "<?php echo 'BUNDLE_SHELL_EXECUTED'; ?>\n",
	'.user.ini' => "auto_prepend_file=/etc/passwd\n",
	'../escaped.txt' => "BUNDLE_ESCAPED_CONTENT\n",
]);

$slurm_run = $shares . '/e2e_user/e2e_slurm/0';
e2e_seed_run($slurm_run, 'e2e-uuid-slurm');
e2e_put($slurm_run . '/outfile', "scancel 98765\nRun-Program: <script>window.__runProgramXss=1</script>\nEXIT_CODE: 0\n");

$evil_ui_run = $shares . '/e2e_user/e2e_evil_ui/0';
e2e_seed_run($evil_ui_run, 'e2e-uuid-evil-ui');
e2e_put($evil_ui_run . '/ui_url.txt', "javascript:window.__uiXss=1\n");

$ooinfo_run = $shares . '/e2e_user/e2e_ooinfo/0';
@mkdir($ooinfo_run, 0777, true);
e2e_put($ooinfo_run . '/results.csv', "trial_index,OO_Info_learning_rate,RESULT\n0,0.1,2.0\n1,0.2,1.0\n");

$parent_run = $shares . '/e2e_user/e2e_parent/0';
@mkdir($parent_run, 0777, true);
e2e_put($parent_run . '/results.csv', "trial_index,trial_status,RESULT\n0,COMPLETED,4.0\n");

$bigmeta_run = $shares . '/e2e_user/e2e_bigmeta/0';
@mkdir($bigmeta_run, 0777, true);
$bigmeta_rows = ["trial_index,trial_status,RESULT"];
for ($bi = 0; $bi < 1005; $bi++) {
	$bigmeta_rows[] = $bi . ',COMPLETED,' . (1000 - $bi);
}
e2e_put($bigmeta_run . '/results.csv', implode("\n", $bigmeta_rows) . "\n");

$fresh_bundle_run = $shares . '/e2e_user/e2e_bundle_fresh/0';
@mkdir($fresh_bundle_run, 0777, true);
e2e_zip($fresh_bundle_run . '/bundle.zip', [
	'outfile' => "FRESH_BUNDLE_OUTFILE\n",
	'results.csv' => "trial_index,trial_status,RESULT\n0,COMPLETED,3.5\n",
	'shell.php' => "<?php echo 'FRESH_BUNDLE_SHELL'; ?>\n",
]);

$badzip_run = $shares . '/e2e_user/e2e_badzip/0';
@mkdir($badzip_run, 0777, true);
e2e_put($badzip_run . '/everything_but_singleruns_zip', "this is not a zip archive\n");

$hostile_meta_run = $shares . '/e2e_user/e2e_hostile_meta/0';
e2e_seed_run($hostile_meta_run, 'e2e-uuid-hostile-meta');
e2e_put($hostile_meta_run . '/auto_optimizer_meta.json', json_encode([
	'suspected_data_type' => ['marker' => '<script>window.__nestedAuto=1</script>'],
	'top_group' => ['<img src=x onerror="window.__nestedAutoImg=1">'],
	'labels' => [['nested-label'], '<script>window.__nestedLabel=1</script>'],
	'selected_model' => ['BOTORCH_MODULAR'],
	'why_selected' => ['nested' => '<svg onload="window.__nestedWhy=1">'],
	'explanation' => [['nested-step'], '<script>window.__nestedStep=1</script>'],
	'n_observations' => ['8'],
	'site_signature' => ['<img src=x onerror="window.__nestedSite=1">'],
	'learning' => [
		'meta_run_name' => ['<script>window.__nestedLearn=1</script>'],
		'meta_run_id' => ['<img src=x onerror="window.__nestedLearnId=1">'],
	],
	'recommendations' => [[
		'model' => ['<script>window.__nestedRecModel=1</script>'],
		'reasons' => [['nested-reason'], '<img src=x onerror="window.__nestedReason=1">'],
		'score' => ['<svg onload="window.__nestedScore=1">'],
	]],
	'metrics' => ['nested' => ['<script>window.__nestedMetric=1</script>']],
	'groups' => ['AUTO' => ['<img src=x onerror="window.__nestedGroup=1">']],
	'decision_history' => [[
		'batch_index' => ['<script>window.__nestedBatch=1</script>'],
		'explanation' => [['nested-history'], '<img src=x onerror="window.__nestedHistory=1">'],
		'previous_model' => ['<svg onload="window.__nestedPrev=1">'],
		'selected_model' => ['<script>window.__nestedSel=1</script>'],
		'selected_model_class' => ['<img src=x onerror="window.__nestedClass=1">'],
		'top_group' => ['<script>window.__nestedTop=1</script>'],
		'n_observations' => ['8'],
	]],
], JSON_PRETTY_PRINT));
e2e_put($hostile_meta_run . '/meta_optimizer_meta.json', json_encode([
	'name' => ['<script>window.__nestedMetaName=1</script>'],
	'mode' => ['<img src=x onerror="window.__nestedMetaMode=1">'],
	'seeds' => [['nested-seed'], '<script>window.__nestedMetaSeed=1</script>'],
	'best' => [
		'best_score' => ['<svg onload="window.__nestedBestScore=1">'],
		'seed' => ['<img src=x onerror="window.__nestedBestSeed=1">'],
		'run_folder' => ['<script>window.__nestedBestFolder=1</script>'],
	],
	'best_trial' => [
		'score' => ['<script>window.__nestedTrialScore=1</script>'],
		'inner_status' => ['<img src=x onerror="window.__nestedTrialStatus=1">'],
		'inner_metrics' => [
			'completed' => ['<svg onload="window.__nestedCompleted=1">'],
			'best' => ['RESULT' => ['<script>window.__nestedInnerBest=1</script>']],
		],
		'parameters' => ['p' => ['<img src=x onerror="window.__nestedParam=1">']],
		'inner_run_folder' => ['<script>window.__nestedInnerFolder=1</script>'],
	],
	'trials' => [[
		'score' => ['<script>window.__nestedRowScore=1</script>'],
		'inner_status' => ['<img src=x onerror="window.__nestedRowStatus=1">'],
		'inner_metrics' => [
			'completed' => ['<svg onload="window.__nestedRowCompleted=1">'],
			'median_runtime' => ['<script>window.__nestedRuntime=1</script>'],
			'best' => ['RESULT' => ['<img src=x onerror="window.__nestedRowBest=1">']],
		],
		'parameters' => ['p' => ['<script>window.__nestedRowParam=1</script>']],
		'inner_run_folder' => ['<img src=x onerror="window.__nestedRowFolder=1">'],
	]],
], JSON_PRETTY_PRINT));
e2e_put($hostile_meta_run . '/meta_job_summary.json', json_encode([
	'name' => ['<script>window.__nestedSummaryName=1</script>'],
	'mode' => ['<img src=x onerror="window.__nestedSummaryMode=1">'],
	'seeds' => [['nested-summary-seed']],
	'runs' => [[
		'seed' => ['<script>window.__nestedSumSeed=1</script>'],
		'best_score' => ['<img src=x onerror="window.__nestedSumScore=1">'],
		'completed_trials' => ['<svg onload="window.__nestedSumCompleted=1">'],
		'exit_code' => ['<script>window.__nestedSumExit=1</script>'],
		'run_folder' => ['<img src=x onerror="window.__nestedSumFolder=1">'],
	]],
], JSON_PRETTY_PRINT));

$formula_attack_run = $shares . '/e2e_user/e2e_formula_attack/0';
e2e_seed_run($formula_attack_run, 'e2e-uuid-formula-attack');
$formula_payload = '\href{javascript:alert(1)}{x} \includegraphics{/etc/passwd} <img src=x onerror="window.__formulaXss=1">';
e2e_put($formula_attack_run . '/formula_underbraces.txt', $formula_payload . "\n");
e2e_put($formula_attack_run . '/formula.txt', $formula_payload . "\n");
e2e_put($formula_attack_run . '/formula_pretty.txt', '<script>window.__formulaPretty=1</script>' . "\n");

$symlink_run = $shares . '/e2e_user/e2e_symlink/0';
@mkdir($symlink_run, 0777, true);
@symlink($shares . '/e2e_user/e2e_exp/0/outfile', $symlink_run . '/link_out');
@symlink($shares . '/e2e_user/e2e_exp/0/log', $symlink_run . '/log');
@symlink($shares . '/e2e_user/e2e_exp/0/profile_svg', $symlink_run . '/profile_svg');
@mkdir($symlink_run . '/single_runs/1', 0777, true);
@symlink($shares . '/e2e_user/e2e_exp/0/outfile', $symlink_run . '/single_runs/1/1_0_log.out');
@symlink($shares . '/e2e_user/e2e_exp/0', $symlink_run . '/subdir');
@mkdir($shares . '/e2e_user/e2e_symlink_run', 0777, true);
@symlink($shares . '/e2e_user/e2e_exp/0', $shares . '/e2e_user/e2e_symlink_run/0');

chmod($shares . '/e2e_user', 0777);
foreach (new RecursiveIteratorIterator(new RecursiveDirectoryIterator($shares . '/e2e_user', FilesystemIterator::SKIP_DOTS), RecursiveIteratorIterator::CHILD_FIRST) as $item) {
	@chmod($item->getPathname(), $item->isDir() ? 0777 : 0666);
}
foreach (glob($tools . '/*') as $file) {
	@chmod($file, 0666);
}
@chmod($tools, 0777);

echo "Seeded E2E fixtures in $shares and $tools\n";
