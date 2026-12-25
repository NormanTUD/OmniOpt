const { test, expect } = require('../fixtures');
const { meta, buildZip, sha256Hex } = require('../helpers');

const NO_PHP_ERROR = /Fatal error|Parse error|Uncaught \(|Warning: |Notice: /;

function manifestEntry(name, content, overrides = {}) {
	const data = Buffer.isBuffer(content) ? content : Buffer.from(String(content), 'utf8');
	return {
		archive_path: overrides.archive_path ?? name,
		name: overrides.name ?? name,
		size: overrides.size ?? data.length,
		sha256: overrides.sha256 ?? sha256Hex(data),
		data
	};
}

async function postManifest(request, manifest, bundle) {
	const multipart = {
		manifest: {
			name: 'manifest',
			mimeType: 'application/json',
			buffer: Buffer.from(typeof manifest === 'string' ? manifest : JSON.stringify(manifest))
		}
	};
	if (bundle) {
		multipart.bundle = { name: 'bundle.zip', mimeType: 'application/zip', buffer: bundle };
	}
	return request.post('/share_internal.php', { multipart });
}

function manifestObject(user, experiment, files, overrides = {}) {
	return {
		schema_version: '1.0',
		user_id: user,
		experiment_name: experiment,
		update: false,
		update_uuid: null,
		password: '',
		files: files.map(({ data, ...entry }) => entry),
		...overrides
	};
}

const unique = (p) => `${p}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();

test.describe('50+ distinct attack vectors', () => {
	test('01 private package.json direct', async ({ request }) => {
		const r = await request.get('/tests/e2e/package.json');
		expect(r.status()).toBe(403);
		expect(await r.text()).not.toContain('omniopt-e2e-tests');
	});

	test('02 private package.json encoded slash', async ({ request }) => {
		const baseURL = process.env.E2E_BASE_URL || 'http://127.0.0.1';
		const r = await request.get(baseURL + '/tests%2fe2e%2fpackage.json');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('omniopt-e2e-tests');
	});

	test('03 private stats database double slash', async ({ request }) => {
		const r = await request.get('/stats//usage_statistics.db');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('CREATE TABLE usage_statistics');
	});

	test('04 private share file double slash', async ({ request }) => {
		const r = await request.get('/shares//e2e_user/e2e_exp/0/results.csv');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('trial_index,start_time');
	});

	test('05 private git metadata encoded dot', async ({ request }) => {
		const r = await request.get('/%2egit/HEAD');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('ref: refs/');
	});

	test('06 private tests directory uppercase', async ({ request }) => {
		const r = await request.get('/Tests/e2e/package.json');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('omniopt-e2e-tests');
	});

	test('07 private shares dot-segment', async ({ request }) => {
		const r = await request.get('/./shares/e2e_user/e2e_exp/0/results.csv');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('trial_index,start_time');
	});

	test('08 get_log user traversal', async ({ request }) => {
		const r = await request.get('/get_log.php?user_id=..%2F..%2Fetc&experiment_name=e2e_exp&run_nr=0&filename=outfile&raw=1');
		const t = await r.text();
		expect(t).not.toContain('Run-Program');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('09 get_log experiment traversal', async ({ request }) => {
		const r = await request.get('/get_log.php?user_id=e2e_user&experiment_name=..%2F..%2Fetc&run_nr=0&filename=outfile&raw=1');
		const t = await r.text();
		expect(t).not.toContain('Run-Program');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('10 get_log run traversal', async ({ request }) => {
		const r = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0%2F..%2F0&filename=outfile&raw=1');
		const t = await r.text();
		expect(t).not.toContain('Run-Program');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('11 get_log filename backslash traversal', async ({ request }) => {
		const r = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=' + encodeURIComponent('..\\..\\outfile'));
		const t = await r.text();
		expect(t).toMatch(/Invalid filename/i);
		expect(t).not.toContain('Run-Program');
	});

	test('12 get_log filename double-encoded traversal', async ({ request }) => {
		const r = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=%252e%252e%252foutfile');
		const t = await r.text();
		expect(t).toMatch(/Invalid filename/i);
		expect(t).not.toContain('Run-Program');
	});

	test('13 get_log filename NUL suffix', async ({ request }) => {
		const r = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=outfile%00.png&raw=1');
		const t = await r.text();
		expect(t).toMatch(/Invalid filename/i);
		expect(t).not.toContain('Run-Program');
	});

	test('14 get_log dotfile control file', async ({ request }) => {
		const r = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=.bundle_extracted&raw=1');
		const t = await r.text();
		expect(t).toMatch(/Invalid filename/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('15 get_debug_log user traversal', async ({ request }) => {
		const r = await request.get('/get_debug_log.php?user_id=..%2F..%2Fetc&experiment_name=e2e_exp&run_nr=0');
		const t = await r.text();
		expect(t).not.toContain('e2e debug message');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('16 get_debug_log experiment traversal', async ({ request }) => {
		const r = await request.get('/get_debug_log.php?user_id=e2e_user&experiment_name=..%2F..%2Fetc&run_nr=0');
		const t = await r.text();
		expect(t).not.toContain('e2e debug message');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('17 get_debug_log array run_nr', async ({ request }) => {
		const r = await request.get('/get_debug_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr[]=0');
		const t = await r.text();
		expect(t).toMatch(/Invalid run_nr|error/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('18 get_overview_data user traversal', async ({ request }) => {
		const r = await request.get('/get_overview_data.php?user_id=..%2F..%2Fetc&experiment_name=e2e_exp&run_nr=0');
		const d = JSON.parse(await r.text());
		expect(d.error).toBeTruthy();
		expect(d.total).toBeUndefined();
	});

	test('19 get_overview_data experiment traversal', async ({ request }) => {
		const r = await request.get('/get_overview_data.php?user_id=e2e_user&experiment_name=..%2F..%2Fetc&run_nr=0');
		const d = JSON.parse(await r.text());
		expect(d.error).toBeTruthy();
		expect(d.total).toBeUndefined();
	});

	test('20 get_overview_data run traversal', async ({ request }) => {
		const r = await request.get('/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0%2F..%2F0');
		const d = JSON.parse(await r.text());
		expect(d.error).toBeTruthy();
		expect(d.total).toBeUndefined();
	});

	test('21 get_svg absolute path', async ({ request }) => {
		const r = await request.get('/get_svg.php?file=%2Fetc%2Fpasswd');
		expect([400, 404]).toContain(r.status());
		expect(await r.text()).toContain('Invalid path');
	});

	test('22 get_svg backslash path', async ({ request }) => {
		const r = await request.get('/get_svg.php?file=' + encodeURIComponent('shares\\..\\..\\etc\\passwd'));
		expect([400, 404]).toContain(r.status());
		expect(await r.text()).not.toContain('<svg');
	});

	test('23 get_svg double-encoded traversal', async ({ request }) => {
		const r = await request.get('/get_svg.php?file=shares%252f..%252f..%252fetc%252fpasswd');
		expect([400, 404]).toContain(r.status());
		expect(await r.text()).not.toContain('<svg');
	});

	test('24 get_svg NUL path', async ({ request }) => {
		const r = await request.get('/get_svg.php?file=shares/e2e_user/e2e_exp/0/profile_svg%00');
		expect([400, 404]).toContain(r.status());
		expect(await r.text()).not.toContain('<svg');
	});

	test('25 download user traversal', async ({ request }) => {
		const r = await request.get('/download_share_all.php?user_id=..%2Fpwn&experiment_name=e2e_exp&run_nr=0');
		const t = await r.text();
		expect(t).toMatch(/Error: user_id/i);
		expect(t).not.toContain('PK');
	});

	test('26 download experiment traversal', async ({ request }) => {
		const r = await request.get('/download_share_all.php?user_id=e2e_user&experiment_name=..%2Fpwn&run_nr=0');
		const t = await r.text();
		expect(t).toMatch(/Error: experiment_name/i);
		expect(t).not.toContain('PK');
	});

	test('27 download run traversal', async ({ request }) => {
		const r = await request.get('/download_share_all.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=..%2F0');
		const t = await r.text();
		expect(t).toMatch(/Error: run_nr/i);
		expect(t).not.toContain('PK');
	});

	test('28 download share_path absolute', async ({ request }) => {
		const r = await request.get('/download_share_all.php?share_path=%2Fetc');
		const t = await r.text();
		expect(t).toMatch(/Invalid share_path/i);
		expect(t).not.toContain('root:');
	});

	test('29 download share_path backslash', async ({ request }) => {
		const r = await request.get('/download_share_all.php?share_path=..%5Cetc');
		const t = await r.text();
		expect(t).toMatch(/Invalid share_path/i);
		expect(t).not.toContain('root:');
	});

	test('30 download share_path NUL', async ({ request }) => {
		const r = await request.get('/download_share_all.php?share_path=shares%00');
		const t = await r.text();
		expect(t).not.toContain('root:');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('31 auto optimizer results traversal', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_exp/0/../../e2e_protected/0'));
		expect(r.status()).toBe(404);
		const d = await r.json();
		expect(d.ok).toBe(false);
		expect(d.rows).toBeUndefined();
	});

	test('32 auto optimizer results protected run', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_protected/0'));
		expect(r.status()).toBe(404);
		const d = await r.json();
		expect(d.ok).toBe(false);
	});

	test('33 auto optimizer results symlink run', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_symlink_run/0'));
		expect(r.status()).toBe(404);
		const d = await r.json();
		expect(d.ok).toBe(false);
	});

	test('34 auto optimizer results NUL byte', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_protected/0\u0000'));
		expect([400, 404]).toContain(r.status());
		const d = await r.json();
		expect(d.ok).toBe(false);
	});

	test('35 share page user traversal', async ({ request }) => {
		const r = await request.get('/share.php?user_id=..%2F..%2Fetc&experiment_name=e2e_exp&run_nr=0');
		const t = await r.text();
		expect(t).not.toContain('tab_results');
		expect(t).not.toContain('root:');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('36 share page experiment traversal', async ({ request }) => {
		const r = await request.get('/share.php?user_id=e2e_user&experiment_name=..%2F..%2Fetc&run_nr=0');
		const t = await r.text();
		expect(t).not.toContain('tab_results');
		expect(t).not.toContain('root:');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('37 share page run traversal', async ({ request }) => {
		const r = await request.get('/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0%2F..%2F0');
		const t = await r.text();
		expect(t).not.toContain('tab_results');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('38 share page user array', async ({ request }) => {
		const r = await request.get('/share.php?user_id[]=e2e_user&experiment_name=e2e_exp&run_nr=0');
		const t = await r.text();
		expect(t).not.toContain('tab_results');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('39 share page experiment array', async ({ request }) => {
		const r = await request.get('/share.php?user_id=e2e_user&experiment_name[]=e2e_exp&run_nr=0');
		const t = await r.text();
		expect(t).not.toContain('tab_results');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('40 share page run array', async ({ request }) => {
		const r = await request.get('/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr[]=0');
		const t = await r.text();
		expect(t).not.toContain('tab_results');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('41 tutorial traversal', async ({ request }) => {
		const t = await (await request.get('/tutorials.php?tutorial=' + encodeURIComponent('../help'))).text();
		expect(t).toContain('Invalid tutorial name');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('42 tutorial array', async ({ request }) => {
		const t = await (await request.get('/tutorials.php?tutorial[]=help')).text();
		expect(t).toContain('Invalid tutorial name');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('43 tutorial uppercase', async ({ request }) => {
		const t = await (await request.get('/tutorials.php?tutorial=Help')).text();
		expect(t).toContain('Invalid tutorial name');
	});

	test('44 tutorial php suffix', async ({ request }) => {
		const t = await (await request.get('/tutorials.php?tutorial=help.php')).text();
		expect(t).toContain('Invalid tutorial name');
	});

	test('45 tutorial unicode', async ({ request }) => {
		const t = await (await request.get('/tutorials.php?tutorial=' + encodeURIComponent('tütorial'))).text();
		expect(t).toContain('Invalid tutorial name');
	});

	test('46 search array regex', async ({ request }) => {
		const d = await (await request.get('/search.php?regex[]=OmniOpt')).json();
		expect(d.error).toBeTruthy();
		expect(d.error).toMatch(/regex/i);
	});

	test('47 search invalid delimiter', async ({ request }) => {
		const d = await (await request.get('/search.php?regex=' + encodeURIComponent('['))).json();
		expect(d.error).toMatch(/Invalid regex pattern/i);
	});

	test('48 search slash traversal regex', async ({ request }) => {
		const t = await (await request.get('/search.php?regex=' + encodeURIComponent('../../etc/passwd'))).text();
		expect(t).not.toContain('root:');
		expect(JSON.parse(t).error).toMatch(/Invalid regex pattern/i);
	});

	test('49 search overlong regex', async ({ request }) => {
		const d = await (await request.get('/search.php?regex=' + 'a'.repeat(250))).json();
		expect(d.error).toMatch(/too long/i);
	});

	test('50 exit code negative', async ({ request }) => {
		const t = await (await request.get('/exit_code_table.php?exit_code=-1')).text();
		expect(t).toMatch(/Invalid exit-code given/i);
	});

	test('51 exit code huge', async ({ request }) => {
		const t = await (await request.get('/exit_code_table.php?exit_code=999')).text();
		expect(t).toMatch(/between 0 and 255/i);
	});

	test('52 exit code XSS payload', async ({ request }) => {
		const payload = '<script>window.__ec=1</script>';
		const t = await (await request.get('/exit_code_table.php?exit_code=' + encodeURIComponent(payload))).text();
		expect(t).toMatch(/Invalid exit-code given/i);
		expect(t).not.toContain(payload);
	});

	test('53 exit code array', async ({ request }) => {
		const r = await request.get('/exit_code_table.php?exit_code[]=0');
		const t = await r.text();
		expect(t.length).toBeGreaterThan(0);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('54 usage stats array anon_user', async ({ request }) => {
		const t = await (await request.get('/usage_stats.php?anon_user[]=test&has_sbatch=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0&runtime=1.0')).text();
		expect(t).toMatch(/Invalid format for parameter|is not set/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('55 usage stats array has_sbatch', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_arr')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch[]=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0&runtime=1.0`)).text();
		expect(t).toMatch(/Invalid format for parameter|is not set/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('56 usage stats out-of-range exit code', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_bad_exit')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=999&runtime=1.0`)).text();
		expect(t).toMatch(/Invalid exit_code value|Parameters contain wrong values/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('57 usage stats negative runtime', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_neg_rt')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0&runtime=-1`)).text();
		expect(t).toMatch(/Invalid format for parameter: runtime/i);
	});

	test('58 usage stats SQL-ish anon_user', async ({ request }) => {
		const t = await (await request.get('/usage_stats.php?anon_user=' + encodeURIComponent("' OR 1=1 --") + '&has_sbatch=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0&runtime=1.0')).text();
		expect(t).toMatch(/Invalid format for parameter: anon_user/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('59 get_usage_stat array element_id', async ({ request }) => {
		await request.get('/usage_stats.php');
		const r = await request.get('/get_usage_stat.php?element_id[]=test');
		expect(r.ok()).toBeTruthy();
		const d = await r.json();
		expect(Array.isArray(d.anon_users)).toBeTruthy();
	});

	test('60 get_usage_stat SQL injection element_id', async ({ request }) => {
		await request.get('/usage_stats.php');
		const r = await request.get('/get_usage_stat.php?element_id=' + encodeURIComponent("test' OR 1=1 --"));
		expect(r.ok()).toBeTruthy();
		const d = await r.json();
		expect(Array.isArray(d.exit_codes)).toBeTruthy();
		expect(Array.isArray(d.runtimes)).toBeTruthy();
	});

	test('61 share_internal invalid user_id', async ({ request }) => {
		const r = await request.post('/share_internal.php?user_id=..%2Fpwn&experiment_name=e2e', {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('x') } }
		});
		expect(await r.text()).toMatch(/invalid user_id or experiment_name/i);
	});

	test('62 share_internal invalid experiment_name', async ({ request }) => {
		const r = await request.post('/share_internal.php?user_id=e2e_user&experiment_name=..%2Fpwn', {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('x') } }
		});
		expect(await r.text()).toMatch(/invalid user_id or experiment_name/i);
	});

	test('63 share_internal blocked PHP upload', async ({ request }) => {
		const r = await request.post('/share_internal.php?user_id=e2e_user&experiment_name=' + unique('e2e_shell'), {
			multipart: { outfile: { name: 'shell.php', mimeType: 'text/plain', buffer: Buffer.from('<?php echo 1; ?>') } }
		});
		expect(await r.text()).toMatch(/not allowed/i);
	});

	test('64 share_internal blocked dotfile upload', async ({ request }) => {
		const r = await request.post('/share_internal.php?user_id=e2e_user&experiment_name=' + unique('e2e_dot'), {
			multipart: { outfile: { name: '.htaccess', mimeType: 'text/plain', buffer: Buffer.from('x') } }
		});
		expect(await r.text()).toMatch(/invalid file name/i);
	});

	test('65 manifest archive path traversal', async ({ request }) => {
		const experiment = unique('e2e_mtrav');
		const manifest = manifestObject('e2e_user', experiment, [manifestEntry('outfile', 'x', { archive_path: '../escape.txt' })]);
		const r = await postManifest(request, manifest, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/unsafe archive_path/i);
	});

	test('66 manifest blocked file name', async ({ request }) => {
		const experiment = unique('e2e_mblock');
		const manifest = manifestObject('e2e_user', experiment, [manifestEntry('shell.php', '<?php echo 1; ?>')]);
		const r = await postManifest(request, manifest, buildZip({ 'shell.php': '<?php echo 1; ?>' }));
		expect(await r.text()).toMatch(/file type is not allowed/i);
	});

	test('67 manifest wrong schema version', async ({ request }) => {
		const experiment = unique('e2e_mschema');
		const manifest = manifestObject('e2e_user', experiment, [manifestEntry('outfile', 'x')], { schema_version: '99.0' });
		const r = await postManifest(request, manifest, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/unsupported manifest schema_version/i);
	});

	test('68 manifest missing bundle', async ({ request }) => {
		const experiment = unique('e2e_mnobundle');
		const manifest = manifestObject('e2e_user', experiment, [manifestEntry('outfile', 'x')]);
		const r = await postManifest(request, manifest, null);
		expect(await r.text()).toMatch(/bundle\.zip missing/i);
	});

	test('69 manifest invalid JSON', async ({ request }) => {
		const r = await postManifest(request, '{', buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/manifest is not valid JSON/i);
	});

	test('70 manifest oversized declared file', async ({ request }) => {
		const experiment = unique('e2e_mhuge');
		const entry = manifestEntry('outfile', 'x');
		entry.size = 1024 * 1024 * 1024 + 1;
		const manifest = manifestObject('e2e_user', experiment, [entry]);
		const r = await postManifest(request, manifest, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/bad size for file entry/i);
	});
});
