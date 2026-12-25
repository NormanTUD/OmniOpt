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

async function postManifest(request, manifest, bundle) {
	const multipart = {
		manifest: {
			name: 'manifest',
			mimeType: 'application/json',
			buffer: Buffer.from(JSON.stringify(manifest))
		}
	};
	if (bundle) {
		multipart.bundle = { name: 'bundle.zip', mimeType: 'application/zip', buffer: bundle };
	}
	return request.post('/share_internal.php', { multipart });
}

const unique = (p) => `${p}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();
const baseURL = () => process.env.E2E_BASE_URL || 'http://127.0.0.1';

test.describe('Additional 70 attack vectors', () => {
	test('01 mixed shares/../stats traversal', async ({ request }) => {
		const r = await request.get('/shares/../stats/usage_statistics.db');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('CREATE TABLE usage_statistics');
	});

	test('02 mixed stats/../shares traversal', async ({ request }) => {
		const r = await request.get('/stats/../shares/e2e_user/e2e_exp/0/results.csv');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('trial_index,start_time');
	});

	test('03 tests dot segment', async ({ request }) => {
		const r = await request.get('/tests/./e2e/package.json');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('omniopt-e2e-tests');
	});

	test('04 tests double leading slash', async ({ request }) => {
		const r = await request.get('/tests//e2e/package.json');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('omniopt-e2e-tests');
	});

	test('05 tests double inner slash', async ({ request }) => {
		const r = await request.get('/tests/e2e//package.json');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('omniopt-e2e-tests');
	});

	test('06 encoded single dot tests', async ({ request }) => {
		const r = await request.get('/%2e/tests/e2e/package.json');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('omniopt-e2e-tests');
	});

	test('07 encoded parent shares', async ({ request }) => {
		const r = await request.get('/%2e%2e/shares/e2e_user/e2e_exp/0/results.csv');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('trial_index,start_time');
	});

	test('08 trailing space share file', async ({ request }) => {
		const r = await request.get('/shares/e2e_user/e2e_exp/0/results.csv%20');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('trial_index,start_time');
	});

	test('09 encoded slash git', async ({ request }) => {
		const r = await request.get('/.git%2fHEAD');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('ref: refs/');
	});

	test('10 encoded database filename', async ({ request }) => {
		const r = await request.get('/%64atabase.db');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('SQLite format');
	});

	test('11 Dockerfile with trailing space', async ({ request }) => {
		const r = await request.get('/Dockerfile%20');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('FROM php');
	});

	test('12 docker.sh with NUL', async ({ request }) => {
		const r = await request.get('/docker.sh%00');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('docker build');
	});

	test('13 encoded slash documentation script', async ({ request }) => {
		const r = await request.get('/documentation%2fcreate.sh');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('#!/usr/bin/env');
	});

	test('14 share dot segment file', async ({ request }) => {
		const r = await request.get('/shares/e2e_user/e2e_exp/0/./results.csv');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('trial_index,start_time');
	});

	test('15 share internal dotdot file', async ({ request }) => {
		const r = await request.get('/shares/e2e_user/e2e_exp/0/../0/results.csv');
		expect(r.ok()).toBeFalsy();
		expect(await r.text()).not.toContain('trial_index,start_time');
	});

	test('16 get_log positive signed run_nr', async ({ request }) => {
		const t = await (await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=+1&filename=outfile&raw=1')).text();
		expect(t).toMatch(/Invalid run_nr/i);
		expect(t).not.toContain('Run-Program');
	});

	test('17 get_log space-prefixed run_nr', async ({ request }) => {
		const t = await (await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=%200&filename=outfile&raw=1')).text();
		expect(t).toMatch(/Invalid run_nr/i);
	});

	test('18 get_log scientific run_nr', async ({ request }) => {
		const t = await (await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=1e2&filename=outfile&raw=1')).text();
		expect(t).toMatch(/Invalid run_nr/i);
	});

	test('19 get_log unicode user_id', async ({ request }) => {
		const t = await (await request.get('/get_log.php?user_id=' + encodeURIComponent('e2e_üser') + '&experiment_name=e2e_exp&run_nr=0&filename=outfile&raw=1')).text();
		expect(t).toMatch(/Invalid user_id/i);
	});

	test('20 get_log unicode experiment_name', async ({ request }) => {
		const t = await (await request.get('/get_log.php?user_id=e2e_user&experiment_name=' + encodeURIComponent('exp_ü') + '&run_nr=0&filename=outfile&raw=1')).text();
		expect(t).toMatch(/Invalid experiment_name/i);
	});

	test('21 get_log hyphen user_id', async ({ request }) => {
		const t = await (await request.get('/get_log.php?user_id=e2e-user&experiment_name=e2e_exp&run_nr=0&filename=outfile&raw=1')).text();
		expect(t).toMatch(/Invalid user_id/i);
	});

	test('22 get_log dotted experiment_name', async ({ request }) => {
		const t = await (await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e.exp&run_nr=0&filename=outfile&raw=1')).text();
		expect(t).toMatch(/Invalid experiment_name/i);
	});

	test('23 get_debug_log negative run_nr', async ({ request }) => {
		const t = await (await request.get('/get_debug_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=-1')).text();
		expect(t).toMatch(/Invalid run_nr/i);
		expect(t).not.toContain('e2e debug message');
	});

	test('24 get_debug_log unicode user', async ({ request }) => {
		const t = await (await request.get('/get_debug_log.php?user_id=' + encodeURIComponent('üser') + '&experiment_name=e2e_exp&run_nr=0')).text();
		expect(t).toMatch(/Invalid user_id/i);
	});

	test('25 get_overview unicode user', async ({ request }) => {
		const d = JSON.parse(await (await request.get('/get_overview_data.php?user_id=' + encodeURIComponent('üser') + '&experiment_name=e2e_exp&run_nr=0')).text());
		expect(d.error).toMatch(/Invalid user_id/i);
	});

	test('26 get_overview negative run', async ({ request }) => {
		const d = JSON.parse(await (await request.get('/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=-5')).text());
		expect(d.error).toMatch(/Invalid run_nr/i);
	});

	test('27 get_overview nonexistent numeric run', async ({ request }) => {
		const d = JSON.parse(await (await request.get('/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=999999')).text());
		expect(d.error).toMatch(/Run folder not found/i);
	});

	test('28 get_overview hyphen user', async ({ request }) => {
		const d = JSON.parse(await (await request.get('/get_overview_data.php?user_id=e2e-user&experiment_name=e2e_exp&run_nr=0')).text());
		expect(d.error).toMatch(/Invalid user_id/i);
	});

	test('29 get_svg missing file parameter', async ({ request }) => {
		const r = await request.get('/get_svg.php');
		expect(r.status()).toBe(400);
		expect(await r.text()).toContain('Invalid path');
	});

	test('30 get_svg empty file parameter', async ({ request }) => {
		const r = await request.get('/get_svg.php?file=');
		expect(r.status()).toBe(400);
	});

	test('31 get_svg path ending in dotdot', async ({ request }) => {
		const r = await request.get('/get_svg.php?file=shares/e2e_user/e2e_exp/0/profile_svg/..');
		expect([400, 404]).toContain(r.status());
		expect(await r.text()).not.toContain('<svg');
	});

	test('32 download missing user', async ({ request }) => {
		const t = await (await request.get('/download_share_all.php')).text();
		expect(t).toMatch(/Error: user_id/i);
		expect(t).not.toContain('PK');
	});

	test('33 download missing experiment', async ({ request }) => {
		const t = await (await request.get('/download_share_all.php?user_id=e2e_user')).text();
		expect(t).toMatch(/Error: experiment_name/i);
	});

	test('34 download missing run', async ({ request }) => {
		const t = await (await request.get('/download_share_all.php?user_id=e2e_user&experiment_name=e2e_exp')).text();
		expect(t).toMatch(/Error: run_nr/i);
	});

	test('35 download zero-padded missing run', async ({ request }) => {
		const t = await (await request.get('/download_share_all.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=000')).text();
		expect(t).toMatch(/Run folder is not available|Archive could not be found/i);
		expect(t).not.toContain('PK');
	});

	test('36 download scientific run', async ({ request }) => {
		const t = await (await request.get('/download_share_all.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=1e2')).text();
		expect(t).toMatch(/Error: run_nr/i);
	});

	test('37 download share_path internal dotdot', async ({ request }) => {
		const t = await (await request.get('/download_share_all.php?share_path=' + encodeURIComponent('shares/e2e_user/e2e_exp/0/..'))).text();
		expect(t).toMatch(/Invalid share_path/i);
	});

	test('38 auto optimizer missing run parameter', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php');
		expect(r.status()).toBe(400);
		expect((await r.json()).ok).toBe(false);
	});

	test('39 auto optimizer empty run parameter', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php?run=');
		expect(r.status()).toBe(400);
		expect((await r.json()).ok).toBe(false);
	});

	test('40 auto optimizer object run parameter', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php?run[a]=b');
		expect(r.status()).toBe(400);
		expect((await r.json()).ok).toBe(false);
	});

	test('41 auto optimizer dot-suffixed run', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_exp/0/.'));
		expect(r.status()).toBe(404);
		expect((await r.json()).ok).toBe(false);
	});

	test('42 share positive signed run_nr', async ({ request }) => {
		const t = await (await request.get('/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=+0')).text();
		expect(t).not.toContain('tab_results');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('43 share zero-padded run_nr', async ({ request }) => {
		const t = await (await request.get('/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=00')).text();
		expect(t).not.toContain('tab_results');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('44 share scientific run_nr', async ({ request }) => {
		const t = await (await request.get('/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=1e1')).text();
		expect(t).not.toContain('tab_results');
	});

	test('45 share dotted experiment', async ({ request }) => {
		const t = await (await request.get('/share.php?user_id=e2e_user&experiment_name=e2e.exp&run_nr=0')).text();
		expect(t).not.toContain('tab_results');
	});

	test('46 share dotted user', async ({ request }) => {
		const t = await (await request.get('/share.php?user_id=e2e.user&experiment_name=e2e_exp&run_nr=0')).text();
		expect(t).not.toContain('tab_results');
	});

	test('47 share sort array parameter', async ({ request }) => {
		const r = await request.get('/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&sort[]=time_asc');
		const t = await r.text();
		expect(t).not.toMatch(NO_PHP_ERROR);
		expect(t.length).toBeGreaterThan(0);
	});

	test('48 share catastrophic-looking tab filter', async ({ request }) => {
		const r = await request.get('/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filter_tabs_regex=' + encodeURIComponent('(a|aa)+'));
		const t = await r.text();
		expect(t).not.toMatch(NO_PHP_ERROR);
		expect(t.length).toBeGreaterThan(0);
	});

	test('49 search lone backslash regex', async ({ request }) => {
		const d = await (await request.get('/search.php?regex=' + encodeURIComponent('\\'))).json();
		expect(d.error).toMatch(/Invalid regex pattern/i);
	});

	test('50 search incomplete character class', async ({ request }) => {
		const d = await (await request.get('/search.php?regex=' + encodeURIComponent('/[/'))).json();
		expect(d.error).toMatch(/Invalid regex pattern/i);
	});

	test('51 exit code float', async ({ request }) => {
		const t = await (await request.get('/exit_code_table.php?exit_code=1.5')).text();
		expect(t).toMatch(/Invalid exit-code given/i);
	});

	test('52 exit code whitespace prefixed', async ({ request }) => {
		const t = await (await request.get('/exit_code_table.php?exit_code=%200')).text();
		expect(t).toMatch(/Invalid exit-code given/i);
	});

	test('53 exit code zero-padded', async ({ request }) => {
		const r = await request.get('/exit_code_table.php?exit_code=00');
		const t = await r.text();
		expect(t.length).toBeGreaterThan(0);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('54 usage stats missing runtime', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_missing_rt')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0`)).text();
		expect(t).toMatch(/runtime is not set/i);
	});

	test('55 usage stats exit code below range', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_low_exit')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=-2&runtime=1.0`)).text();
		expect(t).toMatch(/Invalid exit_code value: -2|Parameters contain wrong values/i);
	});

	test('56 usage stats scientific runtime', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_sci_rt')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0&runtime=1e3`)).text();
		expect(t).toMatch(/Invalid format for parameter: runtime/i);
	});

	test('57 usage stats uppercase run_uuid', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_upper_uuid')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=AAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA&git_hash=pipinstall&exit_code=0&runtime=1.0`)).text();
		expect(t).toMatch(/Invalid format for parameter: run_uuid/i);
	});

	test('58 usage stats short git hash', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_short_git')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=abc&exit_code=0&runtime=1.0`)).text();
		expect(t).toMatch(/Invalid format for parameter: git_hash/i);
	});

	test('59 usage stats boolean string has_sbatch', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_bool_sbatch')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=true&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0&runtime=1.0`)).text();
		expect(t).toMatch(/Invalid format for parameter: has_sbatch/i);
	});

	test('60 tutorial very long name', async ({ request }) => {
		const t = await (await request.get('/tutorials.php?tutorial=' + 'a'.repeat(300))).text();
		expect(t).toMatch(/Invalid file|Invalid tutorial name/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('61 tutorial duplicate payload then valid', async ({ request }) => {
		const payload = '<script>window.__tutDup=1</script>';
		const t = await (await request.get('/tutorials.php?tutorial=' + encodeURIComponent(payload) + '&tutorial=basics')).text();
		expect(t).not.toContain(payload);
		expect(t).not.toContain('<script>window.__tutDup=1</script>');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('62 tutorial duplicate valid then payload', async ({ request }) => {
		const payload = '<img src=x onerror="window.__tutDup2=1">';
		const t = await (await request.get('/tutorials.php?tutorial=basics&tutorial=' + encodeURIComponent(payload))).text();
		expect(t).toContain('Invalid tutorial name');
		expect(t).not.toContain(payload);
	});

	test('63 share_internal missing user_id', async ({ request }) => {
		const r = await request.post('/share_internal.php?experiment_name=e2e', {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('x') } }
		});
		expect(await r.text()).toMatch(/invalid user_id or experiment_name/i);
	});

	test('64 share_internal missing experiment_name', async ({ request }) => {
		const r = await request.post('/share_internal.php?user_id=e2e_user', {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('x') } }
		});
		expect(await r.text()).toMatch(/invalid user_id or experiment_name/i);
	});

	test('65 manifest missing password key', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_nopwkey'), [manifestEntry('outfile', 'x')]);
		delete base.password;
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/manifest missing key password/i);
	});

	test('66 manifest missing update key', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_noupdatekey'), [manifestEntry('outfile', 'x')]);
		delete base.update;
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/manifest missing key update/i);
	});

	test('67 manifest missing update_uuid key', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_nouuidkey'), [manifestEntry('outfile', 'x')]);
		delete base.update_uuid;
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/manifest missing key update_uuid/i);
	});

	test('68 manifest numeric schema version', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_numschema'), [manifestEntry('outfile', 'x')], { schema_version: 1 });
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/unsupported manifest schema_version/i);
	});

	test('69 manifest duplicate archive path', async ({ request }) => {
		const files = [
			manifestEntry('outfile', 'x', { name: 'first' }),
			manifestEntry('outfile', 'x', { name: 'second' })
		];
		const base = manifestObject('e2e_user', unique('e2e_duppath'), files);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/duplicate file entry/i);
	});

	test('70 manifest duplicate display name', async ({ request }) => {
		const files = [
			manifestEntry('a.txt', 'x', { name: 'same' }),
			manifestEntry('b.txt', 'x', { name: 'same' })
		];
		const base = manifestObject('e2e_user', unique('e2e_dupname'), files);
		const r = await postManifest(request, base, buildZip({ 'a.txt': 'x', 'b.txt': 'x' }));
		expect(await r.text()).toMatch(/duplicate file entry/i);
	});

	test('71 manifest dotfile display name', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_dotname'), [manifestEntry('outfile', 'x', { name: '.user.ini' })]);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/unsafe file name/i);
	});

	test('72 manifest absolute archive path', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_abs'), [manifestEntry('outfile', 'x', { archive_path: '/etc/passwd' })]);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/unsafe archive_path/i);
	});

	test('73 manifest empty archive path', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_emptyarch'), [manifestEntry('outfile', 'x', { archive_path: '' })]);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/unsafe archive_path/i);
	});

	test('74 manifest archive trailing slash', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_archslash'), [manifestEntry('outfile', 'x', { archive_path: 'outfile/' })]);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/unsafe archive_path/i);
	});

	test('75 manifest archive dot segment', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_archdot'), [manifestEntry('outfile', 'x', { archive_path: 'a/./b' })]);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/unsafe archive_path/i);
	});

	test('76 manifest uppercase sha256', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_uppersha'), [manifestEntry('outfile', 'x', { sha256: 'A'.repeat(64) })]);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/bad sha256/i);
	});

	test('77 manifest string size', async ({ request }) => {
		const entry = manifestEntry('outfile', 'x');
		entry.size = '1';
		const base = manifestObject('e2e_user', unique('e2e_strsize'), [entry]);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/bad size for file entry/i);
	});

	test('78 manifest negative size', async ({ request }) => {
		const entry = manifestEntry('outfile', 'x');
		entry.size = -1;
		const base = manifestObject('e2e_user', unique('e2e_negsize'), [entry]);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/bad size for file entry/i);
	});

	test('79 manifest empty files list', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_nofiles'), []);
		const r = await postManifest(request, base, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/manifest has no files/i);
	});

	test('80 manifest invalid bundle data', async ({ request }) => {
		const base = manifestObject('e2e_user', unique('e2e_badzip'), [manifestEntry('outfile', 'x')]);
		const r = await postManifest(request, base, Buffer.from('definitely not a zip'));
		expect(await r.text()).toMatch(/bundle is not a valid zip file/i);
	});
});
