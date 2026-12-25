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
			buffer: Buffer.from(typeof manifest === 'string' ? manifest : JSON.stringify(manifest))
		}
	};
	if (bundle) {
		multipart.bundle = { name: 'bundle.zip', mimeType: 'application/zip', buffer: bundle };
	}
	return request.post('/share_internal.php', { multipart });
}

const unique = (p) => `${p}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();

test.describe('55 further distinct attack vectors', () => {
	test('01 duplicate overview user_id valid then traversal', async ({ request }) => {
		const d = JSON.parse(await (await request.get('/get_overview_data.php?user_id=e2e_user&user_id=..%2F..%2Fetc&experiment_name=e2e_exp&run_nr=0')).text());
		expect(d.error).toMatch(/Invalid user_id/i);
		expect(d.total).toBeUndefined();
	});

	test('02 duplicate overview run_nr valid then traversal', async ({ request }) => {
		const d = JSON.parse(await (await request.get('/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&run_nr=0%2F..%2F0')).text());
		expect(d.error).toMatch(/Invalid run_nr/i);
	});

	test('03 duplicate svg file valid then traversal', async ({ request }) => {
		const r = await request.get('/get_svg.php?file=shares/e2e_user/e2e_exp/0/profile_svg&file=..%2F..%2Fetc%2Fpasswd');
		expect([400, 404]).toContain(r.status());
		expect(await r.text()).not.toContain('<svg');
	});

	test('04 duplicate svg file traversal then valid', async ({ request }) => {
		const r = await request.get('/get_svg.php?file=..%2F..%2Fetc%2Fpasswd&file=shares/e2e_user/e2e_exp/0/profile_svg');
		expect(r.ok()).toBeTruthy();
		const t = await r.text();
		expect(t).toContain('<svg');
		expect(t).not.toContain('root:');
	});

	test('05 duplicate search regex invalid then valid', async ({ request }) => {
		const d = await (await request.get('/search.php?regex=' + encodeURIComponent('[') + '&regex=OmniOpt')).json();
		expect(d.error).toBeUndefined();
	});

	test('06 duplicate search regex valid then invalid', async ({ request }) => {
		const d = await (await request.get('/search.php?regex=OmniOpt&regex=' + encodeURIComponent('['))).json();
		expect(d.error).toMatch(/Invalid regex pattern/i);
	});

	test('07 duplicate download share_path valid then traversal', async ({ request }) => {
		const t = await (await request.get('/download_share_all.php?share_path=shares&share_path=..%2Fetc')).text();
		expect(t).toMatch(/Invalid share_path/i);
	});

	test('08 duplicate download user_id valid then traversal', async ({ request }) => {
		const t = await (await request.get('/download_share_all.php?user_id=e2e_user&user_id=..%2Fpwn&experiment_name=e2e_exp&run_nr=0')).text();
		expect(t).toMatch(/Error: user_id/i);
	});

	test('09 duplicate exit_code valid then XSS', async ({ request }) => {
		const payload = '<script>window.__dupEc=1</script>';
		const t = await (await request.get('/exit_code_table.php?exit_code=0&exit_code=' + encodeURIComponent(payload))).text();
		expect(t).toMatch(/Invalid exit-code given/i);
		expect(t).not.toContain(payload);
	});

	test('10 duplicate exit_code XSS then valid', async ({ request }) => {
		const payload = '<script>window.__dupEc2=1</script>';
		const t = await (await request.get('/exit_code_table.php?exit_code=' + encodeURIComponent(payload) + '&exit_code=0')).text();
		expect(t).toContain('Seems to have worked properly');
		expect(t).not.toContain(payload);
	});

	test('11 duplicate auto optimizer run valid then protected', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_exp/0') + '&run=' + encodeURIComponent('shares/e2e_user/e2e_protected/0'));
		expect(r.status()).toBe(404);
		expect((await r.json()).ok).toBe(false);
	});

	test('12 duplicate auto optimizer run protected then valid', async ({ request }) => {
		const r = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_protected/0') + '&run=' + encodeURIComponent('shares/e2e_user/e2e_exp/0'));
		expect(r.ok()).toBeTruthy();
		expect((await r.json()).ok).toBe(true);
	});

	test('13 share show_overview as array', async ({ request }) => {
		const r = await request.get('/share.php?show_overview[]=1');
		const t = await r.text();
		expect(t.length).toBeGreaterThan(0);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('14 share export_and_exit as array', async ({ request }) => {
		const r = await request.get(`/share.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&export_and_exit[]=1`);
		const t = await r.text();
		expect(t).toContain('<!DOCTYPE html>');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('15 share live_state as array', async ({ request }) => {
		const r = await request.get(`/share.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&live_state[]=1`);
		expect(r.ok()).toBeTruthy();
		const d = await r.json();
		expect(Array.isArray(d.tabs)).toBeTruthy();
	});

	test('16 share live_version as array', async ({ request }) => {
		const r = await request.get(`/share.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&live_version[]=1`);
		expect(r.ok()).toBeTruthy();
		const d = await r.json();
		expect(typeof d.version).toBe('string');
	});

	test('17 get_log raw as array', async ({ request }) => {
		const r = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=outfile&raw[]=1`);
		expect(r.ok()).toBeTruthy();
		const d = await r.json();
		expect(d.data.mode).toBe('ansi');
		expect(d.data.content).toContain('Run-Program');
	});

	test('18 exit_code image as array', async ({ request }) => {
		const r = await request.get('/exit_code_table.php?image[]=1');
		expect(r.ok()).toBeTruthy();
		expect((await r.headers())['content-type'] || '').toContain('image/png');
	});

	test('19 usage_stats array nested anon_user', async ({ request }) => {
		const t = await (await request.get('/usage_stats.php?anon_user[x]=y&has_sbatch=0&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0&runtime=1.0')).text();
		expect(t).toMatch(/Invalid format for parameter|is not set/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('20 usage_stats array run_uuid', async ({ request }) => {
		const anon = sha256Hex(unique('e2e_arruuid')).slice(0, 32);
		const t = await (await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid[]=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0&runtime=1.0`)).text();
		expect(t).toMatch(/Invalid format for parameter|is not set/i);
	});

	test('21 get_usage_stat nested object element_id', async ({ request }) => {
		await request.get('/usage_stats.php');
		const r = await request.get('/get_usage_stat.php?element_id[x]=test');
		expect(r.ok()).toBeTruthy();
		const d = await r.json();
		expect(Array.isArray(d.anon_users)).toBeTruthy();
	});

	test('22 array-style PHPSESSID cookie', async ({ request }) => {
		const r = await request.get(`/get_overview_data.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`, {
			headers: { Cookie: 'PHPSESSID[]=x' }
		});
		expect(r.status()).toBe(403);
		expect((await r.text())).not.toContain('"total"');
	});

	test('23 duplicate PHPSESSID cookies', async ({ request }) => {
		const r = await request.get(`/get_overview_data.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`, {
			headers: { Cookie: 'PHPSESSID=bad1; PHPSESSID=bad2' }
		});
		expect(r.status()).toBe(403);
		expect(await r.text()).not.toMatch(NO_PHP_ERROR);
	});

	test('24 password query with NUL suffix', async ({ request }) => {
		await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&filename=outfile&raw=1&password=${encodeURIComponent(meta.fixture.password + '\u0000')}`);
		const t = await (await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&filename=outfile&raw=1&password=${encodeURIComponent(meta.fixture.password + '\u0000')}`)).text();
		expect(t).toMatch(/Password required/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('25 password query with leading space', async ({ request }) => {
		const r = await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&filename=outfile&raw=1&password=${encodeURIComponent(' ' + meta.fixture.password)}`);
		expect(r.status()).toBe(403);
	});

	test('26 manifest user_id with whitespace', async ({ request }) => {
		const manifest = manifestObject(' e2e_user ', unique('e2e_wsuser'), [manifestEntry('outfile', 'x')]);
		const r = await postManifest(request, manifest, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/invalid user_id or experiment_name/i);
	});

	test('27 manifest experiment_name with whitespace', async ({ request }) => {
		const manifest = manifestObject('e2e_user', ` ${unique('e2e_wsexp')} `, [manifestEntry('outfile', 'x')]);
		const r = await postManifest(request, manifest, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/invalid user_id or experiment_name/i);
	});

	test('28 manifest array user_id', async ({ request }) => {
		const manifest = manifestObject(['e2e_user'], unique('e2e_arruser'), [manifestEntry('outfile', 'x')]);
		const r = await postManifest(request, manifest, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/invalid user_id or experiment_name/i);
	});

	test('29 manifest array password ignored safely', async ({ request }) => {
		const experiment = unique('e2e_arrpw');
		const marker = `arrpw-${experiment}`;
		const manifest = manifestObject('e2e_user', experiment, [manifestEntry('outfile', marker)], { password: ['x'] });
		const upload = await postManifest(request, manifest, buildZip({ outfile: marker }));
		expect(await upload.text()).toMatch(/successfully shared|See http/i);
		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect(log.status()).toBe(200);
		expect((await log.json()).data.content).toContain(marker);
	});

	test('30 manifest array update_uuid', async ({ request }) => {
		const experiment = unique('e2e_arruuid');
		const marker = `arruuid-${experiment}`;
		const manifest = manifestObject('e2e_user', experiment, [manifestEntry('outfile', marker)], { update: true, update_uuid: ['x'] });
		const upload = await postManifest(request, manifest, buildZip({ outfile: marker }));
		expect(await upload.text()).toMatch(/successfully shared|See http/i);
		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect(log.status()).toBe(200);
	});

	test('31 manifest uppercase PHP archive path', async ({ request }) => {
		const manifest = manifestObject('e2e_user', unique('e2e_upperphp'), [manifestEntry('SHELL.PHP', '<?php echo 1; ?>')]);
		const r = await postManifest(request, manifest, buildZip({ 'SHELL.PHP': '<?php echo 1; ?>' }));
		expect(await r.text()).toMatch(/file type is not allowed/i);
	});

	test('32 manifest uppercase PHP display name', async ({ request }) => {
		const entry = manifestEntry('outfile', 'x', { name: 'SHELL.PHP' });
		const manifest = manifestObject('e2e_user', unique('e2e_upperphpname'), [entry]);
		const r = await postManifest(request, manifest, buildZip({ outfile: 'x' }));
		expect(await r.text()).toMatch(/file type is not allowed/i);
	});

	test('33 legacy field named manifest with invalid JSON', async ({ request }) => {
		const experiment = unique('e2e_badmanifestfield');
		const r = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}`, {
			multipart: {
				manifest: { name: 'manifest', mimeType: 'application/json', buffer: Buffer.from('not-json') }
			}
		});
		const t = await r.text();
		expect(t).toMatch(/manifest is not valid JSON/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
		const overview = await request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0`);
		expect((JSON.parse(await overview.text()).error || '')).toMatch(/Run folder not found/i);
	});

	test('34 protected update with array password query', async ({ request }) => {
		const r = await request.post('/share_internal.php?user_id=e2e_user&experiment_name=e2e_protected&update=1&update_uuid=e2e-uuid-protected&password[]=e2e-secret', {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('overwrite') } }
		});
		expect(await r.text()).toMatch(/password.*does not match/i);
	});

	test('35 protected manifest update missing password', async ({ request }) => {
		const manifest = manifestObject(meta.fixture.passwordUser, meta.fixture.passwordExperiment, [manifestEntry('outfile', 'overwrite')], {
			update: true,
			update_uuid: 'e2e-uuid-protected',
			password: ''
		});
		const r = await postManifest(request, manifest, buildZip({ outfile: 'overwrite' }));
		expect(await r.text()).toMatch(/password.*does not match/i);
	});

	test('36 protected get_svg wrong password query', async ({ request }) => {
		const r = await request.get(`/get_svg.php?file=shares/${meta.fixture.passwordUser}/${meta.fixture.passwordExperiment}/${meta.fixture.passwordRun}/profile_svg&password=wrong`);
		expect(r.status()).toBe(403);
		expect(await r.text()).not.toContain('<svg');
	});

	test('37 protected get_overview wrong password query', async ({ request }) => {
		const r = await request.get(`/get_overview_data.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&password=wrong`);
		expect(r.status()).toBe(403);
		expect(await r.text()).not.toContain('"total"');
	});

	test('38 protected download wrong password query', async ({ request }) => {
		const r = await request.get(`/download_share_all.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&password=wrong`);
		expect(r.status()).toBe(403);
		expect(await r.text()).not.toContain('PK');
	});

	test('39 protected get_log empty password query', async ({ request }) => {
		const r = await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&filename=outfile&raw=1&password=`);
		expect(r.status()).toBe(403);
	});

	test('40 get_log mixed-case blocked password hash name', async ({ request }) => {
		const t = await (await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=${encodeURIComponent('PaSsWoRd.ShA256')}&raw=1`)).text();
		expect(t).toMatch(/Invalid filename/i);
		expect(t).not.toContain('$2y$');
	});

	test('41 get_log encoded backslash traversal', async ({ request }) => {
		const t = await (await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=..%5c..%5coutfile&raw=1`)).text();
		expect(t).toMatch(/Invalid filename/i);
		expect(t).not.toContain('Run-Program');
	});

	test('42 get_log nested dotdot filename', async ({ request }) => {
		const t = await (await request.get(`/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=${encodeURIComponent('single_runs/1/../1_0_log.out')}&raw=1`)).text();
		expect(t).toMatch(/Invalid filename/i);
	});

	test('43 get_log nested double slash filename', async ({ request }) => {
		const t = await (await request.get(`/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=${encodeURIComponent('single_runs//1/x')}&raw=1`)).text();
		expect(t).toMatch(/Invalid filename/i);
	});

	test('44 get_debug_log protected no auth', async ({ request }) => {
		const r = await request.get(`/get_debug_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`);
		expect(r.status()).toBe(403);
		expect(await r.text()).not.toContain('e2e debug message');
	});

	test('45 get_debug_log protected wrong password', async ({ request }) => {
		const r = await request.get(`/get_debug_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&password=wrong`);
		expect(r.status()).toBe(403);
	});

	test('46 auto optimizer results error does not reflect payload', async ({ request }) => {
		const payload = '<script>window.__aoErr=1</script>';
		const r = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent(payload));
		expect(r.status()).toBe(404);
		const t = await r.text();
		expect(t).not.toContain(payload);
		expect(t).not.toContain('<script>');
	});

	test('47 auto optimizer live ignores reflected query payload', async ({ request }) => {
		const payload = '<script>window.__aoLiveProbe=1</script>';
		const r = await request.get('/auto_optimizer_live.php?probe=' + encodeURIComponent(payload));
		expect(r.ok()).toBeTruthy();
		const t = await r.text();
		expect(t).not.toContain(payload);
		expect(t).not.toContain('<script>window.__aoLiveProbe');
	});

	test('48 get_usage_stat does not reflect element_id payload', async ({ request }) => {
		await request.get('/usage_stats.php');
		const payload = '<img src=x onerror="window.__usageReflect=1">';
		const r = await request.get('/get_usage_stat.php?element_id=' + encodeURIComponent(payload));
		expect(r.ok()).toBeTruthy();
		const t = await r.text();
		expect(t).not.toContain(payload);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('49 search does not reflect SVG payload', async ({ request }) => {
		const payload = '<svg onload="window.__searchSvg=1">';
		const r = await request.get('/search.php?regex=' + encodeURIComponent(payload));
		const t = await r.text();
		expect(t).not.toContain(payload);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('50 share sort SVG payload not reflected as raw HTML', async ({ request }) => {
		const payload = '"><svg onload="window.__sortSvg=1">';
		const t = await (await request.get(`/share.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&sort=${encodeURIComponent(payload)}`)).text();
		expect(t).not.toContain('<svg onload="window.__sortSvg=1">');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('51 share filter regex SVG payload escaped', async ({ request }) => {
		const payload = '<svg onload="window.__filterSvg=1">';
		const t = await (await request.get(`/share.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filter_tabs_regex=${encodeURIComponent(payload)}`)).text();
		expect(t).not.toContain('<svg onload="window.__filterSvg=1">');
		expect(t).toContain('Wrong Regex format');
	});

	test('52 tutorial nonexistent valid-format name', async ({ request }) => {
		const t = await (await request.get('/tutorials.php?tutorial=does_not_exist')).text();
		expect(t).toMatch(/Invalid file/i);
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('53 get_svg duplicate file last traversal', async ({ request }) => {
		const r = await request.get('/get_svg.php?file=shares/e2e_user/e2e_exp/0/profile_svg&file=..%2F..%2Fetc%2Fpasswd');
		expect([400, 404]).toContain(r.status());
		expect(await r.text()).not.toContain('root:');
	});

	test('54 download share_path points into a run directory', async ({ request }) => {
		const r = await request.get('/download_share_all.php?share_path=shares%2Fe2e_user%2Fe2e_exp%2F0&user_id=e2e_user&experiment_name=e2e_exp&run_nr=0');
		const t = await r.text();
		expect(t).toMatch(/Run folder is not available|Archive could not be found/i);
		expect(t).not.toContain('PK');
	});

	test('55 share duplicate password POST fields use last value', async ({ request }) => {
		const url = `/share.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`;
		const r = await request.post(url, {
			headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
			data: `password=${encodeURIComponent(meta.fixture.password)}&password=wrong-last`
		});
		const t = await r.text();
		expect(t).toContain('password you entered was wrong');
		expect(t).not.toContain('id="main_window"');
	});
});
