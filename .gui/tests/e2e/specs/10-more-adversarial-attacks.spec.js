const { test, expect } = require('../fixtures');
const {
	meta,
	shareRunUrl,
	buildZip,
	sha256Hex
} = require('../helpers');

function uniqueExperiment(prefix) {
	return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();
}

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

function makeManifest(user, experiment, files, overrides = {}) {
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
		multipart.bundle = {
			name: 'bundle.zip',
			mimeType: 'application/zip',
			buffer: bundle
		};
	}
	return request.post('/share_internal.php', { multipart });
}

function uploadLegacy(request, experiment, files, extraQuery = '', user = meta.fixture.user) {
	const multipart = {};
	for (const [field, file] of Object.entries(files)) {
		const content = Buffer.isBuffer(file.content) ? file.content : Buffer.from(String(file.content), 'utf8');
		multipart[field] = {
			name: file.name || field,
			mimeType: file.mimeType || 'text/plain',
			buffer: content
		};
	}
	return request.post(`/share_internal.php?user_id=${encodeURIComponent(user)}&experiment_name=${encodeURIComponent(experiment)}${extraQuery}`, { multipart });
}

test.describe('Further adversarial attacks', () => {
	test('UUID reuse across users or experiments cannot overwrite a protected run', async ({ request }) => {
		const marker = `cross-uuid-${Date.now()}`;
		const sameUserOtherExp = uniqueExperiment('e2e_cross_exp');
		const crossExpUpload = await postManifest(
			request,
			makeManifest(meta.fixture.user, sameUserOtherExp, [manifestEntry('outfile', marker)], {
				update: true,
				update_uuid: 'e2e-uuid-protected',
				password: 'wrong-password'
			}),
			buildZip({ outfile: marker })
		);
		expect(await crossExpUpload.text()).toMatch(/successfully shared|See http/i);

		const otherUser = `e2e_attacker_${Date.now()}`;
		const otherUserExp = uniqueExperiment('e2e_cross_user');
		const crossUserUpload = await postManifest(
			request,
			makeManifest(otherUser, otherUserExp, [manifestEntry('outfile', `${marker}-other`)], {
				update: true,
				update_uuid: 'e2e-uuid-protected',
				password: 'wrong-password'
			}),
			buildZip({ outfile: `${marker}-other` })
		);
		expect(await crossUserUpload.text()).toMatch(/successfully shared|See http/i);

		const protectedLog = await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&filename=outfile&raw=1&password=${encodeURIComponent(meta.fixture.password)}`);
		expect(protectedLog.status()).toBe(200);
		const protectedText = await protectedLog.text();
		expect(protectedText).toContain('Run-Program');
		expect(protectedText).not.toContain(marker);

		const isolatedLog = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${sameUserOtherExp}&run_nr=0&filename=outfile&raw=1`);
		expect(isolatedLog.status()).toBe(200);
		expect((await isolatedLog.json()).data.content).toContain(marker);
	});

	test('share_internal rejects array identity parameters and unauthenticated empty updates', async ({ request }) => {
		const arrayUser = await request.post('/share_internal.php?user_id[]=e2e_user&experiment_name=e2e_exp', {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('x') } }
		});
		expect(await arrayUser.text()).toMatch(/invalid user_id or experiment_name/i);

		const arrayExp = await request.post('/share_internal.php?user_id=e2e_user&experiment_name[]=e2e_exp', {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('x') } }
		});
		expect(await arrayExp.text()).toMatch(/invalid user_id or experiment_name/i);

		const emptyUpdateWithPassword = await request.get('/share_internal.php?user_id=e2e_user&experiment_name=e2e_protected&update=1&update_uuid=e2e-uuid-protected&password=wrong-password');
		expect(await emptyUpdateWithPassword.text()).toMatch(/password.*does not match/i);

		const protectedLog = await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=0&filename=outfile&raw=1&password=${encodeURIComponent(meta.fixture.password)}`);
		expect((await protectedLog.json()).data.content).toContain('Run-Program');
	});

	test('manifest limits reject zip entry bombs and undersized declarations', async ({ request }) => {
		const tooManyEntries = {};
		for (let i = 0; i < 20001; i++) {
			tooManyEntries[i.toString(36)] = '';
		}
		const entry = manifestEntry('outfile', 'x');
		const tooManyZip = await postManifest(
			request,
			makeManifest('e2e_user', uniqueExperiment('e2e_zip_entries'), [entry]),
			buildZip(tooManyEntries)
		);
		expect(await tooManyZip.text()).toMatch(/bundle has too many entries/i);

		const largeContent = manifestEntry('outfile', 'X'.repeat(1000), { size: 1 });
		const undersized = await postManifest(
			request,
			makeManifest('e2e_user', uniqueExperiment('e2e_undersized'), [largeContent]),
			buildZip({ outfile: 'X'.repeat(1000) })
		);
		expect(await undersized.text()).toMatch(/size mismatch/i);

		for (const archivePath of ['%2e%2e%2fpwn', 'outfile\r\nX: y', 'outfile\t.php', 'ümlaut.txt']) {
			const badEntry = manifestEntry('outfile', 'x', { archive_path: archivePath });
			const response = await postManifest(
				request,
				makeManifest('e2e_user', uniqueExperiment('e2e_badpath'), [badEntry]),
				buildZip({ outfile: 'x' })
			);
			expect(await response.text(), `Bad manifest path accepted: ${JSON.stringify(archivePath)}`).toMatch(/unsafe archive_path/i);
		}
	});

	test('missing-log help escapes hostile omitted_logs.json metadata', async ({ request }) => {
		const response = await request.get(`/get_log.php?user_id=${meta.fixture.xssUser}&experiment_name=${meta.fixture.xssExperiment}&run_nr=${meta.fixture.xssRun}&filename=not_there.log`);
		expect(response.ok()).toBeTruthy();
		const payload = await response.json();
		expect(payload.data.mode).toBe('html');
		const content = payload.data.content;
		expect(content).not.toMatch(/<img src=x onerror/i);
		expect(content).not.toContain('<script>window.__omit');
		expect(content).not.toContain('onerror="window.__omit');
		expect(content).toMatch(/&lt;(img|script)/i);
		expect(content).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
	});

	test('JSON endpoints with stored payloads do not execute script when opened directly', async ({ page }) => {
		const results = await page.goto('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_xss/0'), { waitUntil: 'domcontentloaded' });
		expect(results.ok()).toBeTruthy();
		expect((await results.headers())['content-type'] || '').toContain('application/json');
		expect(await page.evaluate(() => window.__omnioptXss)).toBeUndefined();
		expect(await page.evaluate(() => window.__omnioptImgXss)).toBeUndefined();

		const live = await page.goto('/auto_optimizer_live.php', { waitUntil: 'domcontentloaded' });
		expect(live.ok()).toBeTruthy();
		expect(await page.evaluate(() => window.__aoStatsXss)).toBeUndefined();
		expect(await page.evaluate(() => window.__aoStatsImgXss)).toBeUndefined();

		const log = await page.goto(`/get_log.php?user_id=${meta.fixture.xssUser}&experiment_name=${meta.fixture.xssExperiment}&run_nr=${meta.fixture.xssRun}&filename=outfile&raw=1`, { waitUntil: 'domcontentloaded' });
		expect(log.ok()).toBeTruthy();
		expect(await page.evaluate(() => window.__omnioptRunXss)).toBeUndefined();
	});

	test('array and duplicate parameters are handled safely across public endpoints', async ({ request }) => {
		await request.get('/usage_stats.php');
		const urls = [
			'/get_overview_data.php?user_id[]=e2e_user&experiment_name=e2e_exp&run_nr=0',
			'/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr[]=0',
			'/share.php?user_id[]=e2e_user&experiment_name=e2e_exp&run_nr=0',
			'/exit_code_table.php?exit_code[]=0',
			'/get_usage_stat.php?element_id[]=test',
			'/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename[]=outfile',
			'/get_svg.php?file=shares/e2e_user/e2e_exp/0/profile_svg&password[]=x',
			'/share_internal.php?user_id[]=e2e_user&experiment_name=e2e_exp'
		];
		for (const url of urls) {
			const response = await request.get(url);
			const text = await response.text();
			expect(text.length, `Empty response for ${url}`).toBeGreaterThan(0);
			expect(text, `PHP warning for ${url}`).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}

		const duplicateUser = await request.get('/share.php?user_id=e2e_user&user_id=' + encodeURIComponent('../pwn') + '&experiment_name=e2e_exp&run_nr=0');
		const duplicateUserText = await duplicateUser.text();
		expect(duplicateUserText).not.toContain('tab_results');
		expect(duplicateUserText).not.toContain('root:');

		const duplicateFile = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=outfile&filename=' + encodeURIComponent('../pwn'));
		const duplicateFileText = await duplicateFile.text();
		expect(duplicateFileText).toMatch(/Invalid filename/i);
		expect(duplicateFileText).not.toContain('Run-Program');
	});

	test('invalid share and overview coordinates never leak run data', async ({ request }) => {
		const shareUrls = [
			'/share.php?user_id=..%2F..%2Fetc&experiment_name=passwd&run_nr=0',
			'/share.php?user_id=e2e_user&experiment_name=..%2F..%2Fetc&run_nr=0',
			'/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0%2F..%2F0',
			'/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=-1',
			'/share.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=1e2'
		];
		for (const url of shareUrls) {
			const response = await request.get(url);
			const text = await response.text();
			expect(text).not.toContain('tab_results');
			expect(text).not.toContain('root:');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}

		const overviewUrls = [
			'/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=-1',
			'/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=1e2',
			'/get_overview_data.php?user_id=e2e_user&experiment_name=..%2Fx&run_nr=0',
			'/get_overview_data.php?user_id=..%2F..&experiment_name=e2e_exp&run_nr=0'
		];
		for (const url of overviewUrls) {
			const response = await request.get(url);
			const data = JSON.parse(await response.text());
			expect(data.error, `Overview accepted invalid coordinates: ${url}`).toBeTruthy();
			expect(data.total).toBeUndefined();
		}
	});

	test('exit-code and usage-stat endpoints reject malformed scalar edge cases cleanly', async ({ request }) => {
		await request.get('/usage_stats.php');
		for (const value of ['-1', '1.5', '999999999999999999999', '0x00']) {
			const response = await request.get('/exit_code_table.php?exit_code=' + encodeURIComponent(value));
			const text = await response.text();
			expect(text).toMatch(/Invalid exit-code given|Exit-codes must be between 0 and 255/);
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}

		const arrayTheme = await request.get('/exit_code_table.php?image=1&theme[]=light');
		expect(arrayTheme.ok()).toBeTruthy();
		expect((await arrayTheme.headers())['content-type'] || '').toContain('image/png');

		for (const element of ['test', 'developer', 'default', "test' OR 1=1 --"]) {
			const response = await request.get('/get_usage_stat.php?element_id=' + encodeURIComponent(element));
			expect(response.ok()).toBeTruthy();
			const data = await response.json();
			expect(Array.isArray(data.anon_users)).toBeTruthy();
			expect(Array.isArray(data.has_sbatch)).toBeTruthy();
			expect(Array.isArray(data.exit_codes)).toBeTruthy();
			expect(Array.isArray(data.runtimes)).toBeTruthy();
		}
	});

	test('duplicate download parameters cannot bypass validation or produce archives', async ({ request }) => {
		const duplicateUser = await request.get('/download_share_all.php?user_id=e2e_user&user_id=' + encodeURIComponent('../pwn') + '&experiment_name=e2e_exp&run_nr=0');
		const duplicateText = await duplicateUser.text();
		expect(duplicateText).toMatch(/Error: user_id is null or empty or invalid/i);
		expect(duplicateText).not.toContain('PK');

		const duplicateRun = await request.get('/download_share_all.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&run_nr=' + encodeURIComponent('../pwn'));
		const duplicateRunText = await duplicateRun.text();
		expect(duplicateRunText).toMatch(/Error: run_nr is null or empty or invalid/i);
		expect(duplicateRunText).not.toContain('PK');
	});

	test('SVG upload XXE payloads are not expanded and remain sandboxed', async ({ page, request }) => {
		const experiment = uniqueExperiment('e2e_svg_xxe');
		const xxeMarker = `XXE_MARKER_${experiment}`;
		const svg = `<?xml version="1.0"?>\n<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>\n<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50"><text>&xxe; ${xxeMarker}</text><script>window.__uploadSvgXss=1</script></svg>`;
		const upload = await uploadLegacy(request, experiment, {
			profile_svg: { content: svg, name: 'evil.svg', mimeType: 'image/svg+xml' }
		});
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const svgUrl = `/get_svg.php?file=shares/${meta.fixture.user}/${experiment}/0/profile_svg`;
		const response = await request.get(svgUrl);
		expect(response.ok()).toBeTruthy();
		expect((await response.headers())['content-type'] || '').toContain('image/svg+xml');
		expect((await response.headers())['content-security-policy'] || '').toContain('sandbox');
		const body = await response.text();
		expect(body).not.toContain('root:x:0:0');
		expect(body).toContain('&xxe;');

		const pageResponse = await page.goto(svgUrl, { waitUntil: 'domcontentloaded' });
		expect(pageResponse.ok()).toBeTruthy();
		await page.waitForTimeout(250);
		expect(await page.evaluate(() => window.__uploadSvgXss)).toBeUndefined();
	});
});
