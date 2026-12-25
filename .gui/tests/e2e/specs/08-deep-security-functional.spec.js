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

function uploadLegacy(request, experiment, files, extraQuery = '') {
	const multipart = {};
	for (const [field, file] of Object.entries(files)) {
		const content = Buffer.isBuffer(file.content) ? file.content : Buffer.from(String(file.content), 'utf8');
		multipart[field] = {
			name: file.name || field,
			mimeType: file.mimeType || 'text/plain',
			buffer: content
		};
	}
	return request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}${extraQuery}`, { multipart });
}

test.describe('Deep functional and security coverage', () => {
	test('offline assets and PWA files stay public, clean and usable', async ({ request }) => {
		const assets = await request.get('/offline_assets.php');
		expect(assets.ok()).toBeTruthy();
		expect((await assets.headers())['content-type'] || '').toContain('application/json');
		expect((await assets.headers())['cache-control']).toBe('no-store');
		const list = await assets.json();
		expect(Array.isArray(list)).toBeTruthy();
		for (const expected of ['index.php', 'gui.php', 'share.php', '404.php', 'manifest.webmanifest', 'tutorials.php?tutorial=basics']) {
			expect(list, `Missing offline asset ${expected}`).toContain(expected);
		}
		expect(list.some((entry) => entry.includes('service-worker') || entry.startsWith('tests/') || entry.includes('shares/'))).toBe(false);

		const manifest = await request.get('/manifest.webmanifest');
		expect(manifest.ok()).toBeTruthy();
		const manifestJson = JSON.parse(await manifest.text());
		expect(manifestJson.name).toContain('OmniOpt2');
		expect(Array.isArray(manifestJson.icons)).toBeTruthy();
		expect(manifestJson.icons.length).toBeGreaterThan(0);
		for (const icon of manifestJson.icons) {
			const iconResponse = await request.get('/' + icon.src.replace(/^\/+/, ''));
			expect(iconResponse.ok(), `Icon ${icon.src} missing`).toBeTruthy();
			expect((await iconResponse.headers())['content-type'] || '').toContain('image/png');
			const bytes = await iconResponse.body();
			expect(bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))).toBe(true);
		}

		const serviceWorker = await request.get('/service-worker.js');
		expect(serviceWorker.ok()).toBeTruthy();
		const swText = await serviceWorker.text();
		expect(swText).toContain('CACHE_NAME');
		expect(swText).not.toContain('eval(');
	});

	test('tutorials load valid content and reject traversal and array parameters', async ({ request }) => {
		const valid = await request.get('/tutorials.php?tutorial=basics');
		expect(valid.ok()).toBeTruthy();
		const validText = await valid.text();
		expect(validText).toContain('OmniOpt2');
		expect(validText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);

		const traversal = await request.get('/tutorials.php?tutorial=' + encodeURIComponent('../../etc/passwd'));
		const traversalText = await traversal.text();
		expect(traversalText).toContain('Invalid tutorial name');
		expect(traversalText).not.toContain('root:');

		const arrayParam = await request.get('/tutorials.php?tutorial[]=basics');
		const arrayText = await arrayParam.text();
		expect(arrayText).toContain('Invalid tutorial name');
		expect(arrayText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
	});

	test('share export and overview do not execute stored or reflected payloads', async ({ page, request }) => {
		const xssExport = await request.get(shareRunUrl(meta.fixture.xssUser, meta.fixture.xssExperiment, meta.fixture.xssRun) + '&export_and_exit=1');
		expect(xssExport.ok()).toBeTruthy();
		const exportHtml = await xssExport.text();
		expect(exportHtml).toContain('<!DOCTYPE html>');
		expect(exportHtml).not.toContain('</script><script>window.__omnioptXss=1');
		expect(exportHtml).not.toContain('<img src=x onerror="window.__omnioptImgXss=1">');
		expect(exportHtml).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);

		const sortPayload = '"><img src=x onerror="window.__sortXss=1">';
		await page.goto(shareRunUrl() + '&sort=' + encodeURIComponent(sortPayload), { waitUntil: 'domcontentloaded' });
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });
		expect(await page.evaluate(() => window.__sortXss)).toBeUndefined();
		const html = await page.content();
		expect(html).not.toContain('<img src=x onerror');
		expect(html).not.toContain('onerror="window.__sortXss');

		await page.goto('/share.php?show_overview=1&user_id=' + encodeURIComponent(sortPayload), { waitUntil: 'domcontentloaded' });
		expect(await page.evaluate(() => window.__sortXss)).toBeUndefined();
		const overviewHtml = await page.content();
		expect(overviewHtml).not.toContain('<img src=x onerror');
		expect(overviewHtml).not.toContain('onerror="window.__sortXss');
	});

	test('password can be supplied per request and auth cookies are hardened', async ({ request }) => {
		const protectedParams = `user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`;
		const unauth = await request.get(`/get_log.php?${protectedParams}&filename=outfile&raw=1`);
		expect(unauth.status()).toBe(403);
		const setCookie = (await unauth.headers())['set-cookie'] || '';
		expect(setCookie).toContain('PHPSESSID=');
		expect(setCookie).toMatch(/HttpOnly/i);
		expect(setCookie).toMatch(/SameSite=Lax/i);

		const log = await request.get(`/get_log.php?${protectedParams}&filename=outfile&raw=1&password=${encodeURIComponent(meta.fixture.password)}`);
		expect(log.ok()).toBeTruthy();
		expect((await log.json()).data.content).toContain('Run-Program');

		const svg = await request.get(`/get_svg.php?file=shares/${meta.fixture.passwordUser}/${meta.fixture.passwordExperiment}/${meta.fixture.passwordRun}/profile_svg&password=${encodeURIComponent(meta.fixture.password)}`);
		expect(svg.ok()).toBeTruthy();
		expect((await svg.headers())['content-type'] || '').toContain('image/svg+xml');

		const download = await request.get(`/download_share_all.php?${protectedParams}&password=${encodeURIComponent(meta.fixture.password)}`);
		expect(download.ok()).toBeTruthy();
		expect((await download.headers())['content-type'] || '').toContain('application/zip');

		const arrayPassword = await request.get(`/get_log.php?${protectedParams}&filename=outfile&raw=1&password[]=${encodeURIComponent(meta.fixture.password)}`);
		expect(arrayPassword.status()).toBe(403);

		const passwordHash = await request.get(`/get_log.php?${protectedParams}&filename=password.sha256&raw=1&password=${encodeURIComponent(meta.fixture.password)}`);
		const passwordHashText = await passwordHash.text();
		expect(passwordHashText).toMatch(/Invalid filename/i);
		expect(passwordHashText).not.toContain('$2y$');
		expect(passwordHashText).not.toContain('$argon2');

		const hashFile = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=hash.md5&raw=1`);
		expect(await hashFile.text()).toMatch(/Invalid filename/i);
	});

	test('password login regenerates the session id and keeps the session cookie protected', async ({ context, page }) => {
		await context.addCookies([{ name: 'PHPSESSID', value: 'attackerfixedsession', url: 'http://127.0.0.1/' }]);
		await page.goto(shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun), { waitUntil: 'domcontentloaded' });
		await page.locator('#password').fill(meta.fixture.password);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.locator('#passwordForm button[type="submit"]').click()
		]);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });

		const cookies = await context.cookies();
		const session = cookies.find((cookie) => cookie.name === 'PHPSESSID');
		expect(session).toBeTruthy();
		expect(session.value).not.toBe('attackerfixedsession');
		expect(session.httpOnly).toBe(true);
		expect(String(session.sameSite).toLowerCase()).toBe('lax');

		const overview = await page.evaluate(async (query) => {
			const response = await fetch('/get_overview_data.php?' + query);
			return { status: response.status, body: await response.text() };
		}, `user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`);
		expect(overview.status).toBe(200);
		expect(JSON.parse(overview.body).total).toBe(8);
	});

	test('legacy uploads deduplicate, isolate runs and enforce passwords on updates', async ({ request }) => {
		const duplicateExp = uniqueExperiment('e2e_dedup');
		const duplicateContent = `dedup-marker-${duplicateExp}`;
		const first = await uploadLegacy(request, duplicateExp, { outfile: { content: duplicateContent } });
		expect(await first.text()).toMatch(/successfully shared|See http/i);
		const second = await uploadLegacy(request, duplicateExp, { outfile: { content: duplicateContent } });
		expect(await second.text()).toMatch(/already seems to have been uploaded/i);

		const logRun0 = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${duplicateExp}&run_nr=0&filename=outfile&raw=1`);
		expect((await logRun0.json()).data.content).toContain(duplicateContent);
		const run1 = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${duplicateExp}&run_nr=1&filename=outfile&raw=1`);
		const run1Text = await run1.text();
		expect(run1Text).not.toContain(duplicateContent);
		expect(run1Text).toMatch(/not uploaded|not found|Invalid/i);

		const updateExp = uniqueExperiment('e2e_update');
		const uuid = `e2e-uuid-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
		const initial = `update-initial-${updateExp}`;
		const updated = `update-changed-${updateExp}`;
		const create = await uploadLegacy(request, updateExp, {
			outfile: { content: initial },
			run_uuid: { content: uuid }
		}, '&password=update-secret');
		expect(await create.text()).toMatch(/successfully shared|See http/i);

		const noPassword = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${updateExp}&run_nr=0&filename=outfile&raw=1`);
		expect(noPassword.status()).toBe(403);
		const withPassword = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${updateExp}&run_nr=0&filename=outfile&raw=1&password=update-secret`);
		expect(withPassword.ok()).toBeTruthy();
		expect((await withPassword.json()).data.content).toContain(initial);

		const wrongUpdate = await uploadLegacy(request, updateExp, { outfile: { content: `overwrite-${updateExp}` } }, `&update_uuid=${encodeURIComponent(uuid)}&password=wrong-password`);
		expect(await wrongUpdate.text()).toMatch(/password.*does not match/i);
		const stillInitial = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${updateExp}&run_nr=0&filename=outfile&raw=1&password=update-secret`);
		expect((await stillInitial.json()).data.content).toContain(initial);

		const goodUpdate = await uploadLegacy(request, updateExp, { outfile: { content: updated } }, `&update_uuid=${encodeURIComponent(uuid)}&password=update-secret`);
		expect(await goodUpdate.text()).toMatch(/See http|live-results|successfully shared/i);
		const afterUpdate = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${updateExp}&run_nr=0&filename=outfile&raw=1&password=update-secret`);
		expect((await afterUpdate.json()).data.content).toContain(updated);
	});

	test('manifest uploads ignore undeclared zip entries and do not extract dangerous files', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_manifest_extra');
		const file = manifestEntry('outfile', `safe-manifest-${experiment}`);
		const manifest = makeManifest(meta.fixture.user, experiment, [file]);
		const zip = buildZip({
			outfile: file.data,
			'shell.php': "<?php echo 'EXTRA_SHELL_MARKER'; ?>",
			'.user.ini': 'auto_prepend_file=/etc/passwd',
			'../escape.txt': 'EXTRA_ESCAPE_MARKER'
		});
		const upload = await postManifest(request, manifest, zip);
		expect(upload.ok()).toBeTruthy();
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const safe = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect((await safe.json()).data.content).toContain(`safe-manifest-${experiment}`);

		const shell = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=shell.php&raw=1`);
		const shellText = await shell.text();
		expect(shellText).not.toContain('EXTRA_SHELL_MARKER');
		expect(shellText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);

		const dotfile = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=.htaccess`);
		const dotfileText = await dotfile.text();
		expect(dotfileText).not.toContain('auto_prepend_file');
		expect(dotfileText).toMatch(/Invalid filename|Invalid/i);
	});

	test('manifest validation rejects invalid entries and extra unsafe fields', async ({ request }) => {
		const simpleZip = () => buildZip({ outfile: 'safe content' });

		const unsafeName = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_badname'), [manifestEntry('outfile', 'x', { name: '../pwn' })]), simpleZip());
		expect(await unsafeName.text()).toMatch(/unsafe file name/i);

		const blockedName = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_blockedname'), [manifestEntry('password.sha256', 'hash')]), buildZip({ 'password.sha256': 'hash' }));
		expect(await blockedName.text()).toMatch(/file type is not allowed/i);

		const nonArrayEntry = await postManifest(request, { schema_version: '1.0', user_id: 'e2e_user', experiment_name: uniqueExperiment('e2e_nonarray'), update: false, update_uuid: null, password: '', files: ['not-an-array'] }, simpleZip());
		expect(await nonArrayEntry.text()).toMatch(/invalid file entry/i);

		const negativeSize = manifestEntry('outfile', 'x');
		negativeSize.size = -1;
		const negativeManifest = makeManifest('e2e_user', uniqueExperiment('e2e_negsize'), [negativeSize]);
		const negative = await postManifest(request, negativeManifest, simpleZip());
		expect(await negative.text()).toMatch(/bad size for file entry/i);

		const duplicatePath = [
			manifestEntry('outfile', 'x', { name: 'first' }),
			manifestEntry('outfile', 'x', { name: 'second' })
		];
		const duplicateArchive = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_duppath'), duplicatePath), buildZip({ outfile: 'x' }));
		expect(await duplicateArchive.text()).toMatch(/duplicate file entry/i);
	});

	test('bundle.zip fallback extraction skips unsafe entries and hoists single-run logs', async ({ request }) => {
		const overview = await request.get('/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_bundle&run_nr=0');
		expect(overview.ok()).toBeTruthy();
		const summary = JSON.parse(await overview.text());
		expect(summary.total).toBe(1);
		expect(summary.succeeded).toBe(1);

		const hoisted = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_bundle&run_nr=0&filename=7_0_log.out&raw=1');
		expect(hoisted.ok()).toBeTruthy();
		expect((await hoisted.json()).data.content).toContain('BUNDLE_HOISTED_LOG');

		const safeOutfile = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_bundle&run_nr=0&filename=outfile&raw=1');
		expect((await safeOutfile.json()).data.content).toContain('BUNDLE_SAFE_OUTFILE');

		const shell = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_bundle&run_nr=0&filename=shell.php&raw=1');
		expect(await shell.text()).not.toContain('BUNDLE_SHELL_EXECUTED');
	});

	test('large uploaded logs use the bounded raw mode without PHP memory errors', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_large_log');
		const marker = `LARGE-LOG-${experiment}-`;
		const body = (marker + 'x'.repeat(1024)).repeat(300);
		const upload = await uploadLegacy(request, experiment, { outfile: { content: body } });
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile`);
		expect(log.ok()).toBeTruthy();
		const payload = await log.json();
		expect(payload.data.mode).toBe('ansi');
		expect(payload.data.content.length).toBeGreaterThan(300000);
		expect(payload.data.content.startsWith('... [log truncated')).toBe(false);
	});

	test('binary uploads are rejected and do not leave readable share data', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_binary');
		const binary = Buffer.from([0x00, 0xff, 0xfe, 0xfd, 0xfc, 0x80, 0x81, 0x82, 0x00, 0x01]);
		const upload = await uploadLegacy(request, experiment, { outfile: { content: binary, mimeType: 'application/octet-stream' } });
		const text = await upload.text();
		expect(text).toMatch(/not ASCII|UTF8-file|zip/i);
		expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
	});

	test('usage statistics registration validates parameters and stores valid data', async ({ request }) => {
		const bad = await request.get('/usage_stats.php?anon_user=' + encodeURIComponent('<script>alert(1)</script>') + '&has_sbatch=1&run_uuid=11111111-1111-1111-1111-111111111111&git_hash=pipinstall&exit_code=0&runtime=1.2');
		const badText = await bad.text();
		expect(badText).toContain('Invalid format for parameter: anon_user');
		expect(badText).not.toContain('<script>alert(1)</script>');
		expect(badText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);

		const anon = sha256Hex(uniqueExperiment('e2e_usage')).slice(0, 32);
		const valid = await request.get(`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=22222222-2222-2222-2222-222222222222&git_hash=pipinstall&exit_code=0&runtime=1.5`);
		expect(valid.ok()).toBeTruthy();
		const validText = await valid.text();
		expect(validText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		expect(validText).toContain('Usage overview');

		const stat = await request.get('/get_usage_stat.php?element_id=default');
		expect(stat.ok()).toBeTruthy();
		const body = await stat.json();
		expect(body.anon_users.length).toBeGreaterThan(0);
		expect(body.runtimes.some((value) => Number(value) === 1.5)).toBe(true);
		expect(body.exit_codes.some((value) => Number(value) === 0)).toBe(true);
	});

	test('sandboxed SVG responses do not execute embedded script when opened directly', async ({ page }) => {
		const url = `/get_svg.php?file=shares/${meta.fixture.xssUser}/${meta.fixture.xssExperiment}/${meta.fixture.xssRun}/profile_svg`;
		const response = await page.goto(url, { waitUntil: 'domcontentloaded' });
		expect(response.ok()).toBeTruthy();
		const headers = await response.headers();
		expect(headers['content-security-policy'] || '').toContain('sandbox');
		expect(headers['content-type'] || '').toContain('image/svg+xml');
		await page.waitForTimeout(250);
		expect(await page.evaluate(() => window.__omnioptSvgXss)).toBeUndefined();
	});
});
