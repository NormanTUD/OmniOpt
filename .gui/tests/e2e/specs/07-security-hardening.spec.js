const { test, expect } = require('../fixtures');
const {
	meta,
	gotoPage,
	shareRunUrl,
	assertNoPhpFailure,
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

test.describe('Security hardening', () => {
	test('reflected XSS payloads are escaped on share, tutorial, exit-code and filter errors', async ({ page, request }) => {
		const payload = '<img src=x onerror="window.__reflectedXss=1">';
		const share = await page.goto(
			`/share.php?user_id=${encodeURIComponent(payload)}&experiment_name=e2e_exp&run_nr=0`,
			{ waitUntil: 'domcontentloaded' }
		);
		expect([200, 400]).toContain(share.status());
		await assertNoPhpFailure(page, share);
		const shareHtml = await page.content();
		expect(shareHtml).not.toContain(payload);
		expect(shareHtml).toContain('&lt;img');
		expect(await page.evaluate(() => window.__reflectedXss)).toBeUndefined();

		const tutorial = await request.get('/tutorials.php?tutorial=' + encodeURIComponent('<script>alert(1)</script>'));
		const tutorialText = await tutorial.text();
		expect(tutorialText).toContain('Invalid tutorial name');
		expect(tutorialText).not.toContain('<script>alert(1)</script>');

		const exitCode = await request.get('/exit_code_table.php?exit_code=' + encodeURIComponent('<script>alert(1)</script>'));
		const exitText = await exitCode.text();
		expect(exitText).toContain('Invalid exit-code given');
		expect(exitText).not.toContain('<script>alert(1)</script>');

		const filterPayload = '<script>window.__filterXss=1</script>';
		await gotoPage(page, shareRunUrl() + '&filter_tabs_regex=' + encodeURIComponent(filterPayload));
		const filterHtml = await page.content();
		expect(filterHtml).not.toContain(filterPayload);
		expect(await page.evaluate(() => window.__filterXss)).toBeUndefined();
	});

	test('array query parameters do not trigger PHP warnings or fatal errors', async ({ request }) => {
		const urls = [
			'/get_log.php?run_nr[]=0&user_id=e2e_user&experiment_name=e2e_exp&filename=outfile',
			'/get_debug_log.php?run_nr=0&user_id[]=e2e_user&experiment_name=e2e_exp',
			'/get_svg.php?file[]=shares/e2e_user/e2e_exp/0/profile_svg',
			'/search.php?regex[]=OmniOpt',
			'/auto_optimizer_results.php?run[]=shares/e2e_user/e2e_exp/0',
			'/download_share_all.php?user_id[]=e2e_user&experiment_name=e2e_exp&run_nr=0'
		];
		for (const url of urls) {
			const response = await request.get(url);
			const text = await response.text();
			expect(text, `Unexpected PHP output for ${url}`).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
			expect(text.length, `Empty error response for ${url}`).toBeGreaterThan(0);
		}
	});

	test('path traversal, null bytes and symlinks are rejected by file endpoints', async ({ request }) => {
		const base = `/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&raw=1&filename=`;
		for (const filename of [
			'../../etc/passwd',
			'..%2f..%2fetc%2fpasswd',
			'..\\..\\..\\etc\\passwd',
			'single_runs/../../outfile',
			'%2Fetc%2Fpasswd',
			'outfile%00.png',
			'.hidden'
		]) {
			const response = await request.get(base + filename);
			const text = await response.text();
			expect(text, `Traversal leaked content for ${filename}`).not.toContain('root:');
			expect(text, `Traversal leaked content for ${filename}`).not.toContain('Run-Program');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}

		for (const file of [
			'../../etc/passwd',
			'shares/e2e_user/e2e_exp/0/results.csv',
			'%2Fetc%2Fpasswd',
			'shares/e2e_user/e2e_exp/0/profile_svg%00.png'
		]) {
			const response = await request.get('/get_svg.php?file=' + file);
			expect([400, 404]).toContain(response.status());
			expect(await response.text()).not.toContain('<svg');
		}

		const traversal = await request.get('/get_overview_data.php?user_id=' + encodeURIComponent('../../etc') + '&experiment_name=passwd&run_nr=0');
		const traversalData = JSON.parse(await traversal.text());
		expect(traversalData.error || '').toMatch(/Invalid user_id/);
		expect(traversalData.total).toBeUndefined();

		const debugTraversal = await request.get('/get_debug_log.php?user_id=' + encodeURIComponent('../../etc') + '&experiment_name=passwd&run_nr=0');
		const debugText = await debugTraversal.text();
		expect(debugText).not.toContain('e2e debug message');
		expect(debugText).toMatch(/Invalid user_id|Invalid/);

		const symlinkLog = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_symlink&run_nr=0&filename=link_out&raw=1');
		const symlinkText = await symlinkLog.text();
		expect(symlinkText).toMatch(/Invalid log path/i);
		expect(symlinkText).not.toContain('Run-Program');

		const symlinkRun = await request.get('/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_symlink_run&run_nr=0');
		const symlinkData = JSON.parse(await symlinkRun.text());
		expect(symlinkData.error || '').toMatch(/Run folder not found/i);
		expect(symlinkData.total).toBeUndefined();
	});

	test('upload rejects traversal, dangerous names and blocked file types', async ({ request }) => {
		const userCases = [
			{ query: 'user_id=..%2F..%2Fpwn&experiment_name=e2e', expected: /invalid user_id or experiment_name/i },
			{ query: 'user_id=e2e_user&experiment_name=..%2Fpwn', expected: /invalid user_id or experiment_name/i },
			{ query: 'user_id=e2e_user%3Brm&experiment_name=e2e', expected: /invalid user_id or experiment_name/i }
		];
		for (const item of userCases) {
			const response = await request.post('/share_internal.php?' + item.query, {
				multipart: {
					outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('hello') }
				}
			});
			expect(await response.text()).toMatch(item.expected);
		}

		const fileCases = [
			{ name: '../shell.php', expected: /invalid file name|not allowed/i },
			{ name: '/etc/shell.php', expected: /invalid file name|not allowed/i },
			{ name: 'bad name.php', expected: /invalid file name/i },
			{ name: '.htaccess', expected: /invalid file name/i },
			{ name: 'shell.php', expected: /not allowed/i },
			{ name: 'shell.phtml', expected: /not allowed/i },
			{ name: 'evil.php.jpg', expected: /not allowed/i },
			{ name: 'password.sha256', expected: /not allowed/i },
			{ name: 'hash.md5', expected: /not allowed/i }
		];
		for (const item of fileCases) {
			const experiment = uniqueExperiment('e2e_sec_upload');
			let response;
			if (item.name.includes('/')) {
				const boundary = '----E2EBoundary' + Date.now();
				const body = [
					`--${boundary}`,
					`Content-Disposition: form-data; name="outfile"; filename="${item.name}"`,
					'Content-Type: text/plain',
					'',
					'<?php echo 1; ?>',
					`--${boundary}--`,
					''
				].join('\r\n');
				response = await request.post(`/share_internal.php?user_id=e2e_user&experiment_name=${experiment}`, {
					headers: { 'Content-Type': `multipart/form-data; boundary=${boundary}` },
					data: body
				});
			} else {
				response = await request.post(`/share_internal.php?user_id=e2e_user&experiment_name=${experiment}`, {
					multipart: {
						outfile: { name: item.name, mimeType: 'text/plain', buffer: Buffer.from('<?php echo 1; ?>') }
					}
				});
			}
			expect(await response.text(), `Upload filename ${item.name} was not rejected`).toMatch(item.expected);
		}
	});

	test('manifest upload rejects malformed, traversal and inconsistent bundles', async ({ request }) => {
		const simpleZip = () => buildZip({ outfile: 'safe content' });

		const invalidJson = await postManifest(request, '{', simpleZip());
		expect(await invalidJson.text()).toMatch(/manifest is not valid JSON/i);

		const missingKey = await postManifest(request, { schema_version: '1.0' }, simpleZip());
		expect(await missingKey.text()).toMatch(/manifest missing key/i);

		const wrongSchema = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_schema'), [manifestEntry('outfile', 'x')], { schema_version: '2.0' }), simpleZip());
		expect(await wrongSchema.text()).toMatch(/unsupported manifest schema_version/i);

		const missingBundle = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_nobundle'), [manifestEntry('outfile', 'x')]));
		expect(await missingBundle.text()).toMatch(/bundle\.zip missing/i);

		const invalidBundle = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_badzip'), [manifestEntry('outfile', 'x')]), Buffer.from('not a zip'));
		expect(await invalidBundle.text()).toMatch(/bundle is not a valid zip file/i);

		const traversalEntry = manifestEntry('../escape.txt', 'x');
		const traversalManifest = makeManifest('e2e_user', uniqueExperiment('e2e_trav'), [traversalEntry]);
		const traversalBundle = buildZip({ '../escape.txt': 'x' });
		const traversal = await postManifest(request, traversalManifest, traversalBundle);
		expect(await traversal.text()).toMatch(/unsafe archive_path/i);

		const blockedManifest = makeManifest('e2e_user', uniqueExperiment('e2e_php'), [manifestEntry('shell.php', '<?php echo 1; ?>')]);
		const blocked = await postManifest(request, blockedManifest, buildZip({ 'shell.php': '<?php echo 1; ?>' }));
		expect(await blocked.text()).toMatch(/file type is not allowed/i);

		const duplicateEntry = manifestEntry('outfile', 'same');
		const duplicateManifest = makeManifest('e2e_user', uniqueExperiment('e2e_dup'), [duplicateEntry, duplicateEntry]);
		const duplicate = await postManifest(request, duplicateManifest, buildZip({ outfile: 'same' }));
		expect(await duplicate.text()).toMatch(/duplicate file entry/i);

		const badHashManifest = makeManifest('e2e_user', uniqueExperiment('e2e_badhash'), [manifestEntry('outfile', 'x', { sha256: 'not-a-sha' })]);
		const badHash = await postManifest(request, badHashManifest, simpleZip());
		expect(await badHash.text()).toMatch(/bad sha256/i);

		const sizeEntry = manifestEntry('outfile', 'abc');
		sizeEntry.size = 4;
		const sizeManifest = makeManifest('e2e_user', uniqueExperiment('e2e_size'), [sizeEntry]);
		const sizeMismatch = await postManifest(request, sizeManifest, buildZip({ outfile: 'abc' }));
		expect(await sizeMismatch.text()).toMatch(/size mismatch/i);

		const hashEntry = manifestEntry('outfile', 'abc', { sha256: '0'.repeat(64) });
		const hashManifest = makeManifest('e2e_user', uniqueExperiment('e2e_hash'), [hashEntry]);
		const shaMismatch = await postManifest(request, hashManifest, buildZip({ outfile: 'abc' }));
		expect(await shaMismatch.text()).toMatch(/sha256 mismatch/i);

		const missingEntry = manifestEntry('missing.txt', 'x');
		const missingManifest = makeManifest('e2e_user', uniqueExperiment('e2e_missing'), [missingEntry]);
		const missingArchive = await postManifest(request, missingManifest, buildZip({ 'other.txt': 'x' }));
		expect(await missingArchive.text()).toMatch(/not in bundle/i);

		const protectedManifest = makeManifest(meta.fixture.passwordUser, meta.fixture.passwordExperiment, [manifestEntry('outfile', 'overwrite attempt')], {
			update: true,
			update_uuid: 'e2e-uuid-protected',
			password: 'wrong-password'
		});
		const protectedUpdate = await postManifest(request, protectedManifest, buildZip({ outfile: 'overwrite attempt' }));
		expect(await protectedUpdate.text()).toMatch(/password.*does not match/i);
	});

	test('password-protected runs reject unauthenticated access to all data endpoints', async ({ request }) => {
		const log = await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&filename=outfile&raw=1`);
		expect(log.status()).toBe(403);
		expect(await log.text()).toMatch(/Password required/i);

		const wrongPassword = await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}&filename=outfile&raw=1&password=wrong-password`);
		expect(wrongPassword.status()).toBe(403);

		const debug = await request.get(`/get_debug_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`);
		expect(debug.status()).toBe(403);
		expect(await debug.text()).toMatch(/Password required/i);

		const overview = await request.get(`/get_overview_data.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`);
		expect(overview.status()).toBe(403);
		expect(await overview.text()).toMatch(/Password required/i);

		const svg = await request.get(`/get_svg.php?file=shares/${meta.fixture.passwordUser}/${meta.fixture.passwordExperiment}/${meta.fixture.passwordRun}/profile_svg`);
		expect(svg.status()).toBe(403);
		expect(await svg.text()).toMatch(/Password required/i);

		const download = await request.get(`/download_share_all.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`);
		expect(download.status()).toBe(403);
		expect(await download.text()).toMatch(/Password required/i);

		const liveVersion = await request.get(shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun) + '&live_version=1');
		expect(liveVersion.status()).toBe(403);
		expect((await liveVersion.json()).error || '').toMatch(/Password required/i);
	});

	test('password-protected run works after login via session for logs, overview, svg and download', async ({ page }) => {
		const url = shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun);
		await page.goto(url, { waitUntil: 'domcontentloaded' });
		await expect(page.locator('#passwordForm')).toBeVisible();
		await page.locator('#password').fill(meta.fixture.password);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.locator('#passwordForm button[type="submit"]').click()
		]);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });

		const results = await page.evaluate(async ({ user, experiment, run }) => {
			const urls = {
				log: `/get_log.php?user_id=${user}&experiment_name=${experiment}&run_nr=${run}&filename=outfile&raw=1`,
				debug: `/get_debug_log.php?user_id=${user}&experiment_name=${experiment}&run_nr=${run}`,
				overview: `/get_overview_data.php?user_id=${user}&experiment_name=${experiment}&run_nr=${run}`,
				svg: `/get_svg.php?file=shares/${user}/${experiment}/${run}/profile_svg`,
				download: `/download_share_all.php?user_id=${user}&experiment_name=${experiment}&run_nr=${run}`
			};
			const output = {};
			for (const [key, endpoint] of Object.entries(urls)) {
				const response = await fetch(endpoint);
				output[key] = {
					status: response.status,
					type: response.headers.get('content-type') || '',
					body: key === 'svg' || key === 'download' ? '' : await response.text()
				};
			}
			return output;
		}, {
			user: meta.fixture.passwordUser,
			experiment: meta.fixture.passwordExperiment,
			run: meta.fixture.passwordRun
		});

		expect(results.log.status).toBe(200);
		expect(JSON.parse(results.log.body).data.content).toContain('Run-Program');
		expect(results.debug.status).toBe(200);
		expect(results.debug.body).toContain('e2e debug message');
		expect(results.overview.status).toBe(200);
		expect(JSON.parse(results.overview.body).total).toBe(8);
		expect(results.svg.status).toBe(200);
		expect(results.svg.type).toContain('image/svg+xml');
		expect(results.download.status).toBe(200);
		expect(results.download.type).toContain('application/zip');
	});

	test('HTML log responses sanitize stored markup before returning HTML', async ({ request }) => {
		const response = await request.get(`/get_log.php?user_id=${meta.fixture.xssUser}&experiment_name=${meta.fixture.xssExperiment}&run_nr=${meta.fixture.xssRun}&filename=outfile`);
		expect(response.ok()).toBeTruthy();
		const payload = await response.json();
		expect(payload.data.mode).toBe('html');
		expect(payload.data.content).not.toMatch(/<(?:img|script|iframe|svg)\b/i);
		expect(payload.data.content).not.toMatch(/onerror\s*=\s*["']/i);
		expect(payload.data.content).not.toContain('<script');
		expect(payload.data.content).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)/);
	});

	test('search rejects invalid regex patterns and injection-like input safely', async ({ request }) => {
		const invalid = await request.get('/search.php?regex=' + encodeURIComponent('['));
		expect((await invalid.json()).error || '').toMatch(/Invalid regex pattern/i);

		const empty = await request.get('/search.php?regex=');
		expect((await empty.json()).error || '').toMatch(/No 'regex' parameter given/i);

		const weird = await request.get('/search.php?regex=' + encodeURIComponent('OmniOpt|.*'));
		expect(weird.ok()).toBeTruthy();
		expect((await weird.headers())['content-type'] || '').toContain('application/json');
	});

	test('private paths are forbidden and security headers are applied consistently', async ({ request }) => {
		for (const path of [
			'/.htaccess',
			'/.dockerignore',
			'/.git/HEAD',
			'/docker.sh',
			'/documentation/create.sh',
			'/tests/e2e/package.json',
			'/tests/cli_guard.php',
			'/shares/',
			'/stats/',
			'/conceptdrift/.gitignore'
		]) {
			const response = await request.get(path);
			expect(response.status(), `Path ${path} must be forbidden`).toBe(403);
		}

		const endpoints = [
			'/index.php',
			'/gui.php',
			'/share.php',
			'/search.php?regex=OmniOpt',
			`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`,
			'/auto_optimizer_live.php',
			`/auto_optimizer_results.php?run=${encodeURIComponent('shares/e2e_user/e2e_exp/0')}`,
			'/exit_code_table.php'
		];
		for (const endpoint of endpoints) {
			const response = await request.get(endpoint);
			const headers = await response.headers();
			expect(headers['x-content-type-options'], `nosniff missing for ${endpoint}`).toBe('nosniff');
			expect(headers['x-frame-options'], `frame options missing for ${endpoint}`).toBe('SAMEORIGIN');
			expect(headers['referrer-policy'], `referrer policy missing for ${endpoint}`).toBe('strict-origin-when-cross-origin');
			expect(headers['permissions-policy'] || '', `permissions policy missing for ${endpoint}`).toContain('geolocation=()');
			expect(headers['access-control-allow-origin'] || '').not.toBe('*');
		}

		const svg = await request.get(`/get_svg.php?file=shares/${meta.fixture.user}/${meta.fixture.experiment}/${meta.fixture.run}/profile_svg`);
		const svgHeaders = await svg.headers();
		expect(svgHeaders['content-security-policy'] || '').toContain("default-src 'none'");
		expect(svgHeaders['content-security-policy'] || '').toContain('sandbox');
		expect(svgHeaders['cache-control']).toBe('no-store');
	});
});
