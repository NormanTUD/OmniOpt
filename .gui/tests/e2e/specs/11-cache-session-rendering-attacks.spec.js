const { test, expect } = require('../fixtures');
const {
	meta,
	shareRunUrl,
	sha256Hex
} = require('../helpers');

function uniqueExperiment(prefix) {
	return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();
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

test.describe('Cache, session and rendering attacks', () => {
	test('sensitive responses disable caching and the service worker honors no-store', async ({ request }) => {
		const responses = [
			await request.get(shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun)),
			await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=outfile&raw=1`),
			await request.get(`/get_debug_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`),
			await request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`),
			await request.get(`/download_share_all.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`),
			await request.get('/share_internal.php')
		];
		for (const response of responses) {
			expect((await response.headers())['cache-control'] || '').toMatch(/no-store/i);
		}

		const serviceWorker = await request.get('/service-worker.js');
		expect(serviceWorker.ok()).toBeTruthy();
		const swText = await serviceWorker.text();
		expect(swText).toMatch(/cache-control/i);
		expect(swText).toMatch(/no-store/i);
	});

	test('session cookie is HttpOnly and cannot be read from JavaScript after login', async ({ context, page }) => {
		await page.goto(shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun), { waitUntil: 'domcontentloaded' });
		await page.locator('#password').fill(meta.fixture.password);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.locator('#passwordForm button[type="submit"]').click()
		]);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });

		const cookieString = await page.evaluate(() => document.cookie);
		expect(cookieString).not.toContain('PHPSESSID');
		const cookies = await context.cookies();
		const session = cookies.find((cookie) => cookie.name === 'PHPSESSID');
		expect(session).toBeTruthy();
		expect(session.httpOnly).toBe(true);
	});

	test('get_log sanitizes complex stored XSS vectors before HTML rendering', async ({ page, request }) => {
		const experiment = uniqueExperiment('e2e_sanitize');
		const payload = [
			'<script>window.__sanitizeXss=1</script>',
			'<img src="data:image/png;base64,AAAA" onerror="window.__sanitizeXss=2">',
			'<img src="javascript:window.__sanitizeXss=3">',
			'<iframe src="javascript:window.__sanitizeXss=4"></iframe>',
			'<svg onload="window.__sanitizeXss=5"><script>window.__sanitizeXss=6</script></svg>',
			'<scr<script>ipt>window.__sanitizeXss=7</scr<script>ipt>',
			'<a href="javascript:window.__sanitizeXss=8">link</a>',
			'<div style="background:url(javascript:alert(1))">styled</div>'
		].join('\n');
		const upload = await uploadLegacy(request, experiment, { outfile: { content: payload } });
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile`);
		expect(log.ok()).toBeTruthy();
		const data = await log.json();
		expect(data.data.mode).toBe('html');
		const html = data.data.content;
		expect(html).not.toMatch(/<(?:script|iframe|svg|img|a|div|style)\b/i);
		expect(html).not.toMatch(/onerror\s*=\s*["']|onload\s*=\s*["']|onclick\s*=\s*["']/i);
		expect(html).not.toMatch(/(?:href|src)\s*=\s*["']javascript:/i);

		await page.setContent('<div id="sink"></div>');
		await page.evaluate((content) => {
			document.getElementById('sink').innerHTML = content;
		}, html);
		await page.waitForTimeout(250);
		expect(await page.evaluate(() => window.__sanitizeXss)).toBeUndefined();
		expect(await page.evaluate(() => document.querySelectorAll('#sink script, #sink iframe, #sink svg').length)).toBe(0);
	});

	test('malformed debug log lines and nested JSON fields are escaped', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_debug_bad');
		const unsafe = '<img src=x onerror="window.__debugBadXss=1">';
		const script = '<script>window.__debugBadXss=2</script>';
		const lines = [
			`not json ${unsafe}`,
			JSON.stringify({
				time: [unsafe],
				msg: { nested: script },
				function_stack: [
					{ function: [unsafe], line_number: { nested: script } },
					'not-an-object'
				]
			}),
			JSON.stringify({ time: '2026-01-01 00:00:00', msg: 'ok', function_stack: 'not-an-array' })
		].join('\n');
		const upload = await uploadLegacy(request, experiment, { log: { content: lines } });
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const debug = await request.get(`/get_debug_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0`);
		expect(debug.ok()).toBeTruthy();
		const payload = await debug.json();
		const content = payload.data;
		expect(content).not.toContain('<img src=x onerror');
		expect(content).not.toContain('<script>window.__debugBadXss');
		expect(content).not.toContain('onerror="window.__debugBadXss');
		expect(content).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
	});

	test('auto optimizer results refuse protected, symlinked and traversal run folders', async ({ request }) => {
		const denied = [
			'shares/e2e_user/e2e_protected/0',
			'shares/e2e_user/e2e_protected2/0',
			'shares/e2e_user/e2e_symlink_run/0',
			'shares/e2e_user/e2e_exp/0/../../e2e_protected/0'
		];
		for (const run of denied) {
			const response = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent(run));
			expect(response.status(), `Run should not be exposed: ${run}`).toBe(404);
			const data = await response.json();
			expect(data.ok).toBe(false);
			expect(data.rows).toBeUndefined();
		}

		const nulByte = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_protected/0\u0000'));
		expect([400, 404]).toContain(nulByte.status());
		const nulData = await nulByte.json();
		expect(nulData.ok).toBe(false);
		expect(nulData.rows).toBeUndefined();

		const allowed = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_exp/0'));
		expect(allowed.ok()).toBeTruthy();
		expect((await allowed.json()).ok).toBe(true);
	});

	test('nested symlinks inside a run folder are rejected by get_log', async ({ request }) => {
		const base = '/get_log.php?user_id=e2e_user&experiment_name=e2e_symlink&run_nr=0&raw=1&filename=';
		for (const filename of ['single_runs/1/1_0_log.out', 'subdir/outfile']) {
			const response = await request.get(base + encodeURIComponent(filename));
			const text = await response.text();
			expect(text, `Nested symlink was read: ${filename}`).toMatch(/Invalid log path/i);
			expect(text).not.toContain('Run-Program');
		}
	});

	test('password form action escapes hostile query strings and array passwords do not crash', async ({ page, request }) => {
		const payload = '"><img src=x onerror="window.__pwFormXss=1"><script>window.__pwFormXss=2</script>';
		const url = shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun) + '&probe=' + encodeURIComponent(payload);
		await page.goto(url, { waitUntil: 'domcontentloaded' });
		await expect(page.locator('#passwordForm')).toBeVisible();
		const html = await page.content();
		expect(html).not.toContain('<img src=x onerror');
		expect(html).not.toContain('<script>window.__pwFormXss');
		expect(html).not.toContain('onerror="window.__pwFormXss');
		expect(await page.evaluate(() => window.__pwFormXss)).toBeUndefined();

		const arrayPassword = await request.post(shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun), {
			headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
			data: 'password[]=wrong'
		});
		const text = await arrayPassword.text();
		expect(text).toContain('password you entered was wrong');
		expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
	});

	test('usage statistics rejects out-of-range and badly formatted registrations', async ({ request }) => {
		const anon = sha256Hex(uniqueExperiment('e2e_usage_bad')).slice(0, 32);
		const uuid = '33333333-3333-3333-3333-333333333333';
		const base = `/usage_stats.php?anon_user=${anon}&run_uuid=${uuid}&git_hash=pipinstall&runtime=1.0`;

		const badExit = await request.get(base + '&has_sbatch=0&exit_code=999');
		const badExitText = await badExit.text();
		expect(badExitText).toMatch(/Invalid exit_code value: 999|Parameters contain wrong values/i);
		expect(badExitText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);

		const negativeRuntime = await request.get(`/usage_stats.php?anon_user=${anon}&run_uuid=${uuid}&git_hash=pipinstall&has_sbatch=0&exit_code=0&runtime=-1`);
		expect(await negativeRuntime.text()).toMatch(/Invalid format for parameter: runtime/i);

		const badSbatch = await request.get(`/usage_stats.php?anon_user=${anon}&run_uuid=${uuid}&git_hash=pipinstall&has_sbatch=2&exit_code=0&runtime=1.0`);
		expect(await badSbatch.text()).toMatch(/Invalid format for parameter: has_sbatch/i);

		const longAnon = await request.get(`/usage_stats.php?anon_user=${anon}00&run_uuid=${uuid}&git_hash=pipinstall&has_sbatch=0&exit_code=0&runtime=1.0`);
		expect(await longAnon.text()).toMatch(/Invalid format for parameter: anon_user/i);
	});

	test('partition redirect is always a local GUI redirect and cannot become an open redirect', async ({ request }) => {
		for (const partition of ['//evil.example/path', 'https://evil.example/path', '/\\evil.example']) {
			const response = await request.get('/index.php?partition=' + encodeURIComponent(partition) + '&experiment_name=e2e_exp', { maxRedirects: 0 });
			expect([301, 302, 303, 307, 308]).toContain(response.status());
			const location = (await response.headers())['location'] || '';
			expect(location).toMatch(/^(?:\/)?gui\.php\?/);
			expect(location).not.toMatch(/^https?:\/\//i);
			expect(location).not.toMatch(/^\/\//);
		}

		const arrayPartition = await request.get('/index.php?partition[]=demo&experiment_name=e2e_exp', { maxRedirects: 0 });
		expect([301, 302, 303, 307, 308]).toContain(arrayPartition.status());
		expect((await arrayPartition.headers())['location'] || '').toMatch(/^(?:\/)?gui\.php\?/);
	});
});
