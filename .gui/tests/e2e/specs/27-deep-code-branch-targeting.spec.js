const { test, expect } = require('../fixtures');
const { meta, shareRunUrl } = require('../helpers');

const NO_PHP_ERROR = /Fatal error|Parse error|Uncaught \(|Warning: |Notice: /;

test.describe('Deep code-branch targeting', () => {
	test('ui_url renders safe links but never javascript URLs', async ({ request }) => {
		const good = await request.get(shareRunUrl());
		expect(good.ok()).toBeTruthy();
		const goodText = await good.text();
		expect(goodText).toContain('https://example.org/gui.php?experiment_name=e2e_exp');
		expect(goodText).toContain('rel="noopener noreferrer"');

		const evil = await request.get(shareRunUrl(meta.fixture.user, 'e2e_evil_ui', '0'));
		expect(evil.ok()).toBeTruthy();
		const evilText = await evil.text();
		expect(evilText).not.toContain('href="javascript:window.__uiXss=1"');
		expect(evilText).not.toContain('javascript:window.__uiXss=1');
		expect(evilText).not.toMatch(NO_PHP_ERROR);
	});

	test('auto optimizer resolves OO_Info parameter columns', async ({ request }) => {
		const response = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_ooinfo/0'));
		expect(response.ok()).toBeTruthy();
		const data = await response.json();
		expect(data.ok).toBe(true);
		const param = data.columns.find((column) => column.key === 'OO_Info_learning_rate');
		expect(param).toBeTruthy();
		expect(param.label).toBe('learning_rate');
		expect(param.kind).toBe('parameter');
		const result = data.columns.find((column) => column.kind === 'result');
		expect(result.key).toBe('RESULT');
		expect(data.best_value).toBeCloseTo(1.0, 5);
	});

	test('auto optimizer falls back to <folder>/0/results.csv', async ({ request }) => {
		const response = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_parent'));
		expect(response.ok()).toBeTruthy();
		const data = await response.json();
		expect(data.ok).toBe(true);
		expect(data.run_folder).toBe('shares/e2e_user/e2e_parent');
		expect(data.row_count).toBe(1);
		expect(data.best_value).toBeCloseTo(4.0, 5);
	});

	test('auto optimizer truncates results at 1000 rows', async ({ request }) => {
		const response = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_bigmeta/0'));
		expect(response.ok()).toBeTruthy();
		const data = await response.json();
		expect(data.ok).toBe(true);
		expect(data.row_count).toBe(1000);
		expect(data.truncated).toBe(true);
		expect(data.rows.length).toBe(1000);
	});

	test('usage statistics separates test, developer and regular data', async ({ request }) => {
		const testAnon = 'affed00faffed00faffed00faffed00f';
		const uuid = '55555555-5555-5555-5555-555555555555';
		const insert = await request.get(`/usage_stats.php?anon_user=${testAnon}&has_sbatch=0&run_uuid=${uuid}&git_hash=pipinstall&exit_code=0&runtime=2.5`);
		expect(await insert.text()).not.toMatch(NO_PHP_ERROR);

		const testData = await (await request.get('/get_usage_stat.php?element_id=test')).json();
		expect(testData.runtimes.some((value) => Number(value) === 2.5)).toBe(true);
		const developerData = await (await request.get('/get_usage_stat.php?element_id=developer')).json();
		expect(developerData.runtimes.some((value) => Number(value) === 2.5)).toBe(false);
		const regularData = await (await request.get('/get_usage_stat.php?element_id=default')).json();
		expect(regularData.runtimes.some((value) => Number(value) === 2.5)).toBe(false);
	});

	test('get_log sanitizer strips dangerous CSS and script-capable attributes', async ({ request }) => {
		const experiment = `e2e_css_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();
		const payload = '<span style="position:fixed;color:red;background:url(javascript:alert(1))">styled</span><img src="data:image/png;base64,AAAA" onerror="window.__cssXss=1">';
		const upload = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}`, {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from(payload) } }
		});
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile`);
		const data = await log.json();
		expect(data.data.mode).toBe('html');
		const html = data.data.content;
		expect(html).not.toMatch(/style\s*=\s*["'][^"']*position\s*:\s*fixed/i);
		expect(html).not.toMatch(/onerror\s*=\s*["']/i);
		expect(html).not.toMatch(/<(?:script|iframe|svg|a|div)\b/i);
		expect(html).not.toMatch(/(?:href|src|url)\s*[=(]\s*["']?javascript:/i);
	});

	test('auto optimizer learning experiment filter hides and restores rows', async ({ page }) => {
		await page.goto('/auto_optimizer_learning.php', { waitUntil: 'domcontentloaded' });
		const filter = page.locator('#ao_l_experiment_filter');
		await expect(filter).toBeVisible();
		const rows = page.locator('.ao_l_experiment_row');
		const count = await rows.count();
		expect(count).toBeGreaterThan(0);
		await filter.fill('zzzz-no-such-experiment');
		await expect(page.locator('.ao_l_experiment_row:not(.is-hidden)')).toHaveCount(0);
		await filter.fill('');
		await expect(page.locator('.ao_l_experiment_row:not(.is-hidden)')).toHaveCount(count);
	});

	test('search matching a user id lists shares with safe breadcrumbs', async ({ request }) => {
		const response = await request.get('/search.php?regex=e2e_user');
		expect(response.ok()).toBeTruthy();
		const data = await response.json();
		expect(Array.isArray(data.Shares)).toBeTruthy();
		expect(data.Shares.length).toBeGreaterThan(0);
		const first = data.Shares[0];
		expect(first.link).toContain('user_id=e2e_user');
		expect(first.content).toContain('class="search_share_path"');
	});

	test('exit code table reports unknown gaps in 0-255 range', async ({ request }) => {
		const t = await (await request.get('/exit_code_table.php?exit_code=16')).text();
		expect(t).toContain('Unknown exit code: 16');
		expect(t).not.toMatch(NO_PHP_ERROR);
	});

	test('index redirect handles empty partition and array parameters safely', async ({ request }) => {
		const empty = await request.get('/index.php?partition=', { maxRedirects: 0 });
		expect([301, 302, 303, 307, 308]).toContain(empty.status());
		const emptyLoc = (await empty.headers())['location'] || '';
		expect(emptyLoc).toMatch(/^(?:\/)?gui\.php\?/);

		const arrayRedir = await request.get('/index.php?partition[]=a&partition[]=b', { maxRedirects: 0 });
		expect([301, 302, 303, 307, 308]).toContain(arrayRedir.status());
		const arrayLoc = (await arrayRedir.headers())['location'] || '';
		expect(arrayLoc).toMatch(/^(?:\/)?gui\.php\?/);
		expect(arrayLoc).not.toMatch(/^https?:\/\//i);
	});
});
