const { test, expect } = require('../fixtures');
const { meta, shareRunUrl } = require('../helpers');

test.describe('Extended performance checks', () => {
	test('browser navigation timing stays within a generous budget', async ({ page }) => {
		for (const path of ['/index.php', '/tutorials.php?tutorial=basics', '/gui.php', shareRunUrl()]) {
			const start = Date.now();
			await page.goto(path, { waitUntil: 'load', timeout: 30000 });
			const elapsed = Date.now() - start;
			expect(elapsed, `${path} navigation took ${elapsed}ms`).toBeLessThan(12000);
			const timing = await page.evaluate(() => {
				const nav = performance.getEntriesByType('navigation')[0];
				return nav ? { dcl: nav.domContentLoadedEventEnd, load: nav.loadEventEnd } : null;
			});
			if (timing) {
				expect(timing.dcl, `DOMContentLoaded too slow for ${path}`).toBeLessThan(10000);
				expect(timing.load, `load event too slow for ${path}`).toBeLessThan(12000);
			}
		}
	});

	test('search caps results and answers quickly for a broad pattern', async ({ request }) => {
		const start = Date.now();
		const response = await request.get('/search.php?regex=.');
		const elapsed = Date.now() - start;
		expect(response.ok()).toBeTruthy();
		expect(elapsed, `Broad search took ${elapsed}ms`).toBeLessThan(5000);
		const data = await response.json();
		expect(data.error).toBeUndefined();
		const total = Object.values(data).reduce((sum, entries) => sum + (Array.isArray(entries) ? entries.length : 0), 0);
		expect(total).toBeGreaterThan(0);
		expect(total).toBeLessThanOrEqual(600);
	});

	test('large static assets are compressed and delivered quickly', async ({ request }) => {
		const start = Date.now();
		const response = await request.get('/libs/jquery-3.7.1.js');
		const elapsed = Date.now() - start;
		expect(response.ok()).toBeTruthy();
		expect(elapsed, `Static asset took ${elapsed}ms`).toBeLessThan(3000);
		const headers = await response.headers();
		expect(headers['content-type'] || '').toContain('javascript');
		expect(headers['content-encoding'] || '').toMatch(/gzip|deflate|br/i);
		const body = await response.text();
		expect(body.length).toBeGreaterThan(100000);
	});

	test('repeated small API calls remain fast and deterministic', async ({ request }) => {
		const urls = [
			`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`,
			`/get_debug_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`,
			`/get_svg.php?file=shares/${meta.fixture.user}/${meta.fixture.experiment}/${meta.fixture.run}/profile_svg`,
			'/auto_optimizer_live.php'
		];
		const start = Date.now();
		for (let i = 0; i < 3; i++) {
			for (const url of urls) {
				const response = await request.get(url);
				expect(response.ok(), `Request failed: ${url}`).toBeTruthy();
				await response.text();
			}
		}
		const elapsed = Date.now() - start;
		expect(elapsed, `12 small API requests took ${elapsed}ms`).toBeLessThan(8000);
	});

	test('download endpoint streams seeded archive quickly with correct metadata', async ({ request }) => {
		const start = Date.now();
		const response = await request.get(`/download_share_all.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`);
		const elapsed = Date.now() - start;
		expect(response.ok()).toBeTruthy();
		const headers = await response.headers();
		expect(headers['content-type'] || '').toContain('application/zip');
		expect(Number(headers['content-length'] || 0)).toBeGreaterThan(0);
		const body = await response.body();
		expect(body.length).toBeGreaterThan(100);
		expect(elapsed, `Download took ${elapsed}ms`).toBeLessThan(3000);
	});
});
