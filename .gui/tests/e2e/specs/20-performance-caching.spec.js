const { test, expect } = require('../fixtures');
const {
	meta,
	shareRunUrl
} = require('../helpers');

function uniqueExperiment(prefix) {
	return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();
}

test.describe('Performance and caching', () => {
	test('public pages respond within a generous latency budget', async ({ request }) => {
		const paths = [
			'/index.php',
			'/gui.php',
			'/tutorials.php?tutorial=basics',
			shareRunUrl(),
			'/search.php?regex=OmniOpt',
			'/auto_optimizer.php',
			'/usage_stats.php'
		];
		for (const path of paths) {
			const start = Date.now();
			const response = await request.get(path);
			const elapsed = Date.now() - start;
			expect(response.ok(), `Request failed: ${path}`).toBeTruthy();
			expect(elapsed, `${path} took ${elapsed}ms`).toBeLessThan(5000);
			await response.text();
		}

		const heavyStart = Date.now();
		const heavy = await request.get('/auto_optimizer_learning.php');
		const heavyElapsed = Date.now() - heavyStart;
		expect(heavy.ok()).toBeTruthy();
		expect(heavyElapsed, `auto_optimizer_learning.php took ${heavyElapsed}ms`).toBeLessThan(10000);
		await heavy.text();
	});

	test('API endpoints stay responsive and correct under repeated requests', async ({ request }) => {
		const start = Date.now();
		const requests = [];
		for (let i = 0; i < 5; i++) {
			requests.push(request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=outfile&raw=1`));
			requests.push(request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`));
			requests.push(request.get('/search.php?regex=OmniOpt'));
		}
		const responses = await Promise.all(requests);
		const elapsed = Date.now() - start;
		for (const response of responses) {
			expect(response.ok()).toBeTruthy();
		}
		expect(elapsed, `15 API requests took ${elapsed}ms`).toBeLessThan(8000);

		const overview = await responses[1].json();
		expect(overview.total).toBe(8);
	});

	test('static assets provide validators and support conditional requests', async ({ request }) => {
		const asset = await request.get('/manifest.webmanifest');
		expect(asset.ok()).toBeTruthy();
		const headers = await asset.headers();
		expect(headers['etag'] || headers['last-modified'] || '').toBeTruthy();

		if (headers['etag']) {
			const conditional = await request.get('/manifest.webmanifest', {
				headers: { 'If-None-Match': headers['etag'] }
			});
			expect([200, 304]).toContain(conditional.status());
			if (conditional.status() === 304) {
				expect((await conditional.body()).length).toBe(0);
			}
		}
	});

	test('large logs are served in bounded fast raw mode', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_perf_log');
		const marker = `PERF-LOG-${experiment}-`;
		const body = (marker + 'x'.repeat(1024)).repeat(300);
		const upload = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}`, {
			multipart: {
				outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from(body) }
			}
		});
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const start = Date.now();
		const response = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile`);
		const elapsed = Date.now() - start;
		expect(response.ok()).toBeTruthy();
		expect(elapsed, `Large log request took ${elapsed}ms`).toBeLessThan(5000);
		const payload = await response.json();
		expect(payload.data.mode).toBe('ansi');
		expect(payload.data.content.length).toBeGreaterThan(300000);
	});

	test('cached sensitive endpoints explicitly opt out of caching', async ({ request }) => {
		const sensitive = [
			`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=outfile&raw=1`,
			`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`,
			`/download_share_all.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`
		];
		for (const url of sensitive) {
			const response = await request.get(url);
			expect(response.ok()).toBeTruthy();
			expect((await response.headers())['cache-control'] || '').toMatch(/no-store/i);
		}
	});
});
