const { test, expect } = require('../fixtures');
const { meta, gotoPage, shareRunUrl, openShareRun } = require('../helpers');

test.describe('Security regressions', () => {
	test('malicious share content does not execute script', async ({ page }) => {
		await openShareRun(page, meta.fixture.xssUser, meta.fixture.xssExperiment, meta.fixture.xssRun);
		await page.waitForTimeout(500);
		const flags = await page.evaluate(() => ({
			xss: window.__omnioptXss,
			img: window.__omnioptImgXss,
			run: window.__omnioptRunXss,
			err: window.__omnioptErrXss,
			url: window.__omnioptUrlXss,
			svg: window.__omnioptSvgXss,
			debugFn: window.__omnioptFnXss,
			debugLine: window.__omnioptLineXss,
			debugTime: window.__omnioptTimeXss,
			debugMsg: window.__omnioptMsgXss,
			injected: document.querySelectorAll('img[onerror*="omniopt"], img[src="x"]').length
		}));
		for (const [key, value] of Object.entries(flags)) {
			expect(value, `Malicious payload executed/injected: ${key}`).toBeFalsy();
		}
		const sandboxed = await page.locator('#tab_flame_graph iframe').first().getAttribute('sandbox').catch(() => null);
		if (await page.locator('#tab_flame_graph iframe').count()) {
			expect(sandboxed).not.toBeNull();
		}
		const bodyHtml = await page.content();
		expect(bodyHtml).not.toContain('<script>window.__omnioptXss=1');
		expect(bodyHtml).not.toContain('<img src=x');
		expect(bodyHtml).toContain('\\u003C/script\\u003E');
	});

	test('debug log escapes stored HTML payloads', async ({ request }) => {
		const debug = await request.get(`/get_debug_log.php?user_id=${meta.fixture.xssUser}&experiment_name=${meta.fixture.xssExperiment}&run_nr=${meta.fixture.xssRun}`);
		expect(debug.ok()).toBeTruthy();
		const payload = await debug.json();
		expect(payload.data).not.toContain('<img src=x onerror=');
		expect(payload.data).toContain('&lt;img src=x onerror=');
	});

	test('get_svg rejects arbitrary files and serves only sandboxed profile_svg', async ({ request }) => {
		const bad = await request.get('/get_svg.php?file=shares/' + meta.fixture.user + '/' + meta.fixture.experiment + '/' + meta.fixture.run + '/results.csv');
		expect(bad.status()).toBe(404);
		const bad2 = await request.get('/get_svg.php?file=../../etc/passwd');
		expect(bad2.status()).toBe(404);
		const good = await request.get('/get_svg.php?file=shares/' + meta.fixture.xssUser + '/' + meta.fixture.xssExperiment + '/' + meta.fixture.xssRun + '/profile_svg');
		expect(good.ok()).toBeTruthy();
		const headers = await good.headers();
		expect(headers['content-security-policy']).toContain('sandbox');
		expect(headers['x-content-type-options']).toBe('nosniff');
	});

	test('upload endpoint rejects traversal in user/experiment and filenames', async ({ request }) => {
		const badUser = await request.post('/share_internal.php?user_id=..%2F..%2Fpwn&experiment_name=e2e', {
			multipart: {
				outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('hello') }
			}
		});
		expect(await badUser.text()).toMatch(/invalid user_id or experiment_name/i);

		const badFile = await request.post('/share_internal.php?user_id=e2e_user&experiment_name=e2e_rejected', {
			multipart: {
				outfile: { name: 'bad name.php', mimeType: 'text/plain', buffer: Buffer.from('<?php echo 1; ?>') }
			}
		});
		expect(await badFile.text()).toMatch(/invalid file name/i);
	});

	test('logs reject traversal filenames', async ({ request }) => {
		const bad = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=../../etc/passwd`);
		const payload = await bad.json();
		expect((payload.error || JSON.stringify(payload.data) || '')).toMatch(/Invalid filename|Invalid/);
	});

	test('private paths are blocked and security headers are present', async ({ request }) => {
		for (const path of [
			'/stats/usage_statistics.db',
			'/shares/e2e_user/e2e_exp/0/results.csv',
			'/tests/e2e/seed_e2e.php',
			'/tests.php',
			'/test_share_functions.php',
			'/tests_more.php',
			'/Dockerfile',
			'/_tutorials/help.php',
			'/conceptdrift_OLD/index.php',
			'/database.db',
		]) {
			const response = await request.get(path);
			expect(response.status(), `Path ${path} must be forbidden`).toBe(403);
		}
		const index = await request.get('/index.php');
		const headers = await index.headers();
		expect(headers['x-content-type-options']).toBe('nosniff');
		expect(headers['x-frame-options']).toBe('SAMEORIGIN');
		expect(headers['referrer-policy']).toBe('strict-origin-when-cross-origin');
	});

	test('search rejects excessively long regex patterns', async ({ request }) => {
		const response = await request.get('/search.php?regex=' + encodeURIComponent('a'.repeat(300)));
		const data = await response.json();
		expect(data.error || '').toMatch(/too long/i);
	});

	test('download endpoint validates share_path and serves plain text errors', async ({ request }) => {
		const response = await request.get('/download_share_all.php?share_path=' + encodeURIComponent('<script>alert(1)</script>'));
		const headers = await response.headers();
		expect(headers['content-type'] || '').toContain('text/plain');
		expect(await response.text()).toContain('Invalid share_path');
	});
});
