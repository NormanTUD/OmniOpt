const { test, expect } = require('../fixtures');
const { PUBLIC_PATHS, assertNoPhpFailure, gotoPage } = require('../helpers');

const TEST_MODE_PATHS = new Set([
	'/index.php',
	'/index',
	'/gui.php',
	'/gui',
	'/tutorials.php',
	'/tutorials?tutorial=basics',
	'/share.php',
	'/share',
	'/auto_optimizer.php',
	'/auto_optimizer',
	'/auto_optimizer_learning.php',
	'/usage_stats.php'
]);

test.describe('Public pages', () => {
	for (const path of PUBLIC_PATHS) {
		test(`loads without PHP errors: ${path}`, async ({ page }) => {
			const response = await gotoPage(page, path);
			expect(response.ok() || response.status() === 404).toBeTruthy();
			const body = await page.locator('body').innerText().catch(() => '');
			expect(body, `No PHP failure on ${path}`).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Call to undefined function/);
			if (TEST_MODE_PATHS.has(path)) {
				const loaded = await page.evaluate(() => !!window.OMNIOPT_E2E);
				expect(loaded, `E2E test-mode JS on ${path}`).toBe(true);
			}
		});
	}

	test('manifest and offline page are served', async ({ request }) => {
		const manifest = await request.get('/manifest.webmanifest');
		expect(manifest.ok()).toBeTruthy();
		expect(await manifest.text()).toContain('OmniOpt2');
		const offline = await request.get('/offline.html');
		expect(offline.ok()).toBeTruthy();
		expect(await offline.text()).toContain('<html');
	});

	test('search endpoint responds with JSON', async ({ request }) => {
		const response = await request.get('/search.php?regex=OmniOpt');
		expect(response.ok()).toBeTruthy();
		expect((await response.headers())['content-type'] || '').toContain('application/json');
		const data = await response.json();
		expect(data).toBeTruthy();
	});
});
