const { test, expect } = require('../fixtures');
const { meta, gotoPage, shareRunUrl, openShareRun, assertNoPhpFailure } = require('../helpers');

test.describe('Share pages', () => {
	test('run page renders results, tabs and live state', async ({ page, request }) => {
		await openShareRun(page);
		const body = await page.locator('body').innerText();
		expect(body).toContain('RESULT');
		expect(body).toContain('train.py');
		expect(await page.locator('menu[role="tablist"] button').count()).toBeGreaterThan(0);

		const resultsTab = page.locator('button.share_nav_button[aria-controls="tab_results"]');
		if (await resultsTab.count()) {
			await resultsTab.first().click();
			await expect(page.locator('#tab_results')).toBeVisible();
		}

		const live = await request.get(shareRunUrl() + '&live_state=1');
		expect(live.ok()).toBeTruthy();
		const liveJson = await live.json();
		expect(Array.isArray(liveJson.tabs)).toBeTruthy();
		expect(liveJson.tabs.length).toBeGreaterThan(0);

		const overview = await request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`);
		expect(overview.ok()).toBeTruthy();
		const status = JSON.parse(await overview.text());
		expect(status.total).toBe(8);
		expect(status.succeeded).toBe(8);
	});

	test('logs, debug log, svg and export endpoints', async ({ request }) => {
		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=outfile&raw=1`);
		expect(log.ok()).toBeTruthy();
		const logData = await log.json();
		expect(logData.data.content).toContain('Run-Program');
		expect(logData.data.mode).toBe('ansi');

		const debug = await request.get(`/get_debug_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`);
		expect(debug.ok()).toBeTruthy();
		const debugData = await debug.json();
		expect(debugData.data).toContain('e2e debug message');

		const svg = await request.get(`/get_svg.php?file=shares/${meta.fixture.user}/${meta.fixture.experiment}/${meta.fixture.run}/profile_svg`);
		expect(svg.ok()).toBeTruthy();
		expect((await svg.headers())['content-type'] || '').toContain('image/svg+xml');
		expect((await svg.headers())['x-content-type-options'] || '').toBe('nosniff');
		expect((await svg.headers())['content-security-policy'] || '').toContain('sandbox');
		expect(await svg.text()).toContain('<svg');

		const exportPage = await request.get(shareRunUrl() + '&export_and_exit=1');
		expect(exportPage.ok()).toBeTruthy();
		expect(await exportPage.text()).toContain('<!DOCTYPE html>');
	});

	test('overview lists seeded user and run', async ({ page }) => {
		await gotoPage(page, '/share.php');
		const text = await page.locator('body').innerText();
		expect(text).toContain('e2e_user');

		await gotoPage(page, `/share.php?show_overview=1&user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}`);
		const tree = await page.locator('body').innerText();
		expect(tree).toContain('e2e_user');
		expect(tree).toContain('e2e_exp');
	});

	test('password protected share rejects wrong and accepts right password', async ({ page }) => {
		const url = shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun);
		await page.goto(url, { waitUntil: 'domcontentloaded' });
		await expect(page.locator('#passwordForm')).toBeVisible();

		await page.locator('#password').fill('wrong-password');
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.locator('#passwordForm button[type="submit"]').click()
		]);
		await expect(page.locator('body')).toContainText('password you entered was wrong');

		await page.locator('#password').fill(meta.fixture.password);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.locator('#passwordForm button[type="submit"]').click()
		]);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });
		await assertNoPhpFailure(page);
		expect(await page.locator('button.share_nav_button').count()).toBeGreaterThan(0);
		expect(await page.locator('body').innerText()).toContain('e2e_protected');
	});
});
