const { test, expect } = require('../fixtures');
const {
	meta,
	gotoPage,
	shareRunUrl,
	openShareRun,
	assertNoPhpFailure
} = require('../helpers');

test.describe('Usability and accessibility', () => {
	test('public pages expose usable document structure and responsive metadata', async ({ page }) => {
		const pages = [
			'/index.php',
			'/gui.php',
			'/tutorials.php',
			'/share.php',
			'/auto_optimizer.php',
			'/auto_optimizer_learning.php',
			'/usage_stats.php'
		];
		for (const path of pages) {
			await gotoPage(page, path);
			const state = await page.evaluate(() => ({
				lang: document.documentElement.getAttribute('lang'),
				title: document.title,
				viewport: !!document.querySelector('meta[name="viewport"]'),
				text: (document.body && document.body.innerText || '').trim().length
			}));
			expect(state.lang, `Missing lang on ${path}`).toBe('en');
			expect(state.title, `Missing title on ${path}`).toContain('OmniOpt');
			expect(state.viewport, `Missing viewport meta on ${path}`).toBe(true);
			expect(state.text, `Empty page body on ${path}`).toBeGreaterThan(20);
		}
	});

	test('header navigation and live search are usable and clearable', async ({ page }) => {
		await gotoPage(page, '/index.php');
		const navLinks = page.locator('#scads_bar a');
		expect(await navLinks.count()).toBeGreaterThan(0);
		await expect(page.locator('#search')).toBeVisible();
		await expect(page.locator('#search')).toHaveAttribute('placeholder', 'Search...');

		await page.locator('#search').fill('OmniOpt');
		await page.evaluate(() => window.start_search());
		await expect(page.locator('#searchResults')).toBeVisible({ timeout: 15000 });
		await expect(page.locator('#searchResults')).toContainText('OmniOpt', { timeout: 15000 });
		await expect(page.locator('#spinner-overlay')).toHaveCount(0, { timeout: 15000 });
		await expect(page.locator('#del_search_button')).toBeVisible();

		await page.locator('#del_search_button').click();
		await expect(page.locator('#search')).toHaveValue('');
		await expect(page.locator('#mainContent')).toBeVisible({ timeout: 15000 });
		await expect(page.locator('#searchResults')).toBeHidden();

		const guiLink = page.locator('#scads_bar a[href$="gui"]').first();
		if (await guiLink.count()) {
			await guiLink.click();
			await page.waitForLoadState('domcontentloaded');
			expect(new URL(page.url()).pathname).toMatch(/\/gui(?:\.php)?$/);
			await expect(page.locator('#site')).toBeVisible({ timeout: 30000 });
		}
	});

	test('GUI shows clear validation feedback and enables parameter removal only when useful', async ({ page }) => {
		await gotoPage(page, '/gui.php');
		await page.waitForSelector('#site', { state: 'visible', timeout: 30000 });

		const firstRemove = page.locator('.parameterRow').first().locator('.remove_parameter');
		await expect(firstRemove).toBeDisabled();

		const runProgram = page.locator('#run_program');
		await runProgram.fill('');
		await runProgram.dispatchEvent('input');
		await runProgram.dispatchEvent('change');
		await expect(runProgram).toHaveClass(/field_missing/);
		await expect(page.locator('#warnings')).toBeVisible();
		await expect(page.locator('#warnings')).toContainText(/Run program|Errors:/i);

		const row = page.locator('.parameterRow').first();
		await row.locator('.parameterName').fill('x');
		await row.locator('.optionSelect').selectOption('range');
		await row.locator('.minValue').fill('0');
		await row.locator('.maxValue').fill('10');
		await row.locator('.maxValue').dispatchEvent('change');

		await page.locator('#experiment_name').fill('e2e_usability');
		await page.locator('#experiment_name').dispatchEvent('change');
		await runProgram.fill('echo RESULT: %(x)');
		await runProgram.dispatchEvent('change');
		await page.waitForTimeout(500);

		await expect(runProgram).not.toHaveClass(/field_missing/);
		const command = await page.locator('#command_element').textContent();
		expect(command).toContain('--experiment_name=e2e_usability');
		expect(command).toContain('--parameter');
		await expect(page.locator('#copytoclipboardbutton_main')).toBeVisible();
		await expect(page.locator('#copytoclipboardbutton_main')).toBeEnabled();

		await page.locator('#config_table #main_add_row_button').click();
		await expect(page.locator('.parameterRow')).toHaveCount(2);
		await expect(page.locator('.parameterRow').first().locator('.remove_parameter')).toBeEnabled();
	});

	test('share tabs, panels and live toggle are usable', async ({ page }) => {
		await openShareRun(page);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });

		const liveToggle = page.locator('#share_live_update_enabled');
		await expect(liveToggle).toBeVisible();
		await expect(liveToggle).toBeChecked();

		const tabs = page.locator('menu[role="tablist"][aria-label="OmniOpt2-Run"] > button.share_nav_button');
		const count = await tabs.count();
		expect(count).toBeGreaterThan(1);
		for (let i = 0; i < Math.min(count, 3); i++) {
			const tab = tabs.nth(i);
			const panelId = await tab.getAttribute('aria-controls');
			expect(panelId).toBeTruthy();
			await tab.click();
			await expect(tab).toHaveAttribute('aria-selected', 'true');
			await expect(page.locator(`[id="${panelId}"]`)).toBeVisible();
		}
	});

	test('password form is focused, required and clearly reports wrong credentials', async ({ page }) => {
		const url = shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun);
		await page.goto(url, { waitUntil: 'domcontentloaded' });
		const form = page.locator('#passwordForm');
		await expect(form).toBeVisible();
		const password = page.locator('#password');
		await expect(password).toBeVisible();
		await expect(password).toHaveAttribute('required', '');
		expect(await page.evaluate(() => document.activeElement && document.activeElement.id)).toBe('password');

		await password.fill('wrong-usability-password');
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			form.locator('button[type="submit"]').click()
		]);
		await expect(page.locator('body')).toContainText('password you entered was wrong');
		await expect(page.locator('#passwordForm')).toBeVisible();
		await expect(page.locator('#main_window')).toHaveCount(0);

		await page.locator('#password').fill(meta.fixture.password);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.locator('#passwordForm button[type="submit"]').click()
		]);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });
		await assertNoPhpFailure(page);
	});

	test('mobile viewport keeps core navigation and content usable', async ({ page }) => {
		await page.setViewportSize({ width: 390, height: 844 });
		for (const path of ['/index.php', '/tutorials.php']) {
			await gotoPage(page, path);
			await expect(page.locator('#search')).toBeVisible();
			await expect(page.locator('#mainContent')).toBeVisible();
			await expect(page.locator('body')).not.toContainText('Fatal error');
		}
	});
});
