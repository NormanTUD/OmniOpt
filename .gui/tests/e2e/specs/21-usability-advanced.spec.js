const { test, expect } = require('../fixtures');
const { meta, gotoPage, shareRunUrl } = require('../helpers');

test.describe('Extended usability', () => {
	test('dark mode toggle updates the page and exposes its state', async ({ page }) => {
		await gotoPage(page, '/index.php');
		const toggle = page.locator('#themeSelect');
		const themeControl = page.locator('.header-theme-toggle .slider');
		await expect(themeControl).toBeVisible();
		await expect(page.locator('.mode-text')).toBeVisible();
		if (await toggle.isChecked()) {
			await themeControl.click();
			await expect(toggle).not.toBeChecked();
		}
		await expect(page.locator('.mode-text')).toContainText(/Light-Mode/i);

		await themeControl.click();
		await expect(toggle).toBeChecked();
		await expect(page.locator('.mode-text')).toContainText(/Dark-Mode/i);
		expect(await page.evaluate(() => document.documentElement.style.filter || '')).toContain('invert');

		await themeControl.click();
		await expect(toggle).not.toBeChecked();
		await expect(page.locator('.mode-text')).toContainText(/Light-Mode/i);
		expect(await page.evaluate(() => document.documentElement.style.filter || '')).toBe('');
	});

	test('keyboard search works and Escape returns to the page content', async ({ page }) => {
		await gotoPage(page, '/index.php');
		const search = page.locator('#search');
		await search.focus();
		await page.keyboard.type('OmniOpt');
		await expect(page.locator('#searchResults')).toBeVisible({ timeout: 15000 });
		await expect(page.locator('#searchResults')).toContainText('OmniOpt', { timeout: 15000 });
		await expect(page.locator('#spinner-overlay')).toHaveCount(0, { timeout: 15000 });

		await page.keyboard.press('Escape');
		await expect(search).toHaveValue('');
		await expect(page.locator('#mainContent')).toBeVisible({ timeout: 15000 });
		await expect(page.locator('#searchResults')).toBeHidden();
	});

	test('404 page is helpful and exposes navigation and search', async ({ page }) => {
		const response = await page.goto('/definitely-not-found-for-usability', { waitUntil: 'domcontentloaded' });
		expect(response.status()).toBe(404);
		const body = page.locator('body');
		await expect(body).toContainText(/Error: Not found/i);
		await expect(page.locator('#scads_bar')).toBeVisible();
		await expect(page.locator('#search')).toBeVisible();
		expect(await page.locator('#scads_bar a').count()).toBeGreaterThan(0);
	});

	test('share overview tree and sort control are usable', async ({ page }) => {
		await gotoPage(page, '/share.php?show_overview=1');
		await expect(page.locator('ul.tree-view')).toBeVisible();
		const treeLinks = page.locator('ul.tree-view a');
		expect(await treeLinks.count()).toBeGreaterThan(0);
		expect(await page.locator('ul.tree-view a[href*="experiment_name=e2e_exp"]').count()).toBeGreaterThan(0);

		await gotoPage(page, '/share.php');
		const sortForm = page.locator('#sortForm');
		await expect(sortForm).toBeVisible();
		const options = sortForm.locator('select[name="sort"] option');
		expect(await options.count()).toBe(4);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			sortForm.locator('select[name="sort"]').selectOption('nr_asc')
		]);
		expect(new URL(page.url()).searchParams.get('sort')).toBe('nr_asc');
		expect(await page.locator('#sortForm select[name="sort"]').inputValue()).toBe('nr_asc');
	});

	test('share export tab provides a usable export action without errors', async ({ page }) => {
		await gotoPage(page, shareRunUrl() + '&export=1');
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });
		const exportTab = page.locator('button.share_nav_button[aria-controls="tab_export"]');
		await expect(exportTab).toBeVisible();
		await exportTab.click();
		await expect(page.locator('#tab_export')).toBeVisible();
		const exportButton = page.locator('#tab_export button').first();
		await expect(exportButton).toBeVisible();
		await expect(exportButton).toBeEnabled();
	});

	test('protected password page stays usable with keyboard submit', async ({ page }) => {
		await page.goto(shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun), { waitUntil: 'domcontentloaded' });
		await expect(page.locator('#passwordForm')).toBeVisible();
		await page.locator('#password').fill(meta.fixture.password);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.keyboard.press('Enter')
		]);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });
		await expect(page.locator('#share_live_update_enabled')).toBeVisible();
	});
});
