const { test, expect } = require('../fixtures');
const { gotoPage, exerciseControls } = require('../helpers');

test.describe('Test-mode JS API', () => {
	test('OMNOPT_E2E can find, overlay, fill, click and exercise controls', async ({ page }) => {
		await gotoPage(page, '/index.php');

		const api = await page.evaluate(() => ({
			version: window.OMNOPT_E2E && window.OMNOPT_E2E.version,
			hasClick: typeof window.OMNOPT_E2E?.click === 'function',
			hasFind: typeof window.OMNOPT_E2E?.findByText === 'function',
			hasFill: typeof window.OMNOPT_E2E?.fill === 'function',
			hasExercise: typeof window.OMNOPT_E2E?.exerciseControls === 'function'
		}));
		expect(api.version).toBe('1.0');
		expect(api.hasClick && api.hasFind && api.hasFill && api.hasExercise).toBe(true);

		const found = await page.evaluate(() => {
			const el = window.OMNOPT_E2E.findByText('OmniOpt2');
			if (!el) return null;
			window.OMNOPT_E2E.overlay(el, 'test');
			return {
				tag: el.tagName,
				label: document.getElementById('omnopt-e2e-cursor')?.getAttribute('data-label')
			};
		});
		expect(found).not.toBeNull();
		expect(found.label).toBe('test');

		await page.evaluate(() => window.OMNOPT_E2E.fill('#search', 'E2E Suche'));
		expect(await page.locator('#search').inputValue()).toBe('E2E Suche');

		await page.evaluate(() => window.OMNOPT_E2E.click('.cta-box'));
		const actions = await page.evaluate(() => window.__OMNOPT_E2E_ACTIONS.slice());
		expect(actions.length).toBeGreaterThanOrEqual(2);
		expect(actions.some((a) => a.type === 'click')).toBe(true);
		expect(actions.some((a) => a.type === 'fill')).toBe(true);
		expect(await page.locator('#omnopt-e2e-cursor').count()).toBe(1);
		expect(await page.locator('#omnopt-e2e-activity').count()).toBe(1);

		const stats = await exerciseControls(page, '#scads_bar');
		expect(stats.loaded).toBe(true);
		expect(stats.fields).toBeGreaterThan(0);
		expect(stats.clicked).toBe(stats.fields);
	});
});
