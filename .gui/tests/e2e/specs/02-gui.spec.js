const { test, expect } = require('../fixtures');
const { gotoPage, assertNoPhpFailure } = require('../helpers');

test.describe('GUI', () => {
	test('renders config table and generates a run command', async ({ page }) => {
		await gotoPage(page, '/gui.php');
		await page.waitForSelector('#site', { state: 'visible', timeout: 30000 });
		expect(await page.locator('#config_table tbody tr').count()).toBeGreaterThan(3);

		const row = page.locator('.parameterRow').first();
		await row.locator('.parameterName').fill('x');
		await row.locator('.minValue').fill('0');
		await row.locator('.maxValue').fill('10');
		await row.locator('.maxValue').dispatchEvent('change');

		const experiment = page.locator('#experiment_name');
		await experiment.fill('e2e_exp');
		await experiment.dispatchEvent('change');

		const runProgram = page.locator('#run_program');
		await runProgram.fill('echo RESULT: %(x)');
		await runProgram.dispatchEvent('change');

		const maxEval = page.locator('#max_eval');
		await maxEval.fill('12');
		await maxEval.dispatchEvent('change');

		await page.waitForTimeout(500);
		const command = await page.locator('#command_element').textContent();
		expect(command).toContain('--experiment_name=e2e_exp');
		expect(command).toContain('--max_eval=12');
		expect(command).toContain('--run_program=');
	});

	test('adds and validates a parameter row', async ({ page }) => {
		await gotoPage(page, '/gui.php');
		await page.waitForSelector('#site', { state: 'visible', timeout: 30000 });
		await expect(page.locator('.parameterRow')).toHaveCount(1);

		await page.locator('#config_table #main_add_row_button').click();
		await expect(page.locator('.parameterRow')).toHaveCount(2);

		const row = page.locator('.parameterRow').last();
		await row.locator('.parameterName').fill('x');
		await row.locator('.optionSelect').selectOption('range');
		await row.locator('.minValue').fill('1');
		await row.locator('.maxValue').fill('5');
		await row.locator('.maxValue').dispatchEvent('change');

		await page.locator('.parameterRow').first().locator('.remove_parameter').click();
		await expect(page.locator('.parameterRow')).toHaveCount(1);

		await page.locator('#experiment_name').fill('e2e_exp');
		await page.locator('#experiment_name').dispatchEvent('change');
		await page.locator('#run_program').fill('echo RESULT: %(x)');
		await page.locator('#run_program').dispatchEvent('change');
		await page.waitForTimeout(500);

		const command = await page.locator('#command_element').textContent();
		expect(command).toContain('--parameter');
		expect(command).toContain('x range');
	});

	test('meta-job wrapper toggles and builds a preview', async ({ page }) => {
		await gotoPage(page, '/gui.php');
		await page.waitForSelector('#site', { state: 'visible', timeout: 30000 });
		await expect(page.locator('#meta_job_outer')).toBeHidden();
		await page.locator('#meta_job_toggle_button').click();
		await expect(page.locator('#meta_job_outer')).toBeVisible();
		await expect(page.locator('#meta_job_state')).toContainText('Outer meta-job');
		const preview = await page.locator('#meta_job_preview').textContent();
		expect((preview || '').trim().length).toBeGreaterThan(0);
	});

	test('show additional parameters reveals hidden controls', async ({ page }) => {
		await gotoPage(page, '/gui.php');
		await page.waitForSelector('#site', { state: 'visible', timeout: 30000 });
		await page.locator('button.add_parameter', { hasText: 'Show additional parameters' }).click();
		await expect(page.locator('#hidden_config_table')).toBeVisible();
		const response = await page.reload({ waitUntil: 'domcontentloaded' });
		await assertNoPhpFailure(page, response);
	});
});
