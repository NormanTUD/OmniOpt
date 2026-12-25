const fs = require('fs');
const path = require('path');
const { expect } = require('@playwright/test');

function readGenerated(name) {
	return JSON.parse(fs.readFileSync(path.join(__dirname, 'generated', name), 'utf8'));
}

const meta = readGenerated('meta.json');

const PUBLIC_PATHS = [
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
	'/usage_stats.php',
	'/exit_code_table.php',
	'/power_on_self_test.php',
	'/offline.html'
];

async function assertNoPhpFailure(page, response) {
	if (response) {
		expect(response.status(), `HTTP status for ${page.url()}`).toBeLessThan(500);
	}
	const body = await page.locator('body').innerText().catch(() => '');
	expect(body, `PHP fatal error on ${page.url()}`).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Call to undefined function|Warning: |Notice: /);
}

async function gotoPage(page, url) {
	const response = await page.goto(url, { waitUntil: 'domcontentloaded' });
	await assertNoPhpFailure(page, response);
	return response;
}

function shareRunUrl(user = meta.fixture.user, experiment = meta.fixture.experiment, run = meta.fixture.run, extra = '') {
	const base = `/share.php?user_id=${encodeURIComponent(user)}&experiment_name=${encodeURIComponent(experiment)}&run_nr=${encodeURIComponent(run)}`;
	return extra ? base + '&' + extra : base;
}

async function openShareRun(page, user = meta.fixture.user, experiment = meta.fixture.experiment, run = meta.fixture.run, extra = '') {
	const response = await gotoPage(page, shareRunUrl(user, experiment, run, extra));
	await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });
	return response;
}

async function exerciseControls(page, rootSelector = '#mainContent') {
	return page.evaluate((selector) => {
		if (!window.OMNIOPT_E2E) return { loaded: false, fields: 0, clicked: 0 };
		const result = window.OMNIOPT_E2E.exerciseControls(selector);
		return { loaded: true, ...result };
	}, rootSelector);
}

module.exports = {
	meta,
	PUBLIC_PATHS,
	assertNoPhpFailure,
	gotoPage,
	shareRunUrl,
	openShareRun,
	exerciseControls
};
