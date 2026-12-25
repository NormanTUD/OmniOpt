const { chromium } = require('@playwright/test');
const fs = require('fs');
const path = require('path');

module.exports = async function globalSetup() {
	const baseURL = process.env.E2E_BASE_URL || 'http://127.0.0.1';
	const launchOptions = process.env.E2E_CHROMIUM_EXECUTABLE ? { executablePath: process.env.E2E_CHROMIUM_EXECUTABLE } : {};
	const browser = await chromium.launch({ headless: process.env.E2E_HEADED !== '1', ...launchOptions });
	const context = await browser.newContext({ baseURL, viewport: { width: 1440, height: 1000 } });
	const page = await context.newPage();
	const response = await page.goto('/index.php', { waitUntil: 'domcontentloaded' });
	const status = response ? response.status() : 0;
	const text = await page.locator('body').innerText().catch(() => '');
	await browser.close();
	if (status >= 500 || /Fatal error|Parse error|Uncaught (TypeError|Error)/.test(text)) {
		throw new Error('E2E global setup: application is not reachable/healthy. HTTP ' + status + ' ' + text.slice(0, 500));
	}
	const dir = path.join(__dirname, 'generated');
	fs.mkdirSync(dir, { recursive: true });
};
