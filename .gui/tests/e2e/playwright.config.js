const { defineConfig } = require('@playwright/test');

module.exports = defineConfig({
	testDir: './specs',
	testMatch: '**/*.spec.js',
	timeout: 90 * 1000,
	expect: { timeout: 10 * 1000 },
	fullyParallel: false,
	workers: 1,
	retries: process.env.CI ? 1 : 0,
	globalSetup: require.resolve('./global-setup.js'),
	reporter: [
		['list'],
		['html', { outputFolder: process.env.E2E_HTML_REPORT || 'playwright-report', open: 'never' }],
		['json', { outputFile: process.env.E2E_JSON_REPORT || 'playwright-report.json' }]
	],
	outputDir: process.env.E2E_OUTPUT_DIR || 'playwright-artifacts',
	use: {
		baseURL: process.env.E2E_BASE_URL || 'http://127.0.0.1',
		headless: process.env.E2E_HEADED !== '1',
		launchOptions: process.env.E2E_CHROMIUM_EXECUTABLE ? { executablePath: process.env.E2E_CHROMIUM_EXECUTABLE } : {},
		viewport: { width: 1440, height: 1000 },
		ignoreHTTPSErrors: true,
		serviceWorkers: 'block',
		actionTimeout: 15000,
		navigationTimeout: 30000,
		trace: 'retain-on-failure',
		screenshot: 'only-on-failure',
		video: 'retain-on-failure'
	}
});
