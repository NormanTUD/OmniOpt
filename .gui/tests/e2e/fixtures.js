const base = require('@playwright/test');
const fs = require('fs');
const path = require('path');

const test = base.test.extend({
	_jsCoverage: [async ({ page }, use, testInfo) => {
		const enabled = process.env.E2E_JS_COVERAGE !== '0';
		if (enabled) {
			await page.coverage.startJSCoverage({ resetOnNavigation: false, reportAnonymousScripts: false });
		}
		await use();
		if (enabled) {
			try {
				const entries = await page.coverage.stopJSCoverage();
				const dir = process.env.E2E_JS_COVERAGE_DIR || path.join(__dirname, 'e2e-js-coverage');
				fs.mkdirSync(dir, { recursive: true });
				const safe = String(testInfo.title).replace(/[^A-Za-z0-9_.-]+/g, '_').slice(0, 80);
				fs.writeFileSync(path.join(dir, `${process.pid}_${safe}_${Math.random().toString(36).slice(2, 8)}.json`), JSON.stringify({
					title: testInfo.title,
					file: testInfo.file,
					status: testInfo.status,
					entries: entries.map((e) => ({ url: e.url, source: e.source, functions: e.functions }))
				}));
			} catch (e) {
			}
		}
	}, { auto: true }]
});

module.exports = { test, expect: base.expect };
