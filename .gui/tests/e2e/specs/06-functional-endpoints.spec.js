const { test, expect } = require('../fixtures');
const {
	meta,
	gotoPage,
	shareRunUrl,
	assertNoPhpFailure,
	buildZip,
	sha256Hex
} = require('../helpers');

function uniqueExperiment(prefix) {
	return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();
}

function manifestEntry(name, content, overrides = {}) {
	const data = Buffer.isBuffer(content) ? content : Buffer.from(String(content), 'utf8');
	return {
		archive_path: overrides.archive_path ?? name,
		name: overrides.name ?? name,
		size: overrides.size ?? data.length,
		sha256: overrides.sha256 ?? sha256Hex(data),
		data
	};
}

async function postManifest(request, manifest, bundle) {
	const multipart = {
		manifest: {
			name: 'manifest',
			mimeType: 'application/json',
			buffer: Buffer.from(typeof manifest === 'string' ? manifest : JSON.stringify(manifest))
		}
	};
	if (bundle) {
		multipart.bundle = {
			name: 'bundle.zip',
			mimeType: 'application/zip',
			buffer: bundle
		};
	}
	return request.post('/share_internal.php', { multipart });
}

test.describe('Functional endpoints', () => {
	test('share live version and filtered tabs work for the seeded run', async ({ request }) => {
		const liveVersion = await request.get(shareRunUrl() + '&live_version=1');
		expect(liveVersion.ok()).toBeTruthy();
		const version = await liveVersion.json();
		expect(typeof version.version).toBe('string');
		expect(version.version.length).toBeGreaterThan(0);

		const filtered = await request.get(shareRunUrl() + '&filter_tabs_regex=Flame');
		expect(filtered.ok()).toBeTruthy();
		const html = await filtered.text();
		expect(html).not.toContain('tab_flame_graph');
		expect(html).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)/);
	});

	test('auto optimizer APIs expose the seeded meta-run and validate requests', async ({ request }) => {
		const live = await request.get('/auto_optimizer_live.php');
		expect(live.ok()).toBeTruthy();
		expect((await live.headers())['content-type'] || '').toContain('application/json');
		const liveData = await live.json();
		expect(liveData.version).toBe(1);
		expect(liveData.meta_runs[0].meta_run_name).toBe('e2e_meta');

		const results = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_exp/0'));
		expect(results.ok()).toBeTruthy();
		const payload = await results.json();
		expect(payload.ok).toBe(true);
		expect(payload.case_id).toBe('e2e_case');
		expect(payload.row_count).toBe(8);
		expect(payload.best_value).toBeCloseTo(6.5, 5);
		expect(payload.columns.some((column) => column.kind === 'result')).toBe(true);

		const unknown = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_exp/../../etc/passwd'));
		expect(unknown.status()).toBe(404);
		const unknownData = await unknown.json();
		expect(unknownData.ok).toBe(false);
		expect(unknownData.error || '').toMatch(/not in the AUTO experiment index/i);
	});

	test('search finds tutorial content and seeded shares', async ({ request }) => {
		const tutorials = await request.get('/search.php?regex=OmniOpt');
		expect(tutorials.ok()).toBeTruthy();
		expect((await tutorials.headers())['content-type'] || '').toContain('application/json');
		const tutorialData = await tutorials.json();
		expect(Array.isArray(tutorialData.Tutorials)).toBeTruthy();
		expect(tutorialData.Tutorials.length).toBeGreaterThan(0);

		const shares = await request.get('/search.php?regex=e2e_exp');
		expect(shares.ok()).toBeTruthy();
		const shareData = await shares.json();
		expect(Array.isArray(shareData.Shares)).toBeTruthy();
		expect(shareData.Shares.some((entry) => (entry.link || '').includes('user_id=e2e_user') && (entry.link || '').includes('experiment_name=e2e_exp'))).toBe(true);
	});

	test('exit code table validates input and renders the PNG overview', async ({ request }) => {
		const zero = await request.get('/exit_code_table.php?exit_code=0');
		expect(zero.ok()).toBeTruthy();
		expect(await zero.text()).toContain('Seems to have worked properly');

		const outOfRange = await request.get('/exit_code_table.php?exit_code=999');
		expect(await outOfRange.text()).toContain('Exit-codes must be between 0 and 255');

		const invalid = await request.get('/exit_code_table.php?exit_code=' + encodeURIComponent('<script>alert(1)</script>'));
		const invalidText = await invalid.text();
		expect(invalidText).toContain('Invalid exit-code given');
		expect(invalidText).not.toContain('<script>alert(1)</script>');

		const image = await request.get('/exit_code_table.php?image=1');
		expect(image.ok()).toBeTruthy();
		expect((await image.headers())['content-type'] || '').toContain('image/png');
		const body = await image.body();
		expect(body.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))).toBe(true);
	});

	test('download endpoint serves a valid seeded archive and reports missing archives', async ({ request }) => {
		const valid = await request.get('/download_share_all.php?user_id=' + meta.fixture.user + '&experiment_name=' + meta.fixture.experiment + '&run_nr=' + meta.fixture.run);
		expect(valid.ok()).toBeTruthy();
		expect((await valid.headers())['content-type'] || '').toContain('application/zip');
		expect((await valid.headers())['content-disposition'] || '').toContain('everything_but_singleruns_zip');
		const body = await valid.body();
		expect(body.subarray(0, 2).toString()).toBe('PK');

		const missing = await request.get('/download_share_all.php?user_id=' + meta.fixture.xssUser + '&experiment_name=' + meta.fixture.xssExperiment + '&run_nr=' + meta.fixture.xssRun);
		const missingText = await missing.text();
		expect(missingText).toContain('Archive could not be found');
		expect(missingText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
	});

	test('legacy upload protocol stores files and exposes them through get_log', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_legacy');
		const marker = `legacy-upload-marker-${experiment}`;
		const upload = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}`, {
			multipart: {
				outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from(marker) }
			}
		});
		expect(upload.ok()).toBeTruthy();
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect(log.ok()).toBeTruthy();
		const payload = await log.json();
		expect(payload.data.mode).toBe('ansi');
		expect(payload.data.content).toContain(marker);
	});

	test('manifest upload protocol verifies and stores nested files', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_manifest');
		const outfileText = `manifest-outfile-${experiment}`;
		const nestedText = `manifest-nested-${experiment}`;
		const csvText = 'trial_index,trial_status,RESULT\n0,COMPLETED,1.5\n';
		const files = [
			manifestEntry('outfile', outfileText),
			manifestEntry('results.csv', csvText),
			manifestEntry('single_runs/42/42_0_log.out', nestedText)
		];
		const zipInput = {};
		for (const file of files) {
			zipInput[file.archive_path] = file.data;
		}
		const manifest = {
			schema_version: '1.0',
			user_id: meta.fixture.user,
			experiment_name: experiment,
			update: false,
			update_uuid: null,
			password: '',
			files: files.map(({ data, ...entry }) => entry)
		};
		const upload = await postManifest(request, manifest, buildZip(zipInput));
		expect(upload.ok()).toBeTruthy();
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const outfileLog = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect(outfileLog.ok()).toBeTruthy();
		expect((await outfileLog.json()).data.content).toContain(outfileText);

		const nestedLog = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=single_runs/42/42_0_log.out&raw=1`);
		expect(nestedLog.ok()).toBeTruthy();
		expect((await nestedLog.json()).data.content).toContain(nestedText);

		const overview = await request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0`);
		expect(overview.ok()).toBeTruthy();
		const summary = JSON.parse(await overview.text());
		expect(summary.total).toBe(1);
		expect(summary.succeeded).toBe(1);
	});

	test('usage statistics page and API create and serve JSON data safely', async ({ request }) => {
		const page = await request.get('/usage_stats.php');
		expect(page.ok()).toBeTruthy();
		const pageText = await page.text();
		expect(pageText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)/);

		const stat = await request.get('/get_usage_stat.php?element_id=' + encodeURIComponent("test' OR 1=1 --"));
		expect(stat.ok()).toBeTruthy();
		expect((await stat.headers())['content-type'] || '').toContain('application/json');
		const body = await stat.json();
		expect(Array.isArray(body.anon_users)).toBeTruthy();
		expect(Array.isArray(body.exit_codes)).toBeTruthy();
		expect(Array.isArray(body.runtimes)).toBeTruthy();
	});

	test('meta-job runner and self-test endpoints do not leak server errors', async ({ request }) => {
		const runner = await request.get('/meta_job_runner.php');
		expect([200, 404]).toContain(runner.status());
		expect((await runner.headers())['content-type'] || '').toContain('text/plain');
		expect((await runner.text()).length).toBeGreaterThan(0);

		const selfTest = await request.get('/power_on_self_test.php');
		expect(selfTest.ok()).toBeTruthy();
		const selfText = await selfTest.text();
		expect(selfText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)/);
	});

	test('unknown routes return a clean 404 page and tutorial errors do not reflect payloads', async ({ page, request }) => {
		const payload = '"/><img src=x onerror="window.__routeXss=1"><script>window.__routeXss=2</script>';
		const response = await page.goto('/definitely-not-a-real-route?probe=' + encodeURIComponent(payload), { waitUntil: 'domcontentloaded' });
		expect(response.status()).toBe(404);
		await assertNoPhpFailure(page, response);
		const html = await page.content();
		expect(html).not.toContain('<img src=x onerror');
		expect(html).not.toContain('window.__routeXss');
		expect(await page.evaluate(() => window.__routeXss)).toBeUndefined();

		const tutorial = await request.get('/tutorials.php?tutorial=' + encodeURIComponent('<script>alert(1)</script>'));
		const tutorialText = await tutorial.text();
		expect(tutorialText).toContain('Invalid tutorial name');
		expect(tutorialText).not.toContain('<script>alert(1)</script>');
	});

	test('GUI alias redirect keeps subpaths safe and loads', async ({ page, request }) => {
		const response = await request.get('/index.php?partition=demo&user_id=e2e_user', { maxRedirects: 0 });
		expect([301, 302, 303, 307, 308]).toContain(response.status());
		const location = (await response.headers())['location'] || '';
		expect(location).toContain('gui.php?');
		expect(location).toContain('partition=demo');
		expect(location).toContain('user_id=e2e_user');
		await gotoPage(page, '/index.php?partition=demo&user_id=e2e_user');
		expect(new URL(page.url()).pathname).toBe('/gui.php');
	});
});
