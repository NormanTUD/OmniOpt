const { test, expect } = require('../fixtures');
const {
	meta,
	shareRunUrl,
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

async function postManifestTo(request, url, manifest, bundle) {
	const multipart = {
		manifest: {
			name: 'manifest',
			mimeType: 'application/json',
			buffer: Buffer.from(JSON.stringify(manifest))
		}
	};
	if (bundle) {
		multipart.bundle = {
			name: 'bundle.zip',
			mimeType: 'application/zip',
			buffer: bundle
		};
	}
	return request.post(url, { multipart });
}

test.describe('Transport and disclosure hardening', () => {
	test('special-character and Unicode passwords survive query and form authentication', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_pw_special');
		const password = 'p@ss word+& sëcret🔒';
		const marker = `special-password-marker-${experiment}`;
		const csv = 'trial_index,trial_status,RESULT\n0,COMPLETED,1.0\n';
		const upload = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&password=${encodeURIComponent(password)}`, {
			multipart: {
				outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from(marker) },
				'results.csv': { name: 'results.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) }
			}
		});
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const noAuth = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect(noAuth.status()).toBe(403);
		const wrong = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1&password=${encodeURIComponent('p@ss word+&')}`);
		expect(wrong.status()).toBe(403);

		const correct = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1&password=${encodeURIComponent(password)}`);
		expect(correct.status()).toBe(200);
		expect((await correct.json()).data.content).toContain(marker);

		const overview = await request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&password=${encodeURIComponent(password)}`);
		expect(overview.status()).toBe(200);
		expect(JSON.parse(await overview.text()).total).toBe(1);

		const pageLogin = await request.post(shareRunUrl(meta.fixture.user, experiment, '0'), {
			headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
			data: 'password=' + encodeURIComponent(password)
		});
		const pageText = await pageLogin.text();
		expect(pageText).toContain('id="main_window"');
		expect(pageText).not.toContain('password you entered was wrong');
	});

	test('TRACE is disabled and PHP version headers are not disclosed', async ({ request }) => {
		const trace = await request.fetch('/index.php', {
			method: 'TRACE',
			headers: { 'X-Probe': 'trace-test' }
		});
		expect([403, 405, 501]).toContain(trace.status());
		const traceText = await trace.text();
		expect(traceText).not.toContain('TRACE /index.php');
		expect(traceText).not.toContain('trace-test');

		for (const endpoint of ['/index.php', '/search.php?regex=OmniOpt', '/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=outfile&raw=1', '/auto_optimizer_live.php']) {
			const response = await request.get(endpoint);
			const headers = await response.headers();
			expect(headers['x-powered-by'] || '', `PHP version header disclosed at ${endpoint}`).not.toMatch(/PHP/i);
			expect(headers['server'] || '', `Server version disclosed at ${endpoint}`).not.toMatch(/PHP|\d/);
		}
	});

	test('error responses do not disclose absolute paths or stack traces', async ({ request }) => {
		const urls = [
			'/get_log.php?user_id=e2e_user&experiment_name=no_such_exp&run_nr=0&filename=outfile',
			'/get_debug_log.php?user_id=e2e_user&experiment_name=no_such_exp&run_nr=0',
			'/get_overview_data.php?user_id=e2e_user&experiment_name=no_such_exp&run_nr=0',
			'/download_share_all.php?user_id=e2e_user&experiment_name=no_such_exp&run_nr=0',
			'/get_svg.php?file=shares/e2e_user/no_such_exp/0/profile_svg',
			'/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/no_such_exp/0'),
			'/share_internal.php?user_id=..&experiment_name=..'
		];
		for (const url of urls) {
			const response = await request.get(url);
			const text = await response.text();
			expect(text, `Path leaked by ${url}`).not.toMatch(/\/var\/www\/|\/usr\/local\/|\/tmp\//);
			expect(text, `Stack trace leaked by ${url}`).not.toMatch(/Stack trace|#\d+ \{main\}/);
			expect(text, `PHP error leaked by ${url}`).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
		}
	});

	test('manifest metadata overrides stale query parameters and cannot touch protected runs', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_manifest_override');
		const marker = `override-marker-${experiment}`;
		const manifest = {
			schema_version: '1.0',
			user_id: meta.fixture.user,
			experiment_name: experiment,
			update: true,
			update_uuid: null,
			password: '',
			files: [manifestEntry('outfile', marker)]
		};
		const url = `/share_internal.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&update_uuid=e2e-uuid-protected&password=wrong-password`;
		const upload = await postManifestTo(request, url, manifest, buildZip({ outfile: marker }));
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect(log.status()).toBe(200);
		expect((await log.json()).data.content).toContain(marker);

		const protectedLog = await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=0&filename=outfile&raw=1&password=${encodeURIComponent(meta.fixture.password)}`);
		const protectedText = await protectedLog.text();
		expect(protectedText).toContain('Run-Program');
		expect(protectedText).not.toContain(marker);

		const emptyExp = uniqueExperiment('e2e_empty_upload');
		const emptyUpload = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${emptyExp}`, {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.alloc(0) } }
		});
		expect(await emptyUpload.text()).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
		const emptyOverview = await request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${emptyExp}&run_nr=0`);
		expect((JSON.parse(await emptyOverview.text()).error || '')).toMatch(/Run folder not found/i);
	});

	test('encoded private path variants remain blocked', async ({ request }) => {
		const baseURL = process.env.E2E_BASE_URL || 'http://127.0.0.1';
		const paths = [
			'/tests%2fe2e%2fpackage.json',
			'/tests%2fe2e/package.json',
			'/Tests/e2e/package.json',
			'/./shares/e2e_user/e2e_exp/0/results.csv',
			'/shares/e2e_user/e2e_exp/0/results.csv%00.txt',
			'/shares/e2e_user/e2e_exp/0/results.csv%0a',
			'/tests/e2e/../e2e/package.json'
		];
		for (const path of paths) {
			const response = await request.get(baseURL + path);
			expect(response.ok(), `Private path was readable: ${path}`).toBeFalsy();
			const text = await response.text();
			expect(text).not.toContain('"omniopt-e2e-tests"');
			expect(text).not.toContain('trial_index,start_time');
		}
	});
});
