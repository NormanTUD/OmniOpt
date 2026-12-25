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

function makeManifest(user, experiment, files, overrides = {}) {
	return {
		schema_version: '1.0',
		user_id: user,
		experiment_name: experiment,
		update: false,
		update_uuid: null,
		password: '',
		files: files.map(({ data, ...entry }) => entry),
		...overrides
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

test.describe('Remaining surface attacks', () => {
	test('auto optimizer learning page escapes hostile metadata from the meta index', async ({ request }) => {
		const response = await request.get('/auto_optimizer_learning.php');
		expect(response.ok()).toBeTruthy();
		const html = await response.text();
		expect(html).not.toContain('<script>window.__aoXss=1</script>');
		expect(html).not.toContain('<img src=x onerror="window.__aoImgXss=1">');
		expect(html).not.toContain('<script>window.__aoXss=4</script>');
		expect(html).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
	});

	test('manifest update UUIDs with glob or traversal characters cannot target existing runs', async ({ request }) => {
		const marker = `glob-uuid-${Date.now()}`;
		for (const updateUuid of ['*', '../e2e-uuid-protected', 'e2e-uuid-protected?', '[a-z]*']) {
			const experiment = uniqueExperiment('e2e_uuidglob');
			const upload = await postManifest(
				request,
				makeManifest(meta.fixture.user, experiment, [manifestEntry('outfile', marker)], {
					update: true,
					update_uuid: updateUuid,
					password: 'wrong-password'
				}),
				buildZip({ outfile: marker })
			);
			expect(await upload.text(), `Glob UUID failed: ${updateUuid}`).toMatch(/successfully shared|See http/i);

			const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
			expect(log.status()).toBe(200);
			expect((await log.json()).data.content).toContain(marker);
		}

		const protectedLog = await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=0&filename=outfile&raw=1&password=${encodeURIComponent(meta.fixture.password)}`);
		const protectedText = await protectedLog.text();
		expect(protectedText).toContain('Run-Program');
		expect(protectedText).not.toContain(marker);
	});

	test('manifest identity fields reject traversal, control characters and arrays', async ({ request }) => {
		const cases = [
			{ userId: '../pwn', experiment: 'e2e_ok' },
			{ userId: 'e2e_user', experiment: '../pwn' },
			{ userId: 'e2e_user\u0000', experiment: 'e2e_ok' },
			{ userId: 'e2e_user', experiment: 'e2e\nok' },
			{ userId: ['e2e_user'], experiment: 'e2e_ok' },
			{ userId: 'e2e_user', experiment: ['e2e_ok'] }
		];
		for (const item of cases) {
			const manifest = makeManifest(item.userId, item.experiment, [manifestEntry('outfile', 'x')]);
			const response = await postManifest(request, manifest, buildZip({ outfile: 'x' }));
			const text = await response.text();
			expect(text, `Invalid manifest identity accepted: ${JSON.stringify(item)}`).toMatch(/invalid user_id or experiment_name/i);
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}
	});

	test('debug log endpoint rejects a symlinked log file', async ({ request }) => {
		const response = await request.get('/get_debug_log.php?user_id=e2e_user&experiment_name=e2e_symlink&run_nr=0');
		const text = await response.text();
		expect(text).toMatch(/Invalid log file/i);
		expect(text).not.toContain('e2e debug message');
	});

	test('OPTIONS and CORS probing does not enable wildcard cross-origin access', async ({ request }) => {
		const endpoints = [
			'/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=outfile&raw=1',
			'/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0',
			'/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_exp/0'),
			'/search.php?regex=OmniOpt'
		];
		for (const endpoint of endpoints) {
			const response = await request.fetch(endpoint, {
				method: 'OPTIONS',
				headers: {
					Origin: 'https://evil.example',
					'Access-Control-Request-Method': 'GET'
				}
			});
			const headers = await response.headers();
			expect(headers['access-control-allow-origin'] || '').not.toBe('*');
			expect(headers['access-control-allow-origin'] || '').not.toContain('evil.example');
			expect(headers['access-control-allow-credentials'] || '').not.toBe('true');
			const text = await response.text();
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}
	});

	test('search regex delimiter and slash traversal attempts do not leak files', async ({ request }) => {
		for (const pattern of ['/../../etc/passwd/i', '../../etc/passwd', '//etc/passwd', '/etc/passwd']) {
			const response = await request.get('/search.php?regex=' + encodeURIComponent(pattern));
			const text = await response.text();
			expect(text).not.toContain('root:x:0:0');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
			const data = JSON.parse(text);
			if (data.error) {
				expect(data.error).toMatch(/Invalid regex pattern/i);
			}
		}
	});

	test('duplicate query parameters on share and log endpoints use the last value and stay validated', async ({ request }) => {
		const share = await request.get('/share.php?user_id=e2e_user&experiment_name=e2e_exp&experiment_name=' + encodeURIComponent('../pwn') + '&run_nr=0');
		const shareText = await share.text();
		expect(shareText).not.toContain('tab_results');
		expect(shareText).not.toContain('root:');
		expect(shareText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);

		const log = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=outfile&filename=' + encodeURIComponent('.htaccess'));
		const logText = await log.text();
		expect(logText).toMatch(/Invalid filename/i);
		expect(logText).not.toContain('Run-Program');
	});
});
