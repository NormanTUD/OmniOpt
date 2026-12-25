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

function uploadLegacy(request, experiment, files, extraQuery = '') {
	const multipart = {};
	for (const [field, file] of Object.entries(files)) {
		const content = Buffer.isBuffer(file.content) ? file.content : Buffer.from(String(file.content), 'utf8');
		multipart[field] = {
			name: file.name || field,
			mimeType: file.mimeType || 'text/plain',
			buffer: content
		};
	}
	return request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}${extraQuery}`, { multipart });
}

test.describe('Adversarial attacks', () => {
	test('session for one protected run does not unlock another protected run', async ({ page }) => {
		await page.goto(shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun), { waitUntil: 'domcontentloaded' });
		await page.locator('#password').fill(meta.fixture.password);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.locator('#passwordForm button[type="submit"]').click()
		]);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });

		const checks = await page.evaluate(async ({ otherParams, ownParams, password1, password2 }) => {
			const get = async (url) => {
				const response = await fetch(url);
				return { status: response.status, text: await response.text() };
			};
			return {
				otherLog: await get(`/get_log.php?${otherParams}&filename=outfile&raw=1`),
				otherOverview: await get(`/get_overview_data.php?${otherParams}`),
				otherSvg: await get('/get_svg.php?file=shares/e2e_user/e2e_protected2/0/profile_svg'),
				otherDownload: await get(`/download_share_all.php?${otherParams}`),
				ownOverview: await get(`/get_overview_data.php?${ownParams}`),
				wrongForOther: await get(`/get_log.php?${otherParams}&filename=outfile&raw=1&password=${encodeURIComponent(password1)}`),
				rightForOther: await get(`/get_log.php?${otherParams}&filename=outfile&raw=1&password=${encodeURIComponent(password2)}`)
			};
		}, {
			otherParams: 'user_id=e2e_user&experiment_name=e2e_protected2&run_nr=0',
			ownParams: `user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`,
			password1: meta.fixture.password,
			password2: 'e2e-secret-2'
		});

		expect(checks.otherLog.status).toBe(403);
		expect(checks.otherOverview.status).toBe(403);
		expect(checks.otherSvg.status).toBe(403);
		expect(checks.otherDownload.status).toBe(403);
		expect(checks.ownOverview.status).toBe(200);
		expect(checks.wrongForOther.status).toBe(403);
		expect(checks.rightForOther.status).toBe(200);
		expect(checks.rightForOther.text).toContain('Run-Program');
	});

	test('protected share state and export endpoints never bypass the password gate', async ({ request }) => {
		const base = shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun);

		const liveState = await request.get(base + '&live_state=1');
		expect(liveState.ok()).toBeTruthy();
		const liveText = await liveState.text();
		expect(liveText).toContain('id="passwordForm"');
		expect(liveText).not.toContain('"result_names"');
		expect(liveText).not.toContain('"tabs"');
		expect(liveText).not.toContain('id="main_window"');

		const exportPage = await request.get(base + '&export_and_exit=1');
		expect(exportPage.ok()).toBeTruthy();
		const exportText = await exportPage.text();
		expect(exportText).toContain('id="passwordForm"');
		expect(exportText).not.toContain('id="main_window"');
		expect(exportText).not.toContain('id="tab_results"');
		expect(exportText).not.toContain('Exported &raquo;');
	});

	test('sensitive files stay blocked even with alternate names and symlink fixtures are rejected', async ({ request }) => {
		const protectedParams = `user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`;
		for (const filename of ['PASSWORD.SHA256', 'hash.MD5', './hash.md5', 'sub/../hash.md5', 'sub//hash.md5']) {
			const response = await request.get(`/get_log.php?${protectedParams}&filename=${encodeURIComponent(filename)}&raw=1&password=${encodeURIComponent(meta.fixture.password)}`);
			const text = await response.text();
			expect(text, `Sensitive filename was served: ${filename}`).toMatch(/Invalid filename/i);
			expect(text).not.toContain('$2y$');
			expect(text).not.toContain('$argon2');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}

		const symlinkResults = await request.get('/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_symlink_results&run_nr=0');
		const symlinkResultsData = JSON.parse(await symlinkResults.text());
		expect(symlinkResultsData.error || '').toMatch(/Invalid results file/i);
		expect(symlinkResultsData.total).toBeUndefined();

		const symlinkZip = await request.get('/download_share_all.php?user_id=e2e_user&experiment_name=e2e_symlink_zip&run_nr=0');
		const symlinkZipText = await symlinkZip.text();
		expect(symlinkZipText).toMatch(/Archive could not be found/i);
		expect(symlinkZipText).not.toContain('PK');

		const symlinkRunLog = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_symlink_run&run_nr=0&filename=outfile&raw=1');
		expect(await symlinkRunLog.text()).toMatch(/Invalid run folder/i);
	});

	test('manifest upload rejects path escape variants and resource exhaustion attempts', async ({ request }) => {
		const simpleZip = () => buildZip({ outfile: 'x' });
		const traversalPaths = [
			'../pwn',
			'/etc/passwd',
			'..\\..\\pwn',
			'a//b',
			'./outfile',
			'.hidden',
			'a/../b'
		];
		for (const archivePath of traversalPaths) {
			const entry = manifestEntry('outfile', 'x', { archive_path: archivePath });
			const response = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_mpath'), [entry]), simpleZip());
			expect(await response.text(), `Manifest path accepted: ${archivePath}`).toMatch(/unsafe archive_path/i);
		}

		const nulEntry = manifestEntry('outfile', 'x', { archive_path: 'outfile\u0000.php' });
		const nulResponse = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_mnul'), [nulEntry]), simpleZip());
		expect(await nulResponse.text()).toMatch(/unsafe archive_path/i);

		const blockedEntries = [
			{ entry: manifestEntry('outfile', 'x', { name: '.user.ini' }), expected: /unsafe file name/i },
			{ entry: manifestEntry('outfile', 'x', { name: 'shell.php' }), expected: /file type is not allowed/i },
			{ entry: manifestEntry('outfile', 'x', { name: 'password.sha256' }), expected: /file type is not allowed/i }
		];
		for (const item of blockedEntries) {
			const response = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_mname'), [item.entry]), simpleZip());
			expect(await response.text()).toMatch(item.expected);
		}

		const hugeEntry = manifestEntry('outfile', 'x');
		hugeEntry.size = 1024 * 1024 * 1024 + 1;
		const hugeResponse = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_mhuge'), [hugeEntry]), simpleZip());
		expect(await hugeResponse.text()).toMatch(/bad size for file entry/i);

		const manyFiles = [];
		const checksum = sha256Hex(Buffer.from('x'));
		for (let i = 0; i < 10001; i++) {
			manyFiles.push({
				archive_path: `f${i}`,
				name: `f${i}`,
				size: 1,
				sha256: checksum
			});
		}
		const tooMany = await postManifest(request, {
			schema_version: '1.0',
			user_id: 'e2e_user',
			experiment_name: uniqueExperiment('e2e_mmany'),
			update: false,
			update_uuid: null,
			password: '',
			files: manyFiles
		}, simpleZip());
		expect(await tooMany.text()).toMatch(/manifest has too many files/i);
	});

	test('legacy upload blocks extension tricks, dotfiles, traversal and disguised SVG PHP', async ({ request }) => {
		const blockedFiles = [
			{ name: 'SHELL.PHP', expected: /not allowed/i },
			{ name: 'shell.pht', expected: /not allowed/i },
			{ name: 'shell.phar', expected: /not allowed/i },
			{ name: 'shell.shtml', expected: /not allowed/i },
			{ name: 'shell.cgi', expected: /not allowed/i },
			{ name: 'shell.inc', expected: /not allowed/i },
			{ name: 'x.ini', expected: /not allowed/i },
			{ name: 'x.sha256', expected: /not allowed/i },
			{ name: 'shell.php.', expected: /not allowed/i },
			{ name: 'password.SHA256', expected: /not allowed/i },
			{ name: 'hash.MD5', expected: /not allowed/i },
			{ name: '.user.ini', expected: /invalid file name/i },
			{ name: 'sub/../shell.php', expected: /invalid file name|not allowed/i },
			{ name: 'sub//shell.php', expected: /invalid file name|not allowed/i },
			{ name: './shell.php', expected: /invalid file name|not allowed/i },
			{ name: '%2e%2e%2fpwn', expected: /invalid file name|not allowed/i }
		];
		for (const item of blockedFiles) {
			const experiment = uniqueExperiment('e2e_legacy_attack');
			const response = await uploadLegacy(request, experiment, {
				outfile: { content: 'payload', name: item.name }
			});
			const text = await response.text();
			expect(text, `Upload filename was accepted: ${item.name}`).toMatch(item.expected);
		}

		const svgExperiment = uniqueExperiment('e2e_svg_attack');
		const svgMarker = `SVG_PHP_MARKER_${svgExperiment}`;
		const upload = await uploadLegacy(request, svgExperiment, {
			outfile: { content: `<?php echo '${svgMarker}'; ?>`, name: 'evil.svg' }
		});
		expect(await upload.text()).toMatch(/successfully shared|See http/i);
		const svg = await request.get(`/get_svg.php?file=shares/${meta.fixture.user}/${svgExperiment}/0/profile_svg`);
		expect(svg.status()).toBe(404);
		expect(await svg.text()).not.toContain(svgMarker);
		const directShare = await request.get(`/shares/${meta.fixture.user}/${svgExperiment}/0/profile_svg`);
		expect(directShare.status()).toBe(403);
	});

	test('empty passwords do not protect shares while the password "0" does', async ({ request }) => {
		const emptyExp = uniqueExperiment('e2e_empty_pw');
		const emptyUpload = await uploadLegacy(request, emptyExp, { outfile: { content: `empty-pw-${emptyExp}` } }, '&password=');
		expect(await emptyUpload.text()).toMatch(/successfully shared|See http/i);
		const emptyLog = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${emptyExp}&run_nr=0&filename=outfile&raw=1`);
		expect(emptyLog.status()).toBe(200);

		const zeroExp = uniqueExperiment('e2e_zero_pw');
		const zeroUpload = await uploadLegacy(request, zeroExp, { outfile: { content: `zero-pw-${zeroExp}` } }, '&password=0');
		expect(await zeroUpload.text()).toMatch(/successfully shared|See http/i);
		const zeroNoAuth = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${zeroExp}&run_nr=0&filename=outfile&raw=1`);
		expect(zeroNoAuth.status()).toBe(403);
		const zeroAuth = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${zeroExp}&run_nr=0&filename=outfile&raw=1&password=0`);
		expect(zeroAuth.status()).toBe(200);
		expect((await zeroAuth.json()).data.content).toContain(`zero-pw-${zeroExp}`);
	});

	test('path normalization and encoding tricks do not expose private files', async ({ request }) => {
		const protectedPaths = [
			'//tests/e2e/package.json',
			'/./tests/e2e/package.json',
			'/foo/../tests/e2e/package.json',
			'/tests/../tests/e2e/package.json',
			'/%74ests/e2e/package.json',
			'/shares//e2e_user/e2e_exp/0/results.csv',
			'/foo/../shares/e2e_user/e2e_exp/0/results.csv',
			'/%73hares/e2e_user/e2e_exp/0/results.csv',
			'/stats//usage_statistics.db',
			'/foo/../stats/usage_statistics.db',
			'/.git//HEAD',
			'/%2egit/HEAD',
			'/%252e%252e/tests/e2e/package.json'
		];
		const baseURL = process.env.E2E_BASE_URL || 'http://127.0.0.1';
		const secrets = ['"omniopt-e2e-tests"', 'trial_index,start_time', 'CREATE TABLE usage_statistics', 'ref: refs/'];
		for (const path of protectedPaths) {
			const response = await request.get(baseURL + path);
			expect(response.ok(), `Private path normalized to success: ${path}`).toBeFalsy();
			const text = await response.text();
			for (const secret of secrets) {
				expect(text, `Secret leaked for ${path}`).not.toContain(secret);
			}
		}
	});

	test('CRLF injection attempts do not add response headers or split responses', async ({ request }) => {
		const crlf = '%0D%0AX-Injected:%20yes';
		const urls = [
			`/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&filename=outfile${crlf}&raw=1`,
			`/get_svg.php?file=shares/e2e_user/e2e_exp/0/profile_svg${crlf}`,
			`/download_share_all.php?user_id=e2e_user${crlf}&experiment_name=e2e_exp&run_nr=0`,
			`/search.php?regex=OmniOpt${crlf}`,
			`/exit_code_table.php?exit_code=0${crlf}`,
			`/tutorials.php?tutorial=basics${crlf}`,
			`/auto_optimizer_results.php?run=shares/e2e_user/e2e_exp/0${crlf}`
		];
		for (const url of urls) {
			const response = await request.get(url);
			const headers = await response.headers();
			expect(headers['x-injected'], `Header injection succeeded for ${url}`).toBeUndefined();
			const text = await response.text();
			expect(text, `CRLF payload reflected for ${url}`).not.toMatch(/X-Injected:\s*yes/i);
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}
	});

	test('auto optimizer pages escape hostile metadata from tools files', async ({ request }) => {
		const page = await request.get('/auto_optimizer.php');
		expect(page.ok()).toBeTruthy();
		const html = await page.text();
		expect(html).not.toContain('<script>window.__aoXss=1</script>');
		expect(html).not.toContain('<img src=x onerror="window.__aoImgXss=1">');
		expect(html).not.toContain('<script>window.__aoStatsXss=1</script>');
		expect(html).toContain('&lt;script&gt;window.__aoXss=1&lt;/script&gt;');
		expect(html).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);

		const live = await request.get('/auto_optimizer_live.php');
		expect(live.ok()).toBeTruthy();
		const liveText = await live.text();
		expect(liveText).not.toContain('<script>window.__aoStatsXss=1</script>');
		expect(liveText).toContain('\\u003Cscript\\u003E');
		const liveJson = JSON.parse(liveText);
		expect(liveJson.meta_runs.length).toBeGreaterThanOrEqual(2);

		const results = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_xss/0'));
		expect(results.ok()).toBeTruthy();
		expect((await results.headers())['content-type'] || '').toContain('application/json');
		expect((await results.headers())['x-content-type-options']).toBe('nosniff');
		expect((await results.json()).ok).toBe(true);
	});

	test('download share_path traversal and parameter attacks are rejected cleanly', async ({ request }) => {
		const attacks = [
			'../etc',
			'/etc/passwd',
			'..%5Cetc',
			'shares%00',
			'shares/../stats',
			'./../../etc'
		];
		for (const attack of attacks) {
			const response = await request.get('/download_share_all.php?share_path=' + attack);
			const headers = await response.headers();
			expect(headers['content-type'] || '').toContain('text/plain');
			const text = await response.text();
			expect(text).toMatch(/Invalid share_path|Share dir could not be found/i);
			expect(text).not.toContain('root:');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}

		const arrayPath = await request.get('/download_share_all.php?share_path[]=shares');
		const arrayText = await arrayPath.text();
		expect(arrayText).toMatch(/Error: user_id|download_share_all/i);
		expect(arrayText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
	});

	test('search regex length boundary and malformed patterns are handled', async ({ request }) => {
		const atLimit = await request.get('/search.php?regex=' + encodeURIComponent('a'.repeat(200)));
		expect(atLimit.ok()).toBeTruthy();
		const atLimitData = await atLimit.json();
		expect(atLimitData.error).toBeUndefined();

		const overLimit = await request.get('/search.php?regex=' + encodeURIComponent('a'.repeat(201)));
		expect((await overLimit.json()).error || '').toMatch(/too long/i);

		const traversalRegex = await request.get('/search.php?regex=' + encodeURIComponent('../../etc/passwd'));
		const traversalData = await traversalRegex.json();
		expect(traversalData.error || '').toMatch(/Invalid regex pattern/i);
		expect(JSON.stringify(traversalData)).not.toContain('root:');
	});
});
