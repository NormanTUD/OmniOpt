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

test.describe('Session and manifest boundary attacks', () => {
	test('logged-in session cookies do not authorize protected uploads and malformed cookies fail closed', async ({ context, page, request }) => {
		await page.goto(shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun), { waitUntil: 'domcontentloaded' });
		await page.locator('#password').fill(meta.fixture.password);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.locator('#passwordForm button[type="submit"]').click()
		]);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });
		const session = (await context.cookies()).find((cookie) => cookie.name === 'PHPSESSID');
		expect(session).toBeTruthy();

		const update = await request.post('/share_internal.php?user_id=e2e_user&experiment_name=e2e_protected&update=1&update_uuid=e2e-uuid-protected', {
			headers: { Cookie: `PHPSESSID=${session.value}` },
			multipart: {
				outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('session-overwrite-attempt') }
			}
		});
		const updateText = await update.text();
		expect(updateText).toMatch(/password.*does not match/i);
		expect(updateText).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);

		const protectedQuery = `user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`;
		for (const cookie of ['../../../../etc/passwd', 'not-a-session', '', 'a'.repeat(300)]) {
			const response = await request.get(`/get_overview_data.php?${protectedQuery}`, {
				headers: { Cookie: `PHPSESSID=${cookie}` }
			});
			expect(response.status()).toBe(403);
			const text = await response.text();
			expect(text).not.toContain('"total"');
			expect(text).not.toContain('/etc/passwd');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
		}

		const stillOriginal = await request.get(`/get_log.php?${protectedQuery}&filename=outfile&raw=1&password=${encodeURIComponent(meta.fixture.password)}`);
		const originalText = await stillOriginal.text();
		expect(originalText).toContain('Run-Program');
		expect(originalText).not.toContain('session-overwrite-attempt');
	});

	test('manifest file names with path escapes or control characters are rejected', async ({ request }) => {
		const names = [
			'/etc/passwd',
			'..\\pwn',
			'outfile\u0000.php',
			'outfile\n.php',
			'a/./b',
			'a//b',
			'.hidden',
			'..',
			'sub/'
		];
		for (const name of names) {
			const entry = manifestEntry('outfile', 'x', { name });
			const response = await postManifest(
				request,
				makeManifest('e2e_user', uniqueExperiment('e2e_badname'), [entry]),
				buildZip({ outfile: 'x' })
			);
			const text = await response.text();
			expect(text, `Unsafe manifest name accepted: ${JSON.stringify(name)}`).toMatch(/unsafe file name/i);
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
		}

		const deepJson = '{"a":'.repeat(600) + '1' + '}'.repeat(600);
		const deep = await postManifest(request, deepJson, buildZip({ outfile: 'x' }));
		expect(await deep.text()).toMatch(/manifest is not valid JSON/i);
	});

	test('nested array and overlong filter parameters are handled safely', async ({ request }) => {
		const urls = [
			shareRunUrl() + '&filter_tabs_regex[]=Results',
			shareRunUrl() + '&filter_tabs_regex=' + 'a'.repeat(201),
			'/get_debug_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr[]=0',
			'/auto_optimizer_live.php?probe[]=1',
			'/auto_optimizer_results.php?run[]=shares/e2e_user/e2e_exp/0'
		];
		for (const url of urls) {
			const response = await request.get(url);
			const text = await response.text();
			expect(text.length, `Empty response for ${url}`).toBeGreaterThan(0);
			expect(text, `PHP warning for ${url}`).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
		}
	});
});
