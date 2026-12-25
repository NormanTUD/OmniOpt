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

async function overviewError(request, experiment) {
	const response = await request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0`);
	const data = JSON.parse(await response.text());
	return { response, data };
}

test.describe('Hardening follow-up attacks', () => {
	test('old pre-login session id is invalidated after password login', async ({ context, page }) => {
		await context.addCookies([{ name: 'PHPSESSID', value: 'preloginfixatedid', url: 'http://127.0.0.1/' }]);
		await page.goto(shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun), { waitUntil: 'domcontentloaded' });
		await page.locator('#password').fill(meta.fixture.password);
		await Promise.all([
			page.waitForNavigation({ waitUntil: 'domcontentloaded' }),
			page.locator('#passwordForm button[type="submit"]').click()
		]);
		await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });

		const current = (await context.cookies()).find((cookie) => cookie.name === 'PHPSESSID');
		expect(current).toBeTruthy();
		expect(current.value).not.toBe('preloginfixatedid');

		await context.addCookies([{ name: 'PHPSESSID', value: 'preloginfixatedid', url: 'http://127.0.0.1/' }]);
		const query = `user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=${meta.fixture.passwordRun}`;
		const replayed = await page.evaluate(async (q) => {
			const response = await fetch('/get_overview_data.php?' + q);
			return { status: response.status, text: await response.text() };
		}, query);
		expect(replayed.status).toBe(403);
		expect(replayed.text).not.toContain('"total"');
	});

	test('empty updates, blocked uploads and array file fields do not create share folders', async ({ request }) => {
		const updateExp = uniqueExperiment('e2e_nofolder_update');
		const update = await request.get(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${updateExp}&update=1`);
		expect(await update.text()).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		const updateOverview = await overviewError(request, updateExp);
		expect(updateOverview.data.error || '').toMatch(/Run folder not found/i);

		const blockedExp = uniqueExperiment('e2e_nofolder_blocked');
		const blocked = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${blockedExp}`, {
			multipart: {
				outfile: { name: 'shell.php', mimeType: 'text/plain', buffer: Buffer.from('<?php echo 1; ?>') }
			}
		});
		expect(await blocked.text()).toMatch(/not allowed/i);
		const blockedOverview = await overviewError(request, blockedExp);
		expect(blockedOverview.data.error || '').toMatch(/Run folder not found/i);

		const arrayExp = uniqueExperiment('e2e_nofolder_array');
		const boundary = '----E2EArrayBoundary' + Date.now();
		const body = [
			`--${boundary}`,
			'Content-Disposition: form-data; name="outfile[]"; filename="outfile"',
			'Content-Type: text/plain',
			'',
			'array-file-content',
			`--${boundary}--`,
			''
		].join('\r\n');
		const arrayUpload = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${arrayExp}`, {
			headers: { 'Content-Type': `multipart/form-data; boundary=${boundary}` },
			data: body
		});
		const arrayText = await arrayUpload.text();
		expect(arrayText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		const arrayOverview = await overviewError(request, arrayExp);
		expect(arrayOverview.data.error || '').toMatch(/Run folder not found/i);
	});

	test('encoded traversal and control characters are rejected by get_log and get_svg', async ({ request }) => {
		const logBase = '/get_log.php?user_id=e2e_user&experiment_name=e2e_exp&run_nr=0&raw=1&filename=';
		for (const filename of [
			'%252e%252e%252foutfile',
			'..%5c..%5coutfile',
			'single_runs%2f..%2f..%2foutfile',
			'outfile%0a.png',
			'outfile%00.png',
			'a//b',
			'./outfile',
			'.hidden'
		]) {
			const response = await request.get(logBase + filename);
			const text = await response.text();
			expect(text, `Unsafe get_log filename leaked: ${filename}`).not.toContain('Run-Program');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}

		for (const file of [
			'..%2f..%2fetc%2fpasswd',
			'%2Fetc%2Fpasswd',
			'shares/e2e_user/e2e_exp/0/profile_svg%00',
			'shares/e2e_user/e2e_exp/0/profile_svg%0a',
			'shares/e2e_user/e2e_exp/0/profile_svg/',
			'shares/e2e_user/e2e_exp/0/results.csv'
		]) {
			const response = await request.get('/get_svg.php?file=' + file);
			expect([400, 404]).toContain(response.status());
			const text = await response.text();
			expect(text).not.toContain('<svg');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}
	});

	test('manifest and identity errors are plain text and never reflect HTML', async ({ request }) => {
		const html = '<script>window.__errorReflect=1</script>';
		const badPath = manifestEntry('outfile', 'x', { archive_path: html });
		const pathResponse = await postManifest(request, makeManifest('e2e_user', uniqueExperiment('e2e_plaintext'), [badPath]), buildZip({ outfile: 'x' }));
		let headers = await pathResponse.headers();
		expect(headers['content-type'] || '').toContain('text/plain');
		expect(headers['x-content-type-options']).toBe('nosniff');
		expect(headers['cache-control'] || '').toMatch(/no-store/i);
		let text = await pathResponse.text();
		expect(text).toMatch(/unsafe archive_path/i);
		expect(text).not.toContain(html);
		expect(text).not.toContain('<script');

		const identity = await request.post(`/share_internal.php?user_id=${encodeURIComponent(html)}&experiment_name=e2e`, {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('x') } }
		});
		headers = await identity.headers();
		expect(headers['content-type'] || '').toContain('text/plain');
		expect(headers['x-content-type-options']).toBe('nosniff');
		expect(headers['cache-control'] || '').toMatch(/no-store/i);
		text = await identity.text();
		expect(text).toMatch(/invalid user_id or experiment_name/i);
		expect(text).not.toContain(html);
		expect(text).not.toContain('<script');
	});
});
