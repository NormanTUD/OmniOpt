const { test, expect } = require('../fixtures');
const {
	meta,
	shareRunUrl,
	buildZip,
	buildDeflatedZip,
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

test.describe('Credential, archive and parser attacks', () => {
	test('corrupt password hashes fail closed and bcrypt-protected runs work', async ({ request }) => {
		for (const experiment of ['e2e_badpw_empty', 'e2e_badpw_long', 'e2e_badpw_garbage']) {
			const pageResponse = await request.post(shareRunUrl(meta.fixture.user, experiment, '0'), {
				headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
				data: 'password=anything'
			});
			const pageText = await pageResponse.text();
			expect(pageText, `Corrupt hash unlocked ${experiment}`).toContain('password you entered was wrong');
			expect(pageText).toContain('id="passwordForm"');
			expect(pageText).not.toContain('id="main_window"');

			for (const password of ['', 'anything', 'not-a-valid-hash', 'a'.repeat(300)]) {
				const query = password === '' ? '' : `&password=${encodeURIComponent(password)}`;
				const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1${query}`);
				expect(log.status(), `Corrupt hash accepted password for ${experiment}`).toBe(403);
				expect(await log.text()).not.toContain('Run-Program');
			}
		}

		const bcryptUrl = shareRunUrl(meta.fixture.user, 'e2e_bcrypt', '0');
		const wrong = await request.post(bcryptUrl, {
			headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
			data: 'password=wrong-bcrypt'
		});
		const wrongText = await wrong.text();
		expect(wrongText).toContain('password you entered was wrong');
		expect(wrongText).not.toContain('id="main_window"');

		const noAuth = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_bcrypt&run_nr=0&filename=outfile&raw=1');
		expect(noAuth.status()).toBe(403);

		const good = await request.post(bcryptUrl, {
			headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
			data: 'password=e2e-bcrypt-secret'
		});
		const goodText = await good.text();
		expect(goodText).toContain('id="main_window"');
		expect(goodText).not.toContain('password you entered was wrong');

		const withAuth = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_bcrypt&run_nr=0&filename=outfile&raw=1&password=e2e-bcrypt-secret');
		expect(withAuth.status()).toBe(200);
		expect((await withAuth.json()).data.content).toContain('Run-Program');
	});

	test('deflated zip bombs are rejected by declared size and normal deflated uploads still work', async ({ request }) => {
		const bombExperiment = uniqueExperiment('e2e_zip_bomb');
		const bombEntry = manifestEntry('outfile', 'x', { size: 100, sha256: '0'.repeat(64) });
		const bombManifest = makeManifest('e2e_user', bombExperiment, [bombEntry]);
		const bombZip = buildDeflatedZip({ outfile: Buffer.alloc(512 * 1024, 0x41) });
		const bomb = await postManifest(request, bombManifest, bombZip);
		const bombText = await bomb.text();
		expect(bombText).toMatch(/size mismatch/i);
		expect(bombText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		expect(bombText.length).toBeLessThan(4096);

		const okExperiment = uniqueExperiment('e2e_zip_ok');
		const content = `deflated-upload-${okExperiment}`;
		const okEntry = manifestEntry('outfile', content);
		const okManifest = makeManifest('e2e_user', okExperiment, [okEntry]);
		const okUpload = await postManifest(request, okManifest, buildDeflatedZip({ outfile: content }));
		expect(await okUpload.text()).toMatch(/successfully shared|See http/i);
		const log = await request.get(`/get_log.php?user_id=e2e_user&experiment_name=${okExperiment}&run_nr=0&filename=outfile&raw=1`);
		expect((await log.json()).data.content).toContain(content);
	});

	test('manifest entries with wrong JSON types are rejected as plain text', async ({ request }) => {
		const sha = sha256Hex('x');
		const zip = buildZip({ outfile: 'x' });
		const base = (experiment, files) => ({
			schema_version: '1.0',
			user_id: 'e2e_user',
			experiment_name: experiment,
			update: false,
			update_uuid: null,
			password: '',
			files
		});
		const cases = [
			{ files: [], expected: /manifest has no files/i },
			{ files: 'not-an-array', expected: /manifest has no files/i },
			{ files: [{ archive_path: ['outfile'], name: 'outfile', size: 1, sha256: sha }], expected: /unsafe archive_path/i },
			{ files: [{ archive_path: 'outfile', name: ['outfile'], size: 1, sha256: sha }], expected: /unsafe file name/i },
			{ files: [{ archive_path: 'outfile', name: 'outfile', size: '1', sha256: sha }], expected: /bad size for file entry/i },
			{ files: [{ archive_path: 'outfile', name: 'outfile', size: 1, sha256: ['x'] }], expected: /bad sha256/i }
		];
		for (const item of cases) {
			const response = await postManifest(request, base(uniqueExperiment('e2e_types'), item.files), zip);
			const headers = await response.headers();
			expect(headers['content-type'] || '').toContain('text/plain');
			expect(headers['x-content-type-options']).toBe('nosniff');
			expect(headers['cache-control'] || '').toMatch(/no-store/i);
			const text = await response.text();
			expect(text).toMatch(item.expected);
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);
		}
	});

	test('duplicate multipart fields are handled without warnings or partial uploads', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_dup_multipart');
		const boundary = '----E2EBoundary' + Date.now();
		const body = [
			`--${boundary}`,
			'Content-Disposition: form-data; name="outfile"; filename="outfile"',
			'Content-Type: text/plain',
			'',
			'first-upload-marker',
			`--${boundary}`,
			'Content-Disposition: form-data; name="outfile"; filename="outfile"',
			'Content-Type: text/plain',
			'',
			'second-upload-marker',
			`--${boundary}--`,
			''
		].join('\r\n');
		const response = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}`, {
			headers: { 'Content-Type': `multipart/form-data; boundary=${boundary}` },
			data: body
		});
		const text = await response.text();
		expect(text).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);

		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		const logText = await log.text();
		const hasFirst = logText.includes('first-upload-marker');
		const hasSecond = logText.includes('second-upload-marker');
		expect(hasFirst && hasSecond, 'Duplicate multipart fields were concatenated').toBe(false);
		if (text.includes('successfully shared')) {
			expect(hasFirst || hasSecond).toBe(true);
		} else {
			expect(hasFirst || hasSecond).toBe(false);
		}
	});

	test('protected updates ignore POST passwords and only accept the authenticated query password', async ({ request }) => {
		const postPassword = await request.post('/share_internal.php?user_id=e2e_user&experiment_name=e2e_protected&update=1&update_uuid=e2e-uuid-protected', {
			headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
			data: 'password=e2e-secret'
		});
		const postText = await postPassword.text();
		expect(postText).toMatch(/password.*does not match/i);
		expect(postText).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Warning:|Notice:/);

		const protectedLog = await request.get(`/get_log.php?user_id=${meta.fixture.passwordUser}&experiment_name=${meta.fixture.passwordExperiment}&run_nr=0&filename=outfile&raw=1&password=${encodeURIComponent(meta.fixture.password)}`);
		expect((await protectedLog.json()).data.content).toContain('Run-Program');
	});

	test('dotfiles and special control files cannot be fetched through get_log', async ({ request }) => {
		const params = `user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}`;
		for (const filename of ['.bundle_extracted', '.user.ini', '.htaccess', 'password.sha256', 'hash.md5', 'PASSWORD.SHA256']) {
			const response = await request.get(`/get_log.php?${params}&filename=${encodeURIComponent(filename)}&raw=1`);
			const text = await response.text();
			expect(text, `Hidden control file was served: ${filename}`).toMatch(/Invalid filename/i);
			expect(text).not.toContain('Run-Program');
		}
	});
});
