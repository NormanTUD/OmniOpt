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

test.describe('Archive and protocol edge attacks', () => {
	test('zip symlink entries are extracted as inert text and never followed', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_zip_symlink');
		const target = '/etc/passwd';
		const entry = manifestEntry('link', target);
		const manifest = makeManifest(meta.fixture.user, experiment, [entry]);
		const symlinkAttrs = (0o120777 << 16) >>> 0;
		const zip = buildZip({
			link: { data: target, externalAttrs: symlinkAttrs, versionMadeBy: 0x0314 }
		});
		const upload = await postManifest(request, manifest, zip);
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const response = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=link&raw=1`);
		expect(response.status()).toBe(200);
		const payload = await response.json();
		expect(payload.data.content).toContain(target);
		expect(payload.data.content).not.toContain('root:x:0:0');
		expect(payload.error).toBeUndefined();
	});

	test('password-protected manifest runs can be updated only with the correct password', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_manifest_pwupdate');
		const uuid = `e2e-manifest-uuid-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
		const password = 'manifest-secret';
		const initial = `manifest-initial-${experiment}`;
		const updated = `manifest-updated-${experiment}`;

		const create = await postManifest(
			request,
			makeManifest(meta.fixture.user, experiment, [
				manifestEntry('outfile', initial),
				manifestEntry('run_uuid', uuid)
			], { password }),
			buildZip({ outfile: initial, run_uuid: uuid })
		);
		expect(await create.text()).toMatch(/successfully shared|See http/i);

		const noAuth = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect(noAuth.status()).toBe(403);
		const initialLog = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1&password=${password}`);
		expect(initialLog.status()).toBe(200);
		expect((await initialLog.json()).data.content).toContain(initial);

		const wrongUpdate = await postManifest(
			request,
			makeManifest(meta.fixture.user, experiment, [manifestEntry('outfile', `overwrite-${experiment}`)], {
				update: true,
				update_uuid: uuid,
				password: 'wrong-password'
			}),
			buildZip({ outfile: `overwrite-${experiment}` })
		);
		expect(await wrongUpdate.text()).toMatch(/password.*does not match/i);

		const stillInitial = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1&password=${password}`);
		expect((await stillInitial.json()).data.content).toContain(initial);

		const goodUpdate = await postManifest(
			request,
			makeManifest(meta.fixture.user, experiment, [manifestEntry('outfile', updated)], {
				update: true,
				update_uuid: uuid,
				password
			}),
			buildZip({ outfile: updated })
		);
		expect(await goodUpdate.text()).toMatch(/See http|live-results|successfully shared/i);
		const afterUpdate = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1&password=${password}`);
		expect((await afterUpdate.json()).data.content).toContain(updated);
	});

	test('log files with excessive control sequences use the bounded raw mode', async ({ request }) => {
		const experiment = uniqueExperiment('e2e_ansi_flood');
		const marker = `ansi-flood-${experiment}`;
		const payload = (marker + '\n' + '\x1b[31mX\x1b[0m\n').repeat(1200);
		const upload = await uploadLegacy(request, experiment, { outfile: { content: payload } });
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const response = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile`);
		expect(response.ok()).toBeTruthy();
		const payloadJson = await response.json();
		expect(payloadJson.data.mode).toBe('ansi');
		expect(payloadJson.data.content).toContain(marker);
		expect(payloadJson.data.content.length).toBeGreaterThan(1000);
		expect(payloadJson.data.content).not.toMatch(/Fatal error|Parse error|Uncaught \(/);
	});

	test('security headers are also present on forbidden and not-found responses', async ({ request }) => {
		for (const [path, expectedStatus] of [
			['/tests/e2e/package.json', 403],
			['/definitely-not-a-real-route', 404]
		]) {
			const response = await request.get(path);
			expect(response.status()).toBe(expectedStatus);
			const headers = await response.headers();
			expect(headers['x-content-type-options']).toBe('nosniff');
			expect(headers['x-frame-options']).toBe('SAMEORIGIN');
			expect(headers['referrer-policy']).toBe('strict-origin-when-cross-origin');
			expect(headers['permissions-policy'] || '').toContain('geolocation=()');
		}
	});
});
