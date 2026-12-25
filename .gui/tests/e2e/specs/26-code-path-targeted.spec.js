const { test, expect } = require('../fixtures');
const {
	meta,
	shareRunUrl,
	buildDeflatedZip,
	sha256Hex
} = require('../helpers');

const NO_PHP_ERROR = /Fatal error|Parse error|Uncaught \(|Warning: |Notice: /;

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
		multipart.bundle = { name: 'bundle.zip', mimeType: 'application/zip', buffer: bundle };
	}
	return request.post('/share_internal.php', { multipart });
}

const unique = (p) => `${p}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();

test.describe('Code-path targeted tests', () => {
	test('tutorial exit-code include is safe with valid and malicious query input', async ({ request }) => {
		const valid = await request.get('/tutorials.php?tutorial=exit_codes_and_bash_scripting&exit_code=0');
		expect(valid.ok()).toBeTruthy();
		const validText = await valid.text();
		expect(validText).toContain('Seems to have worked properly');
		expect(validText).not.toMatch(NO_PHP_ERROR);

		const payload = '<script>window.__tutExit=1</script>';
		const bad = await request.get('/tutorials.php?tutorial=exit_codes_and_bash_scripting&exit_code=' + encodeURIComponent(payload));
		expect(bad.ok()).toBeTruthy();
		const badText = await bad.text();
		expect(badText).toContain('Invalid exit-code given');
		expect(badText).not.toContain(payload);
		expect(badText).not.toMatch(NO_PHP_ERROR);
	});

	test('share overview reflects no HTML from validation parameters', async ({ request }) => {
		const payload = '<svg onload="window.__overviewXss=1">';
		const response = await request.get('/share.php?show_overview=1&user_id=' + encodeURIComponent(payload));
		const text = await response.text();
		expect(text).toContain('tree-view');
		expect(text).not.toContain(payload);
		expect(text).not.toContain('<svg onload="window.__overviewXss=1">');
		expect(text).not.toMatch(NO_PHP_ERROR);
	});

	test('share breadcrumb preserves valid sort and rejects hostile sort payload', async ({ request }) => {
		const valid = await request.get(shareRunUrl() + '&sort=time_asc');
		expect(valid.ok()).toBeTruthy();
		const validText = await valid.text();
		expect(validText).toContain('sort=time_asc');

		const payload = 'time_asc"><svg onload="window.__crumbXss=1">';
		const bad = await request.get(shareRunUrl() + '&sort=' + encodeURIComponent(payload));
		expect(bad.ok()).toBeTruthy();
		const badText = await bad.text();
		expect(badText).not.toContain('<svg onload="window.__crumbXss=1">');
		expect(badText).not.toMatch(NO_PHP_ERROR);
	});

	test('filtered share request does not poison the cached run page', async ({ request }) => {
		const base = await request.get(shareRunUrl());
		expect(base.ok()).toBeTruthy();
		const baseText = await base.text();
		expect(baseText).toContain('tab_flame_graph');

		const filtered = await request.get(shareRunUrl() + '&filter_tabs_regex=Flame');
		expect(filtered.ok()).toBeTruthy();
		expect(await filtered.text()).not.toContain('tab_flame_graph');

		const again = await request.get(shareRunUrl());
		expect(again.ok()).toBeTruthy();
		expect(await again.text()).toContain('tab_flame_graph');
	});

	test('fresh bundle.zip is extracted on first get_log request', async ({ request }) => {
		const log = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_bundle_fresh&run_nr=0&filename=outfile&raw=1');
		expect(log.ok()).toBeTruthy();
		const payload = await log.json();
		expect(payload.data.content).toContain('FRESH_BUNDLE_OUTFILE');

		const shell = await request.get('/get_log.php?user_id=e2e_user&experiment_name=e2e_bundle_fresh&run_nr=0&filename=shell.php&raw=1');
		expect(await shell.text()).not.toContain('FRESH_BUNDLE_SHELL');

		const overview = await request.get('/get_overview_data.php?user_id=e2e_user&experiment_name=e2e_bundle_fresh&run_nr=0');
		const summary = JSON.parse(await overview.text());
		expect(summary.total).toBe(1);
		expect(summary.succeeded).toBe(1);
	});

	test('logs larger than 2 MiB are truncated to the bounded tail', async ({ request }) => {
		const experiment = unique('e2e_truncate');
		const data = Buffer.alloc(2 * 1024 * 1024 + 200, 0x41);
		const entry = manifestEntry('outfile', data);
		const manifest = {
			schema_version: '1.0',
			user_id: 'e2e_user',
			experiment_name: experiment,
			update: false,
			update_uuid: null,
			password: '',
			files: [{
				archive_path: entry.archive_path,
				name: entry.name,
				size: entry.size,
				sha256: entry.sha256
			}]
		};
		const upload = await postManifest(request, manifest, buildDeflatedZip({ outfile: data }));
		expect(await upload.text()).toMatch(/successfully shared|See http/i);

		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect(log.ok()).toBeTruthy();
		const payload = await log.json();
		expect(payload.data.truncated).toBe(true);
		expect(payload.data.mode).toBe('ansi');
		expect(payload.data.content).toMatch(/^\.\.\. \[log truncated: showing the last 2 MiB/);
		expect(payload.data.content.length).toBeLessThanOrEqual(2 * 1024 * 1024 + 1000);
	});

	test('download rejects invalid zip signatures and honors explicit share_path', async ({ request }) => {
		const bad = await request.get('/download_share_all.php?user_id=e2e_user&experiment_name=e2e_badzip&run_nr=0');
		const badText = await bad.text();
		expect(badText).toContain('Archive is not a valid zip file');
		expect(badText).not.toContain('PK');

		const good = await request.get('/download_share_all.php?share_path=shares&user_id=e2e_user&experiment_name=e2e_exp&run_nr=0');
		expect(good.ok()).toBeTruthy();
		expect((await good.headers())['content-type'] || '').toContain('application/zip');
		const body = await good.body();
		expect(body.subarray(0, 2).toString()).toBe('PK');
	});

	test('overview handles CSV without trial_status and missing results.csv', async ({ request }) => {
		const experiment = unique('e2e_csv_fallback');
		const csv = 'a,b,c\n1,2,COMPLETED\n';
		const entry = manifestEntry('results.csv', csv);
		const manifest = {
			schema_version: '1.0',
			user_id: 'e2e_user',
			experiment_name: experiment,
			update: false,
			update_uuid: null,
			password: '',
			files: [{
				archive_path: entry.archive_path,
				name: entry.name,
				size: entry.size,
				sha256: entry.sha256
			}]
		};
		const upload = await postManifest(request, manifest, buildDeflatedZip({ 'results.csv': csv }));
		expect(await upload.text()).toMatch(/successfully shared|See http/i);
		const fallback = JSON.parse(await (await request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0`)).text());
		expect(fallback.total).toBe(1);
		expect(fallback.succeeded).toBe(1);

		const emptyExp = unique('e2e_no_results');
		const legacy = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${emptyExp}`, {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('only-outfile') } }
		});
		expect(await legacy.text()).toMatch(/successfully shared|See http/i);
		const empty = JSON.parse(await (await request.get(`/get_overview_data.php?user_id=${meta.fixture.user}&experiment_name=${emptyExp}&run_nr=0`)).text());
		expect(empty.total).toBe(0);
		expect(empty.succeeded).toBe(0);
	});

	test('manifest update=false overrides stale update query flag', async ({ request }) => {
		const experiment = unique('e2e_manifest_noupdate');
		const marker = `noupdate-${experiment}`;
		const manifest = {
			schema_version: '1.0',
			user_id: meta.fixture.user,
			experiment_name: experiment,
			update: false,
			update_uuid: null,
			password: '',
			files: [manifestEntry('outfile', marker)]
		};
		const multipart = {
			manifest: { name: 'manifest', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(manifest)) },
			bundle: { name: 'bundle.zip', mimeType: 'application/zip', buffer: buildDeflatedZip({ outfile: marker }) }
		};
		const upload = await request.post('/share_internal.php?user_id=e2e_user&experiment_name=e2e_exp&update=1', { multipart });
		const text = await upload.text();
		expect(text).toMatch(/successfully shared/i);
		expect(text).not.toContain('live-results');
		const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0&filename=outfile&raw=1`);
		expect(log.status()).toBe(200);
		expect((await log.json()).data.content).toContain(marker);
	});

	test('uppercase SVG upload is renamed to profile_svg and missing xmlns SVG is rejected', async ({ request }) => {
		const goodExp = unique('e2e_upper_svg');
		const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="5" height="5"/></svg>';
		const upload = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${goodExp}`, {
			multipart: { profile_svg: { name: 'plot.SVG', mimeType: 'image/svg+xml', buffer: Buffer.from(svg) } }
		});
		expect(await upload.text()).toMatch(/successfully shared|See http/i);
		const served = await request.get(`/get_svg.php?file=shares/${meta.fixture.user}/${goodExp}/0/profile_svg`);
		expect(served.ok()).toBeTruthy();
		expect((await served.headers())['content-type'] || '').toContain('image/svg+xml');

		const badExp = unique('e2e_no_xmlns_svg');
		const badSvg = '<svg width="10" height="10"><rect width="5" height="5"/></svg>';
		const uploadBad = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${badExp}`, {
			multipart: { profile_svg: { name: 'noplot.svg', mimeType: 'image/svg+xml', buffer: Buffer.from(badSvg) } }
		});
		expect(await uploadBad.text()).toMatch(/successfully shared|See http/i);
		const rejected = await request.get(`/get_svg.php?file=shares/${meta.fixture.user}/${badExp}/0/profile_svg`);
		expect(rejected.status()).toBe(404);
		expect(await rejected.text()).not.toContain('<svg');
	});

	test('show_job_infos forces Job-Infos tab on runs with program_string', async ({ request }) => {
		const response = await request.get(shareRunUrl() + '&show_job_infos=1');
		expect(response.ok()).toBeTruthy();
		const text = await response.text();
		expect(text).toContain('tab_job_infos');
		expect(text).not.toMatch(NO_PHP_ERROR);
	});

	test('search skips symlinked run folders', async ({ request }) => {
		const response = await request.get('/search.php?regex=e2e_symlink_run');
		expect(response.ok()).toBeTruthy();
		const text = await response.text();
		expect(text).not.toContain('experiment_name=e2e_symlink_run');
		const data = JSON.parse(text);
		expect(data.Shares || []).toHaveLength(0);
	});

	test('installer aliases serve escaped bash script without PHP errors', async ({ request }) => {
		for (const path of ['/install_omniax.sh', '/install_omniopt.sh', '/install_omniopt2.sh']) {
			const response = await request.get(path);
			expect(response.ok(), `${path} failed`).toBeTruthy();
			expect((await response.headers())['content-type'] || '').toContain('application/bash');
			const text = await response.text();
			expect(text.startsWith('#!/usr/bin/env bash')).toBe(true);
			expect(text).toContain('https://github.com/NormanTUD/OmniOpt.git');
			expect(text).toContain('--workdir=$original_working_dir');
			expect(text).not.toContain('<?php');
			expect(text).not.toMatch(NO_PHP_ERROR);
		}
	});

	test('exit-code overview image supports light theme', async ({ request }) => {
		const r = await request.get('/exit_code_table.php?image=1&theme=light');
		expect(r.ok()).toBeTruthy();
		expect((await r.headers())['content-type'] || '').toContain('image/png');
		const body = await r.body();
		expect(body.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))).toBe(true);
	});
});
