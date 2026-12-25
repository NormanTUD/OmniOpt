const { test, expect } = require('../fixtures');
const { meta, shareRunUrl, buildDeflatedZip } = require('../helpers');

const NO_PHP_ERROR = /Fatal error|Parse error|Uncaught \(|Warning: |Notice: /;

const unique = (p) => `${p}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();

test.describe('Additional targeted page-code branches', () => {
	test('share displays escaped Run-Program and Slurm job id', async ({ request }) => {
		const normal = await request.get(shareRunUrl());
		const normalText = await normal.text();
		expect(normalText).toContain('12345');
		expect(normalText).toContain('Run-Program');

		const hostile = await request.get(shareRunUrl(meta.fixture.user, 'e2e_slurm', '0'));
		const hostileText = await hostile.text();
		expect(hostileText).toContain('98765');
		expect(hostileText).toContain('&lt;script&gt;window.__runProgramXss=1&lt;/script&gt;');
		expect(hostileText).not.toContain('<script>window.__runProgramXss=1</script>');
		expect(hostileText).not.toMatch(NO_PHP_ERROR);
	});

	test('share page cache invalidates after an outfile update', async ({ request }) => {
		const experiment = unique('e2e_cache_invalidate');
		const uuid = `cache-uuid-${Date.now()}`;
		const oldText = `Old-Run-Program-${experiment}`;
		const newText = `New-Run-Program-${experiment}-changed-content`;
		const results = 'trial_index,trial_status,RESULT\n0,COMPLETED,1.0\n';
		const create = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}`, {
			multipart: {
				outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from(`Run-Program: ${oldText}\nEXIT_CODE: 0\n`) },
				'results.csv': { name: 'results.csv', mimeType: 'text/csv', buffer: Buffer.from(results) },
				'result_names.txt': { name: 'result_names.txt', mimeType: 'text/plain', buffer: Buffer.from('RESULT\n') },
				'result_min_max.txt': { name: 'result_min_max.txt', mimeType: 'text/plain', buffer: Buffer.from('min\n') },
				run_uuid: { name: 'run_uuid', mimeType: 'text/plain', buffer: Buffer.from(uuid) }
			}
		});
		expect(await create.text()).toMatch(/successfully shared|See http/i);

		const pageBefore = await request.get(shareRunUrl(meta.fixture.user, experiment, '0'));
		expect(await pageBefore.text()).toContain(oldText);

		const update = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&update_uuid=${encodeURIComponent(uuid)}`, {
			multipart: {
				outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from(`Run-Program: ${newText}\nEXIT_CODE: 0\n`) }
			}
		});
		expect(await update.text()).toMatch(/See http|live-results|successfully shared/i);

		const pageAfter = await request.get(shareRunUrl(meta.fixture.user, experiment, '0'));
		const afterText = await pageAfter.text();
		expect(afterText).toContain(newText);
		expect(afterText).not.toContain(oldText);
		expect(afterText).not.toMatch(NO_PHP_ERROR);
	});

	test('get_debug_log reports a missing log file without a PHP fatal error', async ({ request }) => {
		const experiment = unique('e2e_no_debug_log');
		const upload = await request.post(`/share_internal.php?user_id=${meta.fixture.user}&experiment_name=${experiment}`, {
			multipart: { outfile: { name: 'outfile', mimeType: 'text/plain', buffer: Buffer.from('only-outfile') } }
		});
		expect(await upload.text()).toMatch(/successfully shared|See http/i);
		const response = await request.get(`/get_debug_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=0`);
		expect(await response.text()).toMatch(/Log file not found/i);
		expect(await response.text()).not.toMatch(NO_PHP_ERROR);
	});

	test('identical manifest content with distinct update UUIDs creates separate jobs', async ({ request }) => {
		const experiment = unique('e2e_uuid_identical');
		const marker = `identical-${experiment}`;
		const makeManifest = (uuid) => ({
			schema_version: '1.0',
			user_id: meta.fixture.user,
			experiment_name: experiment,
			update: true,
			update_uuid: uuid,
			password: '',
			files: [{
				archive_path: 'outfile',
				name: 'outfile',
				size: Buffer.byteLength(marker),
				sha256: require('crypto').createHash('sha256').update(marker).digest('hex')
			}]
		});
		const post = (uuid) => request.post('/share_internal.php', {
			multipart: {
				manifest: { name: 'manifest', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(makeManifest(uuid))) },
				bundle: { name: 'bundle.zip', mimeType: 'application/zip', buffer: buildDeflatedZip({ outfile: marker }) }
			}
		});
		expect(await (await post('uuid-new-a')).text()).toMatch(/successfully shared|See http/i);
		expect(await (await post('uuid-new-b')).text()).toMatch(/successfully shared|See http/i);

		for (const run of ['0', '1']) {
			const log = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${experiment}&run_nr=${run}&filename=outfile&raw=1`);
			expect(log.status()).toBe(200);
			expect((await log.json()).data.content).toContain(marker);
		}
	});

	test('offline assets are sorted, unique and exclude private tooling', async ({ request }) => {
		const response = await request.get('/offline_assets.php');
		expect(response.ok()).toBeTruthy();
		const list = await response.json();
		expect(Array.isArray(list)).toBeTruthy();
		expect(new Set(list).size).toBe(list.length);
		expect(list).toEqual([...list].sort());
		expect(list).not.toContain('service-worker.js');
		expect(list.some((entry) => entry.startsWith('tests/') || entry.startsWith('shares/'))).toBe(false);
	});

	test('search returns tutorial links with headings for matching docs', async ({ request }) => {
		const response = await request.get('/search.php?regex=' + encodeURIComponent('Architecture Overview'));
		expect(response.ok()).toBeTruthy();
		const data = await response.json();
		expect(Array.isArray(data.Tutorials)).toBeTruthy();
		const match = data.Tutorials.find((entry) => (entry.link || '').includes('tutorials?tutorial=architecture'));
		expect(match).toBeTruthy();
		expect(match.content || '').toMatch(/Architecture Overview/i);
	});

	test('get_log HTML conversion mode works for normal text logs', async ({ request }) => {
		const response = await request.get(`/get_log.php?user_id=${meta.fixture.user}&experiment_name=${meta.fixture.experiment}&run_nr=${meta.fixture.run}&filename=outfile`);
		expect(response.ok()).toBeTruthy();
		const data = await response.json();
		expect(data.data.mode).toBe('html');
		expect(data.data.content).toContain('Run-Program');
		expect(data.data.content).not.toMatch(NO_PHP_ERROR);
	});

	test('exit code image tolerates array theme parameter', async ({ request }) => {
		const response = await request.get('/exit_code_table.php?image=1&theme[]=light');
		expect(response.ok()).toBeTruthy();
		expect((await response.headers())['content-type'] || '').toContain('image/png');
		const body = await response.body();
		expect(body.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))).toBe(true);
	});
});
