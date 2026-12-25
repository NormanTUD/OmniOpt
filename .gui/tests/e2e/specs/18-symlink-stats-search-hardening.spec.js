const { test, expect } = require('../fixtures');
const { meta, buildZip, sha256Hex } = require('../helpers');

function uniqueExperiment(prefix) {
	return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`.toLowerCase();
}

test.describe('Symlink, stats and search hardening', () => {
	test('get_svg rejects direct and nested symlinked profile_svg files', async ({ request }) => {
		for (const file of [
			'shares/e2e_user/e2e_symlink/0/profile_svg',
			'shares/e2e_user/e2e_symlink/0/subdir/profile_svg'
		]) {
			const response = await request.get('/get_svg.php?file=' + encodeURIComponent(file));
			expect([400, 404]).toContain(response.status());
			const text = await response.text();
			expect(text).not.toContain('<svg');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
		}
	});

	test('usage statistics registration rejects array-valued fields cleanly', async ({ request }) => {
		const anon = sha256Hex(uniqueExperiment('e2e_usage_arr')).slice(0, 32);
		const uuid = '44444444-4444-4444-4444-444444444444';
		const urls = [
			`/usage_stats.php?anon_user[]=${anon}&has_sbatch=0&run_uuid=${uuid}&git_hash=pipinstall&exit_code=0&runtime=1.0`,
			`/usage_stats.php?anon_user=${anon}&has_sbatch[]=0&run_uuid=${uuid}&git_hash=pipinstall&exit_code=0&runtime=1.0`,
			`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid[]=${uuid}&git_hash=pipinstall&exit_code=0&runtime=1.0`,
			`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=${uuid}&git_hash[]=pipinstall&exit_code=0&runtime=1.0`,
			`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=${uuid}&git_hash=pipinstall&exit_code[]=0&runtime=1.0`,
			`/usage_stats.php?anon_user=${anon}&has_sbatch=0&run_uuid=${uuid}&git_hash=pipinstall&exit_code=0&runtime[]=1.0`
		];
		for (const url of urls) {
			const response = await request.get(url);
			const text = await response.text();
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
			expect(text).toMatch(/is not set|Invalid format for parameter|Parameters contain wrong values/i);
		}
	});

	test('tutorial loading rejects unsafe and malformed names while serving valid docs', async ({ request }) => {
		const valid = await request.get('/tutorials.php?tutorial=help');
		expect(valid.ok()).toBeTruthy();
		expect(await valid.text()).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);

		const payload = '<img src=x onerror="window.__tutorialXss=1">';
		for (const tutorial of [
			'../help',
			'help.php',
			'HELP',
			'help\u0000',
			payload,
			''
		]) {
			const response = await request.get('/tutorials.php?tutorial=' + encodeURIComponent(tutorial));
			const text = await response.text();
			expect(text).toContain('Invalid tutorial name');
			expect(text).not.toContain(payload);
			expect(text).not.toContain('<img src=x onerror');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
		}
	});

	test('search rejects code-execution modifiers and reflects no HTML payloads', async ({ request }) => {
		for (const pattern of ['/.*/e', '(<script>window.__searchXss=1</script>)', 'javascript:alert(1)']) {
			const response = await request.get('/search.php?regex=' + encodeURIComponent(pattern));
			const text = await response.text();
			expect(text).not.toContain('<script>window.__searchXss=1</script>');
			expect(text).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
			const data = JSON.parse(text);
			if (data.error) {
				expect(data.error).toMatch(/Invalid regex pattern/i);
			}
		}

		const longPattern = '('.repeat(201);
		const tooLong = await request.get('/search.php?regex=' + encodeURIComponent(longPattern));
		expect((await tooLong.json()).error || '').toMatch(/too long|Invalid regex pattern/i);
	});

	test('manifest uploads reject nested traversal in both archive path and display name', async ({ request }) => {
		const manifest = {
			schema_version: '1.0',
			user_id: meta.fixture.user,
			experiment_name: uniqueExperiment('e2e_nested_trav'),
			update: false,
			update_uuid: null,
			password: '',
			files: [{
				archive_path: 'safe/../../escape.txt',
				name: 'safe/../../escape.txt',
				size: 1,
				sha256: sha256Hex(Buffer.from('x'))
			}]
		};
		const response = await request.post('/share_internal.php', {
			multipart: {
				manifest: {
					name: 'manifest',
					mimeType: 'application/json',
					buffer: Buffer.from(JSON.stringify(manifest))
				},
				bundle: {
					name: 'bundle.zip',
					mimeType: 'application/zip',
					buffer: buildZip({ x: 'x' })
				}
			}
		});
		const text = await response.text();
		expect(text).toMatch(/unsafe archive_path/i);
		expect(text).not.toContain(manifest.experiment_name);
		expect(text).not.toMatch(/Fatal error|Parse error|Uncaught \(|Warning: |Notice: /);
	});
});
