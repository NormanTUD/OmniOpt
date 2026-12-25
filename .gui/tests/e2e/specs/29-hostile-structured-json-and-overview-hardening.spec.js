const { test, expect } = require('../fixtures');
const { meta, shareRunUrl } = require('../helpers');

const NO_PHP_ERROR = /Fatal error|Parse error|Uncaught \(|Warning: |Notice: /;

test.describe('Hostile structured JSON, formula and overview hardening', () => {
	test('share page survives nested non-string JSON values in AUTO and meta optimizer metadata', async ({ request }) => {
		const response = await request.get(shareRunUrl(meta.fixture.user, 'e2e_hostile_meta', '0'));
		expect(response.status()).toBe(200);
		const text = await response.text();
		expect(text).not.toMatch(NO_PHP_ERROR);
		expect(text).toContain('tab_auto_optimizer');
		expect(text).toContain('tab_meta_optimizer');
		expect(text).toContain('&lt;script&gt;window.__nestedAuto=1&lt;/script&gt;');
		expect(text).toContain('&lt;script&gt;window.__nestedMetaName=1&lt;/script&gt;');
		expect(text).toContain('window.__nestedAutoImg=1');
		expect(text).not.toContain('<img src=x onerror="window.__nestedAutoImg=1">');
		expect(text).not.toContain('<script>window.__nestedAuto=1</script>');
		expect(text).not.toContain('<script>window.__nestedMetaName=1</script>');
		expect(text).not.toContain('<img src=x onerror="window.__nestedReason=1">');
	});

	test('formula metadata is escaped and dangerous MathJax commands are stripped', async ({ request }) => {
		const response = await request.get(shareRunUrl(meta.fixture.user, 'e2e_formula_attack', '0'));
		expect(response.status()).toBe(200);
		const text = await response.text();
		expect(text).not.toMatch(NO_PHP_ERROR);
		expect(text).toContain('Formula');
		expect(text).toContain('&lt;img src=x onerror=&quot;window.__formulaXss=1&quot;&gt;');
		expect(text).toContain('&lt;script&gt;window.__formulaPretty=1&lt;/script&gt;');
		expect(text).not.toContain('<img src=x onerror="window.__formulaXss=1">');
		expect(text).not.toContain('<script>window.__formulaPretty=1</script>');
		expect(text).not.toContain('\\href{');
		expect(text).not.toContain('\\includegraphics{');
	});

	test('share overview tree skips symlinked run folders', async ({ request }) => {
		const response = await request.get('/share.php?show_overview=1');
		expect(response.status()).toBe(200);
		const text = await response.text();
		expect(text).toContain('experiment_name=e2e_exp');
		expect(text).not.toContain('experiment_name=e2e_symlink_run');
		expect(text).not.toContain('experiment_name=e2e_symlink_results');
		expect(text).not.toContain('experiment_name=e2e_symlink_zip');
		expect(text).not.toMatch(NO_PHP_ERROR);
	});

	test('auto optimizer results API tolerates nested metadata in its index entry', async ({ request }) => {
		const response = await request.get('/auto_optimizer_results.php?run=' + encodeURIComponent('shares/e2e_user/e2e_hostile_meta/0'));
		expect(response.ok()).toBeTruthy();
		const text = await response.text();
		expect(text).not.toMatch(NO_PHP_ERROR);
		const payload = JSON.parse(text);
		expect(payload.ok).toBe(true);
		expect(payload.result_specs.length).toBeGreaterThan(0);
		expect(payload.explanation).toContain('nested-explanation');
		expect(payload.explanation).toContain('window.__aoNestedWhy=1');
	});

	test('protected share stays authenticated across reload and live_state requests', async ({ request }) => {
		const url = shareRunUrl(meta.fixture.passwordUser, meta.fixture.passwordExperiment, meta.fixture.passwordRun);
		const login = await request.post(url, { form: { password: meta.fixture.password } });
		expect(login.ok()).toBeTruthy();
		const loginText = await login.text();
		expect(loginText).toContain('main_window');
		expect(loginText).not.toContain('id="passwordForm"');

		const reload = await request.get(url);
		expect(reload.ok()).toBeTruthy();
		const reloadText = await reload.text();
		expect(reloadText).toContain('main_window');
		expect(reloadText).not.toContain('id="passwordForm"');
		expect(reloadText).not.toMatch(NO_PHP_ERROR);

		const live = await request.get(url + '&live_state=1');
		expect(live.ok()).toBeTruthy();
		const payload = await live.json();
		expect(Array.isArray(payload.tabs)).toBeTruthy();
		expect(payload.tabs.length).toBeGreaterThan(0);
	});

	test('auto optimizer learning page accepts the hostile meta index entry', async ({ request }) => {
		const response = await request.get('/auto_optimizer_learning.php');
		expect(response.status()).toBe(200);
		const text = await response.text();
		expect(text).not.toMatch(NO_PHP_ERROR);
		expect(text).toContain('ao_l_experiment_table');
		expect(text).not.toContain('<script>window.__aoNestedMeta=1</script>');
		expect(text).not.toContain('<img src=x onerror="window.__aoNestedCase=1">');
	});

	test('auto optimizer page escapes nested JSON values without warnings', async ({ request }) => {
		const response = await request.get('/auto_optimizer.php');
		expect(response.status()).toBe(200);
		const text = await response.text();
		expect(text).not.toMatch(NO_PHP_ERROR);
		expect(text).toContain('&lt;script&gt;window.__aoNestedMeta=1&lt;/script&gt;');
		expect(text).toContain('&lt;script&gt;window.__aoNestedLabel=1&lt;/script&gt;');
		expect(text).toContain('&lt;script&gt;window.__aoStatsNested=1&lt;/script&gt;');
		expect(text).not.toContain('<script>window.__aoNestedMeta=1</script>');
		expect(text).not.toContain('<script>window.__aoNestedLabel=1</script>');
		expect(text).not.toContain('<script>window.__aoStatsNested=1</script>');
		expect(text).not.toContain('<img src=x onerror="window.__aoNestedCase=1">');
	});
});
