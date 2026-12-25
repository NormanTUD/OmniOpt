const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const { expect } = require('@playwright/test');

function readGenerated(name) {
	return JSON.parse(fs.readFileSync(path.join(__dirname, 'generated', name), 'utf8'));
}

const meta = readGenerated('meta.json');

const PUBLIC_PATHS = [
	'/index.php',
	'/index',
	'/gui.php',
	'/gui',
	'/tutorials.php',
	'/tutorials?tutorial=basics',
	'/share.php',
	'/share',
	'/auto_optimizer.php',
	'/auto_optimizer',
	'/auto_optimizer_learning.php',
	'/usage_stats.php',
	'/exit_code_table.php',
	'/power_on_self_test.php',
	'/offline.html'
];

async function assertNoPhpFailure(page, response) {
	if (response) {
		expect(response.status(), `HTTP status for ${page.url()}`).toBeLessThan(500);
	}
	const body = await page.locator('body').innerText().catch(() => '');
	expect(body, `PHP fatal error on ${page.url()}`).not.toMatch(/Fatal error|Parse error|Uncaught (TypeError|Error)|Call to undefined function|Warning: |Notice: /);
}

async function gotoPage(page, url) {
	const response = await page.goto(url, { waitUntil: 'domcontentloaded' });
	await assertNoPhpFailure(page, response);
	return response;
}

function shareRunUrl(user = meta.fixture.user, experiment = meta.fixture.experiment, run = meta.fixture.run, extra = '') {
	const base = `/share.php?user_id=${encodeURIComponent(user)}&experiment_name=${encodeURIComponent(experiment)}&run_nr=${encodeURIComponent(run)}`;
	return extra ? base + '&' + extra : base;
}

async function openShareRun(page, user = meta.fixture.user, experiment = meta.fixture.experiment, run = meta.fixture.run, extra = '') {
	const response = await gotoPage(page, shareRunUrl(user, experiment, run, extra));
	await page.waitForSelector('#main_window', { state: 'visible', timeout: 30000 });
	return response;
}

async function exerciseControls(page, rootSelector = '#mainContent') {
	return page.evaluate((selector) => {
		if (!window.OMNIOPT_E2E) return { loaded: false, fields: 0, clicked: 0 };
		const result = window.OMNIOPT_E2E.exerciseControls(selector);
		return { loaded: true, ...result };
	}, rootSelector);
}

function crc32(buffer) {
	let crc = 0xffffffff;
	for (let i = 0; i < buffer.length; i++) {
		crc ^= buffer[i];
		for (let bit = 0; bit < 8; bit++) {
			crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
		}
	}
	return (crc ^ 0xffffffff) >>> 0;
}

function buildZip(files) {
	const chunks = [];
	const central = [];
	let offset = 0;
	const names = Object.keys(files);
	for (const name of names) {
		const nameBuf = Buffer.from(name, 'utf8');
		const raw = files[name];
		const isMeta = raw && typeof raw === 'object' && !Buffer.isBuffer(raw);
		const data = isMeta
			? (Buffer.isBuffer(raw.data) ? raw.data : Buffer.from(String(raw.data ?? ''), 'utf8'))
			: (Buffer.isBuffer(raw) ? raw : Buffer.from(String(raw), 'utf8'));
		const checksum = crc32(data);
		const externalAttrs = isMeta && raw.externalAttrs ? raw.externalAttrs >>> 0 : 0;
		const versionMadeBy = isMeta && raw.versionMadeBy !== undefined ? raw.versionMadeBy : 20;

		const local = Buffer.alloc(30);
		local.writeUInt32LE(0x04034b50, 0);
		local.writeUInt16LE(20, 4);
		local.writeUInt16LE(0x0800, 6);
		local.writeUInt16LE(0, 8);
		local.writeUInt16LE(0, 10);
		local.writeUInt16LE(0, 12);
		local.writeUInt32LE(checksum, 14);
		local.writeUInt32LE(data.length, 18);
		local.writeUInt32LE(data.length, 22);
		local.writeUInt16LE(nameBuf.length, 26);
		local.writeUInt16LE(0, 28);
		chunks.push(local, nameBuf, data);

		const cd = Buffer.alloc(46);
		cd.writeUInt32LE(0x02014b50, 0);
		cd.writeUInt16LE(versionMadeBy, 4);
		cd.writeUInt16LE(20, 6);
		cd.writeUInt16LE(0x0800, 8);
		cd.writeUInt16LE(0, 10);
		cd.writeUInt16LE(0, 12);
		cd.writeUInt16LE(0, 14);
		cd.writeUInt32LE(checksum, 16);
		cd.writeUInt32LE(data.length, 20);
		cd.writeUInt32LE(data.length, 24);
		cd.writeUInt16LE(nameBuf.length, 28);
		cd.writeUInt16LE(0, 30);
		cd.writeUInt16LE(0, 32);
		cd.writeUInt16LE(0, 34);
		cd.writeUInt16LE(0, 36);
		cd.writeUInt32LE(externalAttrs, 38);
		cd.writeUInt32LE(offset, 42);
		central.push(cd, nameBuf);

		offset += local.length + nameBuf.length + data.length;
	}
	const centralSize = central.reduce((sum, part) => sum + part.length, 0);
	const end = Buffer.alloc(22);
	end.writeUInt32LE(0x06054b50, 0);
	end.writeUInt16LE(0, 4);
	end.writeUInt16LE(0, 6);
	end.writeUInt16LE(names.length, 8);
	end.writeUInt16LE(names.length, 10);
	end.writeUInt32LE(centralSize, 12);
	end.writeUInt32LE(offset, 16);
	end.writeUInt16LE(0, 20);
	return Buffer.concat([...chunks, ...central, end]);
}

function sha256Hex(value) {
	return crypto.createHash('sha256').update(value).digest('hex');
}

function buildDeflatedZip(files) {
	const chunks = [];
	const central = [];
	let offset = 0;
	const names = Object.keys(files);
	for (const name of names) {
		const nameBuf = Buffer.from(name, 'utf8');
		const data = Buffer.isBuffer(files[name]) ? files[name] : Buffer.from(String(files[name]), 'utf8');
		const compressed = zlib.deflateRawSync(data);
		const checksum = crc32(data);

		const local = Buffer.alloc(30);
		local.writeUInt32LE(0x04034b50, 0);
		local.writeUInt16LE(20, 4);
		local.writeUInt16LE(0x0800, 6);
		local.writeUInt16LE(8, 8);
		local.writeUInt16LE(0, 10);
		local.writeUInt16LE(0, 12);
		local.writeUInt32LE(checksum, 14);
		local.writeUInt32LE(compressed.length, 18);
		local.writeUInt32LE(data.length, 22);
		local.writeUInt16LE(nameBuf.length, 26);
		local.writeUInt16LE(0, 28);
		chunks.push(local, nameBuf, compressed);

		const cd = Buffer.alloc(46);
		cd.writeUInt32LE(0x02014b50, 0);
		cd.writeUInt16LE(20, 4);
		cd.writeUInt16LE(20, 6);
		cd.writeUInt16LE(0x0800, 8);
		cd.writeUInt16LE(8, 10);
		cd.writeUInt16LE(0, 12);
		cd.writeUInt16LE(0, 14);
		cd.writeUInt32LE(checksum, 16);
		cd.writeUInt32LE(compressed.length, 20);
		cd.writeUInt32LE(data.length, 24);
		cd.writeUInt16LE(nameBuf.length, 28);
		cd.writeUInt16LE(0, 30);
		cd.writeUInt16LE(0, 32);
		cd.writeUInt16LE(0, 34);
		cd.writeUInt16LE(0, 36);
		cd.writeUInt32LE(0, 38);
		cd.writeUInt32LE(offset, 42);
		central.push(cd, nameBuf);

		offset += local.length + nameBuf.length + compressed.length;
	}
	const centralSize = central.reduce((sum, part) => sum + part.length, 0);
	const end = Buffer.alloc(22);
	end.writeUInt32LE(0x06054b50, 0);
	end.writeUInt16LE(0, 4);
	end.writeUInt16LE(0, 6);
	end.writeUInt16LE(names.length, 8);
	end.writeUInt16LE(names.length, 10);
	end.writeUInt32LE(centralSize, 12);
	end.writeUInt32LE(offset, 16);
	end.writeUInt16LE(0, 20);
	return Buffer.concat([...chunks, ...central, end]);
}

module.exports = {
	meta,
	PUBLIC_PATHS,
	assertNoPhpFailure,
	gotoPage,
	shareRunUrl,
	openShareRun,
	exerciseControls,
	buildZip,
	buildDeflatedZip,
	sha256Hex
};
