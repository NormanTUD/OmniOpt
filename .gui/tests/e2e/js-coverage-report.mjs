import fs from 'fs';
import path from 'path';

const args = Object.fromEntries(process.argv.slice(2).map((a) => {
	const m = a.match(/^--([^=]+)=(.*)$/);
	return m ? [m[1], m[2]] : [a.replace(/^--/, ''), '1'];
}));
const dir = args.dir || 'e2e-artifacts/js-coverage';
const summaryFile = args.summary || path.join(path.dirname(dir), 'js-coverage-summary.md');
const jsonFile = args.json || path.join(path.dirname(dir), 'js-coverage.json');

const files = new Map();
function addRanges(list, ranges) {
	for (const r of ranges || []) list.push({ start: Number(r.start || 0), end: Number(r.end || 0) });
}
function collectFunctions(fns, out) {
	for (const fn of fns || []) {
		addRanges(out, fn.ranges || []);
		if (fn.children && fn.children.length) collectFunctions(fn.children, out);
	}
}
if (fs.existsSync(dir)) {
	for (const f of fs.readdirSync(dir).filter((x) => x.endsWith('.json'))) {
		let data;
		try { data = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')); } catch (e) { continue; }
		for (const entry of data.entries || []) {
			let url;
			try { url = new URL(entry.url); } catch (e) { continue; }
			const p = url.pathname.replace(/^\/+/, '');
			if (!(p.startsWith('js/') || /^[^/]+\.js$/.test(p))) continue;
			if (p === 'e2e_test_mode.js' || p.startsWith('tests/')) continue;
			if (!files.has(p)) files.set(p, { source: entry.source || '', ranges: [] });
			const rec = files.get(p);
			if (!rec.source && entry.source) rec.source = entry.source;
			collectFunctions(entry.functions, rec.ranges);
		}
	}
}
let totalBytes = 0;
let coveredBytes = 0;
const rows = [];
for (const [file, rec] of [...files.entries()].sort()) {
	const len = Buffer.byteLength(rec.source, 'utf8');
	const merged = [];
	for (const r of rec.ranges.sort((a, b) => a.start - b.start || a.end - b.end)) {
		if (r.end <= r.start) continue;
		if (!merged.length || r.start > merged[merged.length - 1].end) merged.push({ start: r.start, end: r.end });
		else merged[merged.length - 1].end = Math.max(merged[merged.length - 1].end, r.end);
	}
	const covered = Math.min(len, merged.reduce((s, r) => s + (Math.min(r.end, len) - Math.min(Math.max(r.start, 0), len)), 0));
	totalBytes += len;
	coveredBytes += covered;
	rows.push({ file, total: len, covered, percent: len ? (100 * covered / len) : 100 });
}
const overall = totalBytes ? (100 * coveredBytes / totalBytes) : 0;
const summary = [
	'', '## Browser JS coverage (Playwright)', '',
	`**Overall first-party JS coverage: ${overall.toFixed(1)}%** (${coveredBytes} of ${totalBytes} bytes in ${rows.length} files)`, '',
	'| File | Coverage | Covered / Total |', '|---|---:|---:|',
	...rows.map((r) => `| \`${r.file}\` | ${r.percent.toFixed(1)}% | ${r.covered} / ${r.total} |`),
	''
].join('\n');
fs.mkdirSync(path.dirname(summaryFile), { recursive: true });
fs.writeFileSync(summaryFile, summary);
fs.writeFileSync(jsonFile, JSON.stringify({ overall, totalBytes, coveredBytes, files: rows }, null, 2));
console.log(summary);
