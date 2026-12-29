const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const source = fs.readFileSync('static/js/footage.js', 'utf8');
new vm.Script(source);
const context = vm.createContext({DAY_MS: 86400000, Date, Number, String});
for (const name of ['videoClockMs', 'splitVideoByDay', 'mergeCoverage', 'clockLabel', 'durationLabel']) {
    const start = source.indexOf(`function ${name}(`);
    assert.ok(start >= 0);
    vm.runInContext(source.slice(start, source.indexOf('\n}', start) + 2), context);
}
const video = {start:'2025-02-13 23:59:00', end:'2025-02-14 00:01:00'};
const segments = context.splitVideoByDay(video);
assert.equal(segments.length, 2);
assert.equal(segments[0].day, '2025-02-13');
assert.equal(segments[0].start, 86340000);
assert.equal(segments[0].end, 86400000);
assert.equal(segments[1].day, '2025-02-14');
assert.equal(segments[1].start, 0);
assert.equal(segments[1].end, 60000);
const merged = context.mergeCoverage([{start:0,end:60000},{start:30000,end:90000},{start:120000,end:180000}]);
assert.equal(JSON.stringify(merged), JSON.stringify([{start:0,end:90000},{start:120000,end:180000}]));
assert.equal(context.clockLabel(0), '12:00 AM');
assert.equal(context.clockLabel(6 * 3600000 + 15 * 60000), '6:15 AM');
assert.equal(context.clockLabel(12 * 3600000), '12:00 PM');
assert.equal(context.clockLabel(18 * 3600000 + 30 * 60000), '6:30 PM');
assert.equal(context.clockLabel(86400000), '12:00 AM (next day)');
assert.equal(context.durationLabel(86386), '23 h 59 min');
console.log('PASS: cross-midnight footage and overlapping coverage are counted on the correct days');
