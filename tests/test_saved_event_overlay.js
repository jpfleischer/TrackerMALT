const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const source = fs.readFileSync('static/js/tracksviewer.js', 'utf8');
const start = source.indexOf('function drawSavedEventPosition(');
const draw = source.slice(start, source.indexOf('\n}', start) + 2);
const boxStart = source.indexOf('function drawSavedEventBox(');
const drawBox = source.slice(boxStart, source.indexOf('\n}', boxStart) + 2);
const marks = [];
const canvas = {
    beginPath() {}, moveTo(x, y) { marks.push(['move', x, y]); },
    lineTo(x, y) { marks.push(['line', x, y]); }, stroke() {}, fill() {},
    arc(x, y) { marks.push(['point', x, y]); }, fillText() {},
    strokeRect(x, y, w, h) { marks.push(['box', x, y, w, h]); },
};
const context = vm.createContext({videoPlayer:{videoWidth:1920, videoHeight:1080}, Math, Number,
    COLOR_SELECTED:'#ef4444'});
vm.runInContext(`${draw}\n${drawBox}`, context);
const snapshot = {schema:1, source:'cotracker3', fps:10, frame_width:1920, frame_height:1080,
    points:[[10,1,960,540,1,2],[11,1.1,970,540,1.5,2],[13,1.3,990,540,3,2]]};
context.drawSavedEventPosition(canvas, snapshot, 1.1, 960, 600);
assert.ok(marks.some(mark => mark[0] === 'point' && mark[1] === 485 && mark[2] === 300));
marks.length = 0;
context.drawSavedEventPosition(canvas, snapshot, 1.2, 960, 600);
assert.equal(marks.length, 0, 'Missing frames must not receive an invented point');
context.drawSavedEventPosition(canvas, snapshot, 1.3, 960, 600);
assert.ok(marks.some(mark => mark[0] === 'point' && mark[1] === 495));
assert.ok(!marks.some(mark => mark[0] === 'line' && mark[1] === 495), 'A trail must not bridge an occlusion');
marks.length = 0;
const withBoxes = {...snapshot, boxes:[[11,100,200,300,400]]};
assert.equal(context.drawSavedEventBox(canvas, withBoxes, 1.1, 960, 600), true);
assert.deepEqual(marks[0], ['box', 50, 130, 100, 100]);
marks.length = 0;
assert.equal(context.drawSavedEventBox(canvas, withBoxes, 1.2, 960, 600), true);
assert.equal(marks.length, 0, 'Missing box frames must not trigger image search or interpolation');
assert.equal(context.drawSavedEventBox(canvas, snapshot, 1.1, 960, 600), false,
    'Legacy snapshots retain the existing video-frame fallback');
console.log('PASS: event positions and exact saved boxes align with letterboxing and gaps');
