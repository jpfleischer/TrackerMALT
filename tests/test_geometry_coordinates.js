const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/geometry.js', 'utf8');
const start = source.indexOf('function handleCanvasClick(');
const context = vm.createContext({
    geometryImage: {}, currentMode: 'stopbar', stopbarPoints: [], dividerPoints: [],
    scaleX: .25, scaleY: .2,
    canvas: {width: 200, height: 160,
        getBoundingClientRect: () => ({left: 10, top: 20, width: 100, height: 80})},
    updateUI() {}, drawCanvas() {},
});
vm.runInContext(source.slice(start, source.indexOf('\n}', start) + 2), context);
context.handleCanvasClick({clientX: 42.2, clientY: 37.8});
assert.equal(context.stopbarPoints[0].fullX, 258);
assert.equal(context.stopbarPoints[0].fullY, 178);
context.currentMode = 'divider';
context.handleCanvasClick({clientX: 66.7, clientY: 75.1});
assert.equal(context.dividerPoints[0].fullX, 454);
assert.equal(context.dividerPoints[0].fullY, 551);
assert.equal(context.stopbarPoints.length, 1);
console.log('Geometry clicks round once in full-resolution pixels.');
