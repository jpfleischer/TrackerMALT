const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/tracksviewer.js', 'utf8');
const context = vm.createContext({orthoMeterCoordinates:true,orthoWorldProjectionSafe:true,
    orthoTransform:[2,0,100,0,-2,200],orthoScaleX:.5,orthoScaleY:.5,
    orthoDisplayWidth:50,orthoFullWidth:100});
for (const name of ['mapMeterToCanvas','trackPointToCanvas']) {
    const start = source.indexOf('function '+name+'(');
    assert.ok(start>=0);
    vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),context);
}
const point = {x:120,y:160,px_x:999,px_y:888};
let mapped = context.trackPointToCanvas(point);
assert.equal(mapped.x,5);
assert.equal(mapped.y,10);
// Metre-normalized affine for a raster stored in international feet.
context.orthoTransform=[.6096,0,30.48,0,-.6096,60.96];
mapped=context.trackPointToCanvas({x:36.576,y:48.768,px_x:999,px_y:888});
assert.ok(Math.abs(mapped.x-5)<1e-9);
assert.ok(Math.abs(mapped.y-10)<1e-9);
context.orthoMeterCoordinates=false;
mapped=context.trackPointToCanvas(point);
assert.equal(mapped.x,499.5);
assert.equal(mapped.y,444);
console.log('PASS: world coordinates override stale image pixels; metre/feet conversion and legacy fallback');

// Hit testing must use the same fallback that drew this legacy pixel-only track.
let click,selected;
Object.assign(context,{canvas:{addEventListener(_,fn){click=fn;},getBoundingClientRect:()=>({left:0,top:0,width:100,height:100}),width:100,height:100},tracksData:[{_key:'clip::1',points:[{px_x:20,px_y:40}]}],allTimes:[1000],playbackTimestamp:()=>1000,visiblePointEnd:()=>1,selectTrack:key=>selected=key});
const clickStart=source.indexOf('if (canvas) {\n    canvas.addEventListener("click"');
vm.runInContext(source.slice(clickStart,source.indexOf('\n\nif (tvTimeline)',clickStart)),context);
click({clientX:10,clientY:20});assert.equal(selected,'clip::1','A track drawn from stored pixels must also be clickable at those pixels');
console.log('PASS: map clicks select tracks at their rendered legacy pixel coordinates');
