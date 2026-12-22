const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/tracksviewer.js','utf8');
const elements = {tvVideo:{selectedOptions:[{value:'clip',dataset:{firstTimestamp:'2025-02-13 08:49:47.000',lastTimestamp:'2025-02-13 09:13:35.000'}}]},tvStartDatetime:{value:''},tvEndDatetime:{value:''},tvWindowSeconds:{value:'60'}};
let tick, clock=0;
const context=vm.createContext({document:{getElementById:id=>elements[id]},performance:{now:()=>clock},
    playing:false,activeVideoClockOrigin:null,tvPlayButton:{},tvPauseButton:{},tvPlaybackSpeed:{value:'1'},tvTimeline:{},
    allTimes:[1000,1067,1133,1200,1267,1333,1400,1467,1533,1600],currentIdx:0,TICK_MS:40,
    drawTracks(){},updateSelectedTrackPanel(){},stopPlayback(){},setInterval(fn){tick=fn;return 1;}});
function load(name){const start=source.indexOf('function '+name+'(');assert.ok(start>=0);vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),context);}
for(const name of ['pointsThrough','visiblePointEnd','recordingTimestamp','toDatetimeInput','syncWindowEnd','selectVideoWindow','startPlayback'])load(name);
context.selectVideoWindow();
assert.equal(elements.tvWindowSeconds.value,'1429');
assert.equal(elements.tvStartDatetime.value,'2025-02-13T08:49:47.000');
assert.ok(new Date(elements.tvEndDatetime.value)>new Date('2025-02-13T09:13:35'));
const points=[{t:1000},{t:1100}];
assert.equal(context.visiblePointEnd(points,999),0);
assert.equal(context.visiblePointEnd(points,1100),2);
assert.equal(context.visiblePointEnd(points,2101),0);
assert.equal(context.visiblePointEnd([],1000),0);
context.startPlayback();
clock=40;tick();assert.equal(context.currentIdx,0,'15 fps data must not advance a frame after only 40 ms');
clock=80;tick();assert.equal(context.currentIdx,1);
clock=400;tick();assert.equal(context.currentIdx,6,'1x playback uses elapsed time');
console.log('PASS: full-video range, expired-track filtering, and timestamp-based playback');
