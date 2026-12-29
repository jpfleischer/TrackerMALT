const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/tracksviewer.js','utf8');
const container = {innerHTML:''};
const context = vm.createContext({document:{getElementById:()=>container},
    brakingEvents:[{track_id:7,avg_decel:10,dv:2,a_min:-5,severity:'mild'},
                   {track_id:8,avg_decel:2,dv:1,a_min:-6,severity:'mild'},
                   {track_id:9,avg_decel:null,dv:null,a_min:null,severity:'mild'}],
    selectedEventIndex:0,eventSortKey:'event_ts',eventSortDirection:'asc',
    escapeHtml:value=>String(value??''),displayVideoName:value=>value||''});
for (const name of ['eventMetric','eventSourceClass','renderEvents','sortEvents']) {
    const start=source.indexOf('function '+name+'(');assert.ok(start>=0);
    vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),context);
}
context.renderEvents();
assert.match(container.innerHTML,/Avg\. decel \(m\/s²\)/);
assert.match(container.innerHTML,/Radial decel \(m\/s²\)/);
assert.match(container.innerHTML,/Speed loss \(m\/s\)/);
assert.match(container.innerHTML,/<td>2.00<\/td><td>10.00<\/td><td>-5.00<\/td>/);
assert.match(container.innerHTML,/not the severity metric/);
assert.match(container.innerHTML,/<td>—<\/td><td>—<\/td><td>—<\/td>/);
assert.doesNotMatch(container.innerHTML,/NaN/);
context.sortEvents('avg_decel');
assert.deepEqual(Array.from(context.brakingEvents,e=>e.track_id),[9,8,7]);
assert.equal(context.selectedEventIndex,2,'Sorting preserves the selected vehicle event');
context.sortEvents('avg_decel');
assert.deepEqual(Array.from(context.brakingEvents,e=>e.track_id),[7,8,9]);
assert.equal(context.eventMetric(undefined),'—');
assert.equal(context.eventMetric(0),'0.00');
console.log('PASS: braking metric units, average versus radial meaning, missing values, numeric sorting and event selection');
