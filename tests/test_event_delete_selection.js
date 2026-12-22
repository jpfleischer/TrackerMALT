const assert = require('node:assert/strict'), fs=require('node:fs'), vm=require('node:vm');
const source=fs.readFileSync(process.argv[2] || 'static/js/tracksviewer.js','utf8');
const start=source.indexOf('async function deleteEvent(');
assert.ok(start>=0);
function setup() {
 const events=[1,2,3].map(track_id=>({intersection_id:'6',approach_id:'East_Bound',video:'a.mp4',track_id,t_start:track_id,t_end:track_id+1,created_at:'2026-10-23'}));
 const requests=[],opened=[],messages=[],elements={};
 const c=vm.createContext({URLSearchParams,brakingEvents:events,selectedEventIndex:0,eventsLoadVersion:0,
  window:{confirm:()=>true},fetchJson:(url,options)=>new Promise((resolve,reject)=>requests.push({url,options,resolve,reject})),
  renderEvents(){},document:{getElementById:id=>elements[id]??={}},
  showMessage:(...args)=>messages.push(args),openEvent:async index=>opened.push(c.brakingEvents[index].track_id)});
 vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),c);
 return {c,events,requests,opened,messages};
}
(async()=>{
 // Replacing the visible list while an old deletion is pending must be untouched.
 {
  const {c,requests,opened,messages}=setup();const pending=c.deleteEvent(0);
  c.brakingEvents=[{track_id:99}];c.selectedEventIndex=0;c.eventsLoadVersion++;
  requests[0].resolve({});await pending;
  assert.equal(c.brakingEvents.length,1,'A stale delete must not remove a new selection row');
  assert.equal(c.brakingEvents[0].track_id,99);assert.deepEqual(opened,[]);assert.deepEqual(messages,[]);
 }
 // Sorting is allowed during deletion; remove the requested object at its current index.
 {
  const {c,events,requests,opened}=setup();const selected=events[0];const pending=c.deleteEvent(0);
  events.reverse();c.selectedEventIndex=events.indexOf(selected);
  requests[0].resolve({});await pending;
  assert.deepEqual(Array.from(c.brakingEvents,e=>e.track_id),[3,2]);
  assert.deepEqual(opened,[2]);
  assert.equal(new URL(requests[0].url,'http://example.test').searchParams.get('track_id'),'1');
  assert.equal(requests[0].options.method,'DELETE');
 }
 // Opening another event while deleting must preserve it and not restart playback.
 {
  const {c,requests,opened}=setup();const pending=c.deleteEvent(0);
  c.selectedEventIndex=2;requests[0].resolve({});await pending;
  assert.equal(c.brakingEvents[c.selectedEventIndex].track_id,3);assert.deepEqual(opened,[]);
 }
 // Deleting an unselected row must preserve the current selected event.
 {
  const {c,requests,opened}=setup();c.selectedEventIndex=2;const pending=c.deleteEvent(1);
  requests[0].resolve({});await pending;
  assert.equal(c.brakingEvents[c.selectedEventIndex].track_id,3);assert.deepEqual(opened,[]);
 }
 // Normal selected-event deletion advances to the next event.
 {
  const {c,requests,opened}=setup();const pending=c.deleteEvent(0);
  requests[0].resolve({});await pending;assert.deepEqual(opened,[2]);
 }
 // Stale failures must not overwrite a newer selection's message.
 {
  const {c,requests,messages}=setup();const pending=c.deleteEvent(0);
  c.eventsLoadVersion++;requests[0].reject(Error('old failure'));await pending;
  assert.deepEqual(messages,[]);assert.equal(c.brakingEvents.length,3);
 }
 // Current failures keep every row and report the error.
 {
  const {c,requests,messages}=setup();const pending=c.deleteEvent(0);
  requests[0].reject(Error('current failure'));await pending;
  assert.equal(c.brakingEvents.length,3);assert.equal(messages[0][1],'current failure');
 }
 console.log('PASS: asynchronous event deletion preserves identity, selection, sorting, playback and current-context errors.');
})().catch(error=>{console.error(error);process.exitCode=1;});
