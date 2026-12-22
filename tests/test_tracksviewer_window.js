const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/tracksviewer.js','utf8');
const html = fs.readFileSync('static/pages/tracksviewer.html','utf8');
const base = Date.parse('2025-02-15T15:36:37Z');
function makeContext() {
    const option = {value:'clip',dataset:{approachId:'East_Bound',recordingStartMs:String(base),
        firstTimestamp:'2025-02-15 15:36:37.000',lastTimestamp:'2025-02-15 15:55:33.000'}};
    const elements = {
        tvVideo:{value:'clip',options:[option],selectedOptions:[option]},
        tvIntersectionId:{value:'6'},tvApproachId:{value:'East_Bound'},
        tvStartDatetime:{value:'2025-02-15T15:36:37',addEventListener(){}},
        tvEndDatetime:{value:''},tvWindowSeconds:{value:'1137',addEventListener(){}},
        tvVehicleClass:{value:''},tvExportScope:{textContent:''},tvEventMessage:{},
    };
    const event = {intersection_id:'6',approach_id:'East_Bound',video:'clip',track_id:234,
        event_ts:'2025-02-15 15:39:41.133',t_start:183.933333,t_end:184.333333,severity:'mild'};
    const context = vm.createContext({Date,URLSearchParams,document:{getElementById:id=>elements[id]},
        window:{location:{}},eventOpenVersion:0,selectedEventIndex:-1,brakingEvents:[event],
        allTimes:[base+179000,base+183000,base+184000],currentIdx:0,
        activeVideoClockOrigin:null,renderEvents(){},loadVideosForIntersection:async()=>{},
        loadApproachesForIntersection:async()=>{},loadTracks:async()=>{context.loads++;return true;},loads:0,
        drawTracks(){},updateSelectedTrackPanel(){},renderTrackTable(){},startPlayback(){},showMessage(){},
        openProcessedVideo(name,seconds){context.seek=seconds;},tvLoadMessage:{}});
    for (const name of ['recordingTimestamp','formatRecordingTime','toDatetimeInput','syncWindowEnd',
        'selectVideoWindow','eventTimestamp','eventStartTimestamp','openEvent','displayVideoName','exportAllTracks']) {
        const a=source.indexOf('async function '+name+'(');
        const start=a>=0?a:source.indexOf('function '+name+'(');
        assert.ok(start>=0,name);
        vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),context);
    }
    return {context,elements,event};
}
(async()=>{
    let {context,elements}=makeContext();
    await context.openEvent(0);
    assert.equal(elements.tvStartDatetime.value,'2025-02-15T15:36:37');
    assert.equal(elements.tvWindowSeconds.value,'1137');
    assert.equal(elements.tvEndDatetime.value,'2025-02-15T15:55:34');
    assert.equal(context.seek,182.433333);
    context.exportAllTracks();
    const url=new URL(context.window.location.href,'http://example.test');
    assert.equal(url.searchParams.get('full_video'),'true');
    assert.equal(url.searchParams.get('video'),'clip');
    assert.ok(!url.searchParams.has('start_datetime'));
    assert.ok(!url.searchParams.has('end_datetime'));
    assert.ok(!url.searchParams.has('vehicle_class'));
    for (const duration of ['60','20']) {
        ({context,elements}=makeContext());elements.tvWindowSeconds.value=duration;
        await context.openEvent(0);
        assert.equal(elements.tvWindowSeconds.value,duration);
        assert.equal(elements.tvStartDatetime.value,'2025-02-15T15:39:36');
    }
    ({context,elements}=makeContext());elements.tvVideo.value='other';elements.tvWindowSeconds.value='20';
    await context.openEvent(0);
    assert.equal(elements.tvWindowSeconds.value,'20','Opening an event from another video must preserve window seconds');
    assert.equal(elements.tvStartDatetime.value,'2025-02-15T15:39:36');
    elements.tvVehicleClass.value='7';
    const currentStart=elements.tvStartDatetime.value;
    context.exportAllTracks();
    const fullURL=new URL(context.window.location.href,'http://example.test');
    assert.equal(fullURL.searchParams.get('full_video'),'true');
    assert.ok(!fullURL.searchParams.has('vehicle_class'));
    assert.equal(elements.tvWindowSeconds.value,'20');
    assert.equal(elements.tvStartDatetime.value,currentStart);
    elements.tvVideo.value='';context.window.location.href='unchanged';
    context.exportAllTracks();assert.equal(context.window.location.href,'unchanged');
    assert.ok(!html.includes('tvFullVideoButton'));
    assert.ok(!source.includes('tvFullVideoButton'));
    assert.match(html,/>Export CSV<\/button>/);
    assert.match(html,/Export all saved events for the selected video/);
    assert.ok(!html.includes('tvExportScope'));
    assert.ok(!source.includes('tvExportScope'));
    assert.ok(!source.includes('document.querySelector(".source-note").textContent'));
    console.log('PASS: event navigation preserves full/custom scope; cross-video events preserve duration; CSV exports the full selected video.');
})().catch(error=>{console.error(error);process.exitCode=1;});
