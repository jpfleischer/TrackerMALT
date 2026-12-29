const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.env.EVENT_BOX_BEFORE ? 'validation/event-box-coverage-2026-10-20/before.js' : 'static/js/tracksviewer.js','utf8');
new vm.Script(source);
const calls=[],drawing={setTransform(){},clearRect(){calls.push('clear');},beginPath(){},arc(x,y){calls.push({x,y});},stroke(){calls.push(this.strokeStyle);},moveTo(){},lineTo(){},measureText:()=>({width:100}),strokeRect(...rect){calls.push({rect,color:this.strokeStyle,lineWidth:this.lineWidth});},fillRect(){},fillText(text){calls.push(text);}};
const event={video:'a.mp4',track_id:12,t_start:1.5,t_end:2};
const points=[{t:1000,cam_x:960,cam_y:540},{t:1067,cam_x:990,cam_y:570},{t:2000,cam_x:1100,cam_y:600},{t:8000,cam_x:1100,cam_y:600},{t:9000,cam_x:1100,cam_y:600}];
const context=vm.createContext({brakingEvents:[event],selectedEventIndex:0,selectedTrackId:'a.mp4::12',
 tracksData:[{video:'b.mp4',track_id:12,points:[{t:1000,cam_x:1,cam_y:1}]},{video:'a.mp4',track_id:12,points}],
 videoPlayer:{currentTime:0,readyState:4,seeking:false,style:{display:'block'},dataset:{videoName:'a.mp4',highlightStart:'0',highlightEventKey:'a.mp4::12'},videoWidth:1920,videoHeight:1080},
 videoHighlight:{clientWidth:960,clientHeight:600,width:960,height:600},videoHighlightContext:drawing,
 selectedEventSnapshot:null,lastVideoHighlight:null,videoBoxFrame:{width:0,height:0},videoBoxFrameContext:{drawImage(){},getImageData(){return {}; }},annotatedVehicleBox:()=>({left:400,right:560,top:220,bottom:270}),
 window:{devicePixelRatio:2},document:{getElementById:()=>({selectedOptions:[{value:'a.mp4',dataset:{recordingStartMs:'1000'}}]})},COLOR_SELECTED:'#ef4444'});
const functions=['pointsThrough','eventVehiclePosition','drawSelectedVideoVehicle'];
if(source.includes('function drawSavedEventBox(')) functions.push('drawSavedEventBox');
for(const name of functions){const start=source.indexOf('function '+name+'(');assert.ok(start>=0);vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),context);}
const p=context.eventVehiclePosition(event,context.tracksData,'a.mp4',1000,960,600,1920,1080);
assert.equal(p.x,480);assert.equal(p.y,300,'Contain letterboxing must offset the marker');
assert.equal(context.eventVehiclePosition(event,context.tracksData,'b.mp4',1000,960,600,1920,1080),null,'Track IDs from another video must never match');
assert.equal(context.eventVehiclePosition(event,context.tracksData,'a.mp4',1400,960,600,1920,1080),null,'Hide during observation gaps');
assert.equal(context.eventVehiclePosition(event,context.tracksData,'a.mp4',2200,960,600,1920,1080),null,'Hide after the track exits');
context.drawSelectedVideoVehicle();assert.ok(calls.some(c=>c.color==='#ef4444'&&JSON.stringify(c.rect)==='[400,250,160,50]'));assert.equal(context.videoHighlight.width,1920);
for (const key of ['', undefined, 'b.mp4::12']) {
 calls.length=0;context.videoPlayer.dataset.highlightEventKey=key;context.drawSelectedVideoVehicle();assert.deepEqual(calls,['clear'],'Ordinary browsing/stale selection must never draw a red box');
}
context.videoPlayer.dataset.highlightEventKey='a.mp4::12';
calls.length=0;context.videoPlayer.dataset.highlightStart='';context.drawSelectedVideoVehicle();assert.deepEqual(calls,['clear'],'An empty start must not become zero');context.videoPlayer.dataset.highlightStart='0';
// Half-resolution video analysis: the existing 3px stroke left the painted
// border's 2–3px color/compression fringe visible on either side.
calls.length=0;context.drawSelectedVideoVehicle(0);
assert.equal(calls.find(c=>c.color==='#ef4444').lineWidth,8,'Cover the painted border at the matched frame scale');
context.videoHighlight.clientWidth=1920;context.videoHighlight.clientHeight=1080;
calls.length=0;context.drawSelectedVideoVehicle(0);assert.equal(calls.find(c=>c.color==='#ef4444').lineWidth,16,'Cover the same source border when enlarged');
context.videoHighlight.clientWidth=480;context.videoHighlight.clientHeight=300;
calls.length=0;context.drawSelectedVideoVehicle(0);assert.equal(calls.find(c=>c.color==='#ef4444').lineWidth,4,'Keep a visible cover at small sizes');
context.videoHighlight.clientWidth=960;context.videoHighlight.clientHeight=600;
calls.length=0;context.drawSelectedVideoVehicle(8);assert.deepEqual(calls,['clear'],'Hide more than five seconds after the event ends');
calls.length=0;context.videoPlayer.dataset.highlightStart='1';context.drawSelectedVideoVehicle(0);assert.deepEqual(calls,['clear'],'Hide before the event jump position');context.videoPlayer.dataset.highlightStart='0';
calls.length=0;context.drawSelectedVideoVehicle(7);assert.ok(calls.some(c=>c.color==='#ef4444'),'Include exactly five seconds after the end');
calls.length=0;context.videoPlayer.seeking=true;context.drawSelectedVideoVehicle();assert.deepEqual(calls,['clear']);
context.videoPlayer.seeking=false;context.selectedTrackId='a.mp4::99';context.drawSelectedVideoVehicle();assert.deepEqual(calls,['clear','clear']);
context.selectedTrackId='a.mp4::12';points[0].cam_x=null;assert.equal(context.eventVehiclePosition(event,context.tracksData,'a.mp4',1000,960,600,1920,1080),null);
assert.match(source,/if \(row && !button && !openButton\) \{ openEvent\(Number\(row.dataset.eventIndex\)\); \}/);
assert.match(source,/const COLOR_SELECTED = "#ef4444"/);
const boxContext=vm.createContext({});const start=source.indexOf('function annotatedVehicleBox(');vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),boxContext);
function imageBox(color){const width=200,height=140,data=new Uint8ClampedArray(width*height*4);for(let y=30;y<=110;y++)for(let x=40;x<=140;x++)if(x===40||x===140||y===30||y===110){const i=(y*width+x)*4;data.set([...color,255],i);}return {width,height,data};}
for(const color of [[0,255,0],[255,240,0]]){const image=imageBox(color),box=boxContext.annotatedVehicleBox(image,90,110);assert.ok(box);assert.equal(box.left,40);assert.equal(box.right,140);assert.equal(box.top,30);assert.equal(box.bottom,110);assert.equal(boxContext.annotatedVehicleBox(image,180,110),null);}
assert.equal(boxContext.annotatedVehicleBox({width:200,height:140,data:new Uint8ClampedArray(200*140*4)},90,110),null);
console.log('PASS: painted green/yellow box alignment, red outline, event time limits, identity, letterboxing, HiDPI and missing observations');

// Exercise the shared video-opening function: only the event caller opts in.
points[0].cam_x=960;
Object.assign(context,{stopPlayback(){},activeVideoClockOrigin:null,videoPlaceholder:{style:{}},displayVideoName:x=>x});
context.videoPlayer.load=()=>{};
context.videoPlayer.pause=()=>{};
context.videoPlayer.getAttribute=()=>context.videoPlayer.src || null;
context.videoPlayer.play=()=>Promise.resolve();
context.updateVideoControls=()=>{};context.formatVideoTime=()=>'';
const openStart=source.indexOf('function openProcessedVideo(');
vm.runInContext(source.slice(openStart,source.indexOf('\n}',openStart)+2),context);
context.openProcessedVideo('a.mp4',0,false,null,'a.mp4::12');
assert.equal(context.videoPlayer.dataset.highlightEventKey,'a.mp4::12');
calls.length=0;context.drawSelectedVideoVehicle();assert.ok(calls.some(c=>c.color==='#ef4444'));
context.openProcessedVideo('a.mp4');
calls.length=0;context.drawSelectedVideoVehicle();assert.deepEqual(calls,['clear']);
assert.equal(context.videoPlayer.dataset.highlightEventKey,'');
context.openProcessedVideo('a.mp4',0);
calls.length=0;context.drawSelectedVideoVehicle();assert.deepEqual(calls,['clear'],'A normal seek must not activate the event overlay');
console.log('PASS: explicit event activation; ordinary playback and seeks clear red boxes');

context.videoPlayer.load=()=>{
 assert.equal(typeof context.videoPlayer.onloadedmetadata,'function');
 assert.equal(typeof context.videoPlayer.onerror,'function');
};
context.openProcessedVideo('a.mp4');
for(const code of [undefined,1]){
 context.videoPlayer.error=code?{code}:null;
 context.videoPlayer.onerror();
 assert.equal(context.videoPlayer.style.display,'block','Canceled/reset loads must not hide the new video');
}
for(const [code,reason] of [[2,'download was interrupted'],[3,'could not decode'],[4,'unavailable or unsupported']]){
 context.videoPlayer.error={code};context.videoPlayer.onerror();
 assert.ok(context.videoPlaceholder.textContent.includes(reason));
 assert.ok(!context.videoPlaceholder.textContent.includes('_track_smooth.mp4 file is not available'));
}
context.openProcessedVideo('a.mp4');const oldError=context.videoPlayer.onerror;
context.openProcessedVideo('b.mp4');context.videoPlayer.error={code:2};oldError();
assert.equal(context.videoPlayer.style.display,'block','Old video callbacks must not hide the newly selected video');
console.log('PASS: canceled/stale loads ignored; network, decode and unsupported-source errors distinguished');

// Map timer redraws must not duplicate the decoded-frame video scan.
const savedDraw=context.drawSelectedVideoVehicle;let scans=0;
Object.assign(context,{drawSelectedVideoVehicle:()=>scans++,ctx:null,orthoImage:null});
const tracksStart=source.indexOf('function drawTracks(');
vm.runInContext(source.slice(tracksStart,source.indexOf('\n}',tracksStart)+2),context);
context.videoPlayer.requestVideoFrameCallback=()=>{};context.videoPlayer.paused=false;
context.drawTracks();assert.equal(scans,0,'Playing video already gets a decoded-frame callback');
context.videoPlayer.paused=true;context.drawTracks();assert.equal(scans,1,'Paused selection changes still redraw immediately');
context.videoPlayer.paused=false;delete context.videoPlayer.requestVideoFrameCallback;
context.drawTracks();assert.equal(scans,2,'Older browsers retain the timer fallback');
context.drawSelectedVideoVehicle=savedDraw;
console.log('PASS: video frame scanning occurs once per decoded-frame callback; pause and legacy fallback preserved');

// Brief painted-border dropouts follow this track, without indefinite stale boxes.
points[0].cam_x=960;
context.videoPlayer.error=null;context.videoPlayer.dataset={videoName:'a.mp4',highlightStart:'0',highlightEventKey:'a.mp4::12'};
context.videoPlayer.currentTime=0;context.videoPlayer.readyState=4;context.videoPlayer.seeking=false;context.videoPlayer.style.display='block';context.selectedTrackId='a.mp4::12';context.lastVideoHighlight=null;
const matched=context.annotatedVehicleBox;
context.annotatedVehicleBox=()=>({left:400,right:560,top:220,bottom:270});
context.drawSelectedVideoVehicle(0);
context.annotatedVehicleBox=()=>null;calls.length=0;
context.drawSelectedVideoVehicle(.067);assert.ok(calls.some(c=>c.color==='#ef4444'),'Brief outline dropout should follow the same observed vehicle');
const moved=calls.find(c=>c.color==='#ef4444').rect;assert.equal(moved[0],415);assert.equal(moved[1],265);
calls.length=0;context.drawSelectedVideoVehicle(.201);assert.deepEqual(calls,['clear'],'Never extend a hold by repeatedly reusing it');
context.annotatedVehicleBox=matched;context.drawSelectedVideoVehicle(0);
context.videoPlayer.seeking=true;context.drawSelectedVideoVehicle(0);assert.equal(context.lastVideoHighlight,null,'Seeking discards previous box');
context.videoPlayer.seeking=false;context.annotatedVehicleBox=()=>null;calls.length=0;context.drawSelectedVideoVehicle(.067);assert.deepEqual(calls,['clear']);
context.annotatedVehicleBox=matched;context.drawSelectedVideoVehicle(0);context.videoPlayer.dataset.highlightEventKey='';context.drawSelectedVideoVehicle(0);assert.equal(context.lastVideoHighlight,null,'Ordinary browsing clears held event boxes');
console.log('PASS: short border dropouts follow recorded vehicle motion; timeout, seek and ordinary browsing clear the hold');
