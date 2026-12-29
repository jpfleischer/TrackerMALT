const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.env.EVENT_VIDEO_BEFORE?'validation/event-video-loading-2026-10-20/before.js':'static/js/tracksviewer.js','utf8');
function load(c,name){const i=source.indexOf(`function ${name}(`);assert.ok(i>=0);vm.runInContext(source.slice(source.slice(i-6,i)==='async '?i-6:i,source.indexOf('\n}',i)+2),c);}
let loads=0,plays=0,seekWrites=0,time=0;
const video={dataset:{},style:{},readyState:0,error:null,paused:true,duration:600,
 getAttribute:()=>video.src||null,load(){loads++;this.readyState=0;this.error=null;},pause(){this.paused=true;},play(){plays++;this.paused=false;return Promise.resolve();},get currentTime(){return time;},set currentTime(v){seekWrites++;time=v;}};
const c=vm.createContext({videoPlayer:video,videoPlaceholder:{style:{}},document:{getElementById:()=>({})},stopPlayback(){},activeVideoClockOrigin:null,drawSelectedVideoVehicle(){},displayVideoName:x=>x,formatVideoTime:x=>String(x),updateVideoControls(){}});
load(c,'openProcessedVideo');
c.openProcessedVideo('a.mp4',10);assert.equal(loads,1);video.readyState=1;video.onloadedmetadata();assert.equal(time,10);assert.equal(plays,0);
let started=0;c.openProcessedVideo('a.mp4',20,true,()=>started++,'a.mp4::2');assert.equal(loads,1,'Another event in the same video must retain media buffers');assert.equal(time,20);assert.equal(plays,1);assert.equal(video.dataset.highlightStart,'20');video.onplaying();assert.equal(started,1);assert.equal(video.onplaying,null);
const writes=seekWrites;c.openProcessedVideo('a.mp4',20);assert.equal(seekWrites,writes,'Already positioned video must not seek again');assert.equal(video.dataset.highlightEventKey,'','Ordinary playback must clear event highlight activation');
video.readyState=0;c.openProcessedVideo('a.mp4',30);assert.equal(loads,1,'Changing the requested event during metadata loading must not restart downloading');video.readyState=1;video.onloadedmetadata();assert.equal(time,30);
video.error={code:2};c.openProcessedVideo('a.mp4',40);assert.equal(loads,2,'A failed source must get a fresh load when retried');c.openProcessedVideo('b.mp4',50);assert.equal(loads,3,'A different video must load its own source');
// Starting the map clock from an already-playing event must not force another seek.
Object.assign(c,{playing:false,allTimes:[6000,6100,6200],currentIdx:0,tvPlayButton:{},tvPauseButton:{},tvPlaybackSpeed:{value:'1'},tvTimeline:{},performance:{now:()=>0},setInterval:()=>1,TICK_MS:40});
load(c,'startPlayback');c.activeVideoClockOrigin=0;video.paused=false;time=6.05;const before=seekWrites;c.startPlayback();assert.equal(seekWrites,before);assert.equal(time,6.05);
async function eventOrder(){
 const elements={tvIntersectionId:{value:'6'},tvApproachId:{value:'East'},tvVideo:{value:'a.mp4',options:[{value:'a.mp4',dataset:{approachId:'East'}}],selectedOptions:[{dataset:{recordingStartMs:'1000'}}]},tvVehicleClass:{value:''},tvStartDatetime:{},tvEndDatetime:{},tvWindowSeconds:{},tvEventMessage:{}};
 const calls=[];let release;
 const ctx=vm.createContext({eventOpenVersion:0,brakingEvents:[{intersection_id:'6',approach_id:'East',video:'a.mp4',track_id:2,t_start:8,t_end:9,severity:'mild',created_at:'2026-12-25 00:00:00'}],selectedEventIndex:-1,document:{getElementById:id=>elements[id]},renderEvents(){},loadVideosForIntersection(){throw new Error('Known event inventory must not be reloaded');},eventStartTimestamp:()=>9000,eventTimestamp:()=>9200,toDatetimeInput:x=>String(x),allTimes:[],drawTracks(){},updateSelectedTrackPanel(){},renderTrackTable(){},showMessage(){},displayVideoName:x=>x,startPlayback(){calls.push('play-map');},openProcessedVideo:(...args)=>calls.push(args),loadTracks:()=>new Promise(r=>release=r),URLSearchParams,fetchJson:async()=>({available:false,trajectory:null})});
 if(source.includes('function syncWindowEnd('))for(const name of ['recordingTimestamp','toDatetimeInput','syncWindowEnd'])load(ctx,name);
 load(ctx,'openEvent');const pending=ctx.openEvent(0);assert.equal(calls.length,1);assert.equal(calls[0][0],'a.mp4');assert.equal(calls[0][1],6.5);assert.ok(!calls[0][2],'Buffering may begin before trajectories but must not autoplay');release(true);await pending;assert.equal(calls[1][2],true);assert.equal(calls[1][4],'a.mp4::2');assert.equal(calls[0][1],calls[1][1]);calls[1][3]();assert.equal(ctx.activeVideoClockOrigin,1000);assert.equal(calls[2],'play-map');
 calls.length=0;const canceled=ctx.openEvent(0);++ctx.eventOpenVersion;release(true);await canceled;assert.equal(calls.length,1,'A canceled event may buffer but must never activate playback');
}
eventOrder().then(()=>console.log('PASS: same-video buffers retained; pending loads reused; source retry; one seek; parallel event buffering; existing inventory reused; cancellation stays safe')).catch(e=>{console.error(e);process.exitCode=1;});
