const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.env.EVENT_SEEK_BEFORE?'validation/event-seek-2026-10-22/before-tracksviewer.js':process.env.EVENT_PLAYBACK_BEFORE?'validation/event-playback-controls-2026-10-22/before-tracksviewer.js':'static/js/tracksviewer.js','utf8');
class Target {
 constructor(){this.listeners={};this.disabled=false;}
 addEventListener(name,fn){(this.listeners[name]??=[]).push(fn);}
 emit(name){this['on'+name]?.();for(const fn of this.listeners[name]||[])fn();}
 click(){if(!this.disabled)this.emit('click');}
}
const elements=Object.fromEntries(['tvVideoPlayButton','tvVideoPauseButton','tvPlayButton','tvPauseButton','tvVideoTimeline','tvVideoTime','tvVideoStatus'].map(id=>[id,new Target()]));
for(const id of ['tvVideoPlayButton','tvVideoPauseButton','tvVideoTimeline'])elements[id].disabled=true;
const video=new Target();let time=0,seeks=0,failPlay=false;
Object.assign(video,{dataset:{},style:{},paused:true,readyState:0,duration:NaN,error:null,
 getAttribute:()=>video.src||null,
 load(){this.readyState=0;this.duration=NaN;this.paused=true;this.error=null;this.emit('emptied');},
 play(){if(failPlay)return Promise.reject(new Error('playback failed'));this.paused=false;return Promise.resolve().then(()=>{if(!this.paused){this.emit('play');this.emit('playing');}});},
 pause(){if(!this.paused){this.paused=true;this.emit('pause');}}
});
Object.defineProperty(video,'currentTime',{get:()=>time,set:value=>{time=value;seeks++;}});
const timers=new Set();let interval=0,tick;
const c=vm.createContext({videoPlayer:video,videoPlaceholder:{style:{}},videoHighlight:null,
 videoPlayButton:elements.tvVideoPlayButton,videoPauseButton:elements.tvVideoPauseButton,
 videoTimeline:elements.tvVideoTimeline,tvPlayButton:elements.tvPlayButton,tvPauseButton:elements.tvPauseButton,
 tvTimeline:{},tvPlaybackSpeed:{value:'1'},activeVideoClockOrigin:null,allTimes:[1000,1067,1133,2000],currentIdx:0,playing:false,playInterval:null,
 performance:{now:()=>0},TICK_MS:40,setInterval:fn=>{tick=fn;timers.add(++interval);return interval;},clearInterval:id=>timers.delete(id),
 document:{getElementById:id=>elements[id]},displayVideoName:x=>x,drawSelectedVideoVehicle(){},drawTracks(){},updateSelectedTrackPanel(){},
 URLSearchParams,fetchJson:async()=>({available:false,trajectory:null})
});
function load(name){const i=source.indexOf('function '+name+'(');assert.ok(i>=0);vm.runInContext(source.slice(source.slice(i-6,i)==='async '?i-6:i,source.indexOf('\n}',i)+2),c);}
for(const name of ['formatVideoTime','updateVideoControls','openProcessedVideo','startPlayback','stopPlayback','syncMapToVideo'])load(name);
const controlsStart=source.indexOf('videoPlayButton?.addEventListener(');
vm.runInContext(source.slice(controlsStart,source.indexOf('document.getElementById("tvLoadEventsButton")',controlsStart)),c);
const mapStart=source.indexOf('if (tvPlayButton) {');vm.runInContext(source.slice(mapStart,source.indexOf('if (tvResetButton)',mapStart)),c);

async function checks(){
 const flush=async()=>{await Promise.resolve();await Promise.resolve();};
 const option={value:'a.mp4',dataset:{approachId:'East',recordingStartMs:'1000'}};
 Object.assign(elements,{tvIntersectionId:{value:'6'},tvApproachId:{value:'East'},tvVideo:{value:'a.mp4',options:[option],selectedOptions:[option]},tvVehicleClass:{value:''},tvStartDatetime:{},tvEndDatetime:{},tvWindowSeconds:{},tvEventMessage:{}});
 elements.tvVideo.options.push({value:'b.mp4',dataset:{approachId:'East',recordingStartMs:'50000'}});
 Object.defineProperty(elements.tvVideo,'selectedOptions',{get(){return this.options.filter(option=>option.value===this.value);}});
 let release;
 Object.assign(c,{eventOpenVersion:0,brakingEvents:[{intersection_id:'6',approach_id:'East',video:'a.mp4',track_id:2,t_start:8,t_end:9,severity:'mild'},{intersection_id:'6',approach_id:'East',video:'a.mp4',track_id:3,t_start:12,t_end:13,severity:'moderate'},{intersection_id:'6',approach_id:'East',video:'b.mp4',track_id:4,t_start:8,t_end:9,severity:'mild'}],selectedEventIndex:-1,selectedTrackId:null,
 renderEvents(){},renderTrackTable(){},showMessage(){},eventStartTimestamp:e=>Number(elements.tvVideo.selectedOptions[0].dataset.recordingStartMs)+e.t_start*1000,eventTimestamp:e=>Number(elements.tvVideo.selectedOptions[0].dataset.recordingStartMs)+e.t_start*1000,toDatetimeInput:x=>String(x),
 loadTracks:()=>new Promise(resolve=>release=()=>{const origin=Number(elements.tvVideo.selectedOptions[0].dataset.recordingStartMs);c.allTimes=[6,6.5,7,7.5,8,8.5,9,10,11,12,13,14].map(t=>origin+t*1000);resolve(true);})});
 if(source.includes('function syncWindowEnd('))for(const name of ['recordingTimestamp','toDatetimeInput','syncWindowEnd'])load(name);
 load('openEvent');
 // The actual event selection buffers video while trajectories are pending.
 let opening=c.openEvent(0);video.duration=600;video.readyState=4;video.emit('loadedmetadata');
 assert.equal(video.currentTime,6.5);elements.tvVideoPlayButton.click();await flush();time=7.;elements.tvVideoPauseButton.click();
 assert.equal(video.paused,true);release();await opening;await flush();
 assert.equal(video.paused,true,'Finishing trajectory loading must honor the user pause');
 assert.equal(video.currentTime,7.,'Event activation must preserve the deliberately paused frame');
 assert.equal(video.dataset.highlightEventKey,'a.mp4::2');assert.equal(c.selectedTrackId,'a.mp4::2');
 // Both video and map buttons must work for this paused event selection.
 const pausedTime=video.currentTime;elements.tvPlayButton.click();await flush();
 assert.equal(video.paused,false,'Map Play must start the selected event video');assert.equal(c.playing,true);
 assert.equal(video.currentTime,pausedTime);assert.equal(c.activeVideoClockOrigin,1000);
 time=7.08;c.syncMapToVideo();elements.tvPauseButton.click();assert.equal(video.paused,true);assert.equal(c.playing,false);assert.equal(timers.size,0);
 elements.tvVideoPlayButton.click();await flush();assert.equal(c.playing,true);assert.equal(video.currentTime,7.08);elements.tvVideoPauseButton.click();assert.equal(c.playing,false);
 // Selecting another event remains an explicit new playback request.
 opening=c.openEvent(1);release();await opening;await flush();assert.equal(video.paused,false);assert.equal(video.currentTime,10.5);assert.equal(video.dataset.highlightEventKey,'a.mp4::3');assert.equal(c.selectedTrackId,'a.mp4::3');
 elements.tvVideoPauseButton.click();
 // The first response after a rapid second selection must not activate itself.
 const first=c.openEvent(0);const staleRelease=release;const second=c.openEvent(1);const latestRelease=release;
 staleRelease();await first;assert.equal(video.dataset.highlightEventKey,'','Stale event must not activate a highlight or autoplay');
 latestRelease();await second;await flush();assert.equal(video.dataset.highlightEventKey,'a.mp4::3');assert.equal(video.currentTime,10.5);
 elements.tvVideoPauseButton.click();
 // A different recording must get its own source and recording clock.
 opening=c.openEvent(2);video.duration=600;video.readyState=4;video.emit('loadedmetadata');release();await opening;await flush();
 assert.equal(video.dataset.videoName,'b.mp4');assert.equal(video.dataset.highlightEventKey,'b.mp4::4');assert.equal(c.activeVideoClockOrigin,50000);assert.equal(video.currentTime,6.5);
 elements.tvVideoPauseButton.click();assert.equal(c.playing,false);elements.tvPlayButton.click();await flush();assert.equal(video.paused,false);assert.equal(c.playing,true);elements.tvPauseButton.click();
 // Manual video seeking during event trajectory loading must survive activation.
 opening=c.openEvent(0);video.duration=600;video.readyState=4;video.emit('loadedmetadata');elements.tvVideoTimeline.value='200';elements.tvVideoTimeline.emit('input');
 assert.equal(video.currentTime,120);release();await opening;await flush();
 assert.equal(video.currentTime,120,'Finishing event loading must not undo a manual forward seek');
 assert.equal(c.playing,true);tick();assert.equal(video.paused,false,'Passing the loaded trajectory window must not stop video playback');assert.equal(video.currentTime,120);
 // Seek outside either end of the trajectory window, pause, and resume from
 // each chosen position with both sets of controls, without a hidden restart.
 for(const slider of ['300','0']){
  elements.tvVideoTimeline.value=slider;elements.tvVideoTimeline.emit('input');const chosen=Number(slider)/1000*video.duration;
  video.emit('timeupdate');tick();elements.tvVideoPauseButton.click();elements.tvVideoPlayButton.click();await flush();assert.equal(video.currentTime,chosen);
  elements.tvPauseButton.click();elements.tvPlayButton.click();await flush();assert.equal(video.currentTime,chosen);tick();assert.equal(video.paused,false);
 }
 elements.tvVideoPauseButton.click();opening=c.openEvent(1);release();await opening;await flush();assert.equal(video.currentTime,10.5,'Explicitly choosing another event must still seek to its own start');elements.tvVideoPauseButton.click();
 // Cancel an autoplay that is still waiting for video metadata.
 c.openProcessedVideo('waiting.mp4',5,true,()=>{throw new Error('Paused pending event must not start');},'waiting.mp4::4',1000);
 video.dataset.userPaused='true';video.pause();video.duration=600;video.readyState=4;video.emit('loadedmetadata');await flush();assert.equal(video.paused,true);
 console.log('PASS: actual event selection + both playback controls, pause during trajectory/metadata loading, exact resume, same-video switching, selected highlight and rapid stale-event cancellation');
}
checks().catch(error=>{console.error(error);process.exitCode=1;});
