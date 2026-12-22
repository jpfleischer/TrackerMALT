const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.env.PLAYBACK_BEFORE?'validation/playback-controls-2026-10-22/before-tracksviewer.js':'static/js/tracksviewer.js','utf8');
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
 play(){if(failPlay)return Promise.reject(new Error('playback failed'));this.paused=false;this.emit('play');return Promise.resolve();},
 pause(){if(!this.paused){this.paused=true;this.emit('pause');}}
});
Object.defineProperty(video,'currentTime',{get:()=>time,set:value=>{time=value;seeks++;}});
const timers=new Set();let interval=0;
const c=vm.createContext({videoPlayer:video,videoPlaceholder:{style:{}},videoHighlight:null,
 videoPlayButton:elements.tvVideoPlayButton,videoPauseButton:elements.tvVideoPauseButton,
 videoTimeline:elements.tvVideoTimeline,tvPlayButton:elements.tvPlayButton,tvPauseButton:elements.tvPauseButton,
 tvTimeline:{},tvPlaybackSpeed:{value:'1'},activeVideoClockOrigin:null,allTimes:[1000,1067,1133,2000],currentIdx:0,playing:false,playInterval:null,
 performance:{now:()=>0},TICK_MS:40,setInterval:fn=>{timers.add(++interval);return interval;},clearInterval:id=>timers.delete(id),
 document:{getElementById:id=>elements[id]},displayVideoName:x=>x,drawSelectedVideoVehicle(){},drawTracks(){},updateSelectedTrackPanel(){}
});
function load(name){const i=source.indexOf('function '+name+'(');assert.ok(i>=0);vm.runInContext(source.slice(i,source.indexOf('\n}',i)+2),c);}
for(const name of ['formatVideoTime','updateVideoControls','openProcessedVideo','startPlayback','stopPlayback','syncMapToVideo'])load(name);
const controlsStart=source.indexOf('videoPlayButton?.addEventListener(');
vm.runInContext(source.slice(controlsStart,source.indexOf('document.getElementById("tvLoadEventsButton")',controlsStart)),c);
const mapStart=source.indexOf('if (tvPlayButton) {');vm.runInContext(source.slice(mapStart,source.indexOf('if (tvResetButton)',mapStart)),c);
async function checks(){
 c.openProcessedVideo('a.mp4');assert.equal(elements.tvVideoPlayButton.disabled,true);
 video.duration=600;video.readyState=4;video.emit('loadedmetadata');assert.equal(elements.tvVideoPlayButton.disabled,false);assert.equal(elements.tvVideoPauseButton.disabled,true);
 for(let i=0;i<3;i++){
  elements.tvVideoPlayButton.click();assert.equal(video.paused,false);assert.equal(elements.tvVideoPlayButton.disabled,true);assert.equal(elements.tvVideoPauseButton.disabled,false);
  elements.tvVideoPauseButton.click();assert.equal(video.paused,true);assert.equal(elements.tvVideoPlayButton.disabled,false);assert.equal(elements.tvVideoPauseButton.disabled,true);
 }
 c.activeVideoClockOrigin=1000;video.currentTime=.08;c.syncMapToVideo();assert.equal(c.currentIdx,1);
 const before=seeks;elements.tvPlayButton.click();assert.equal(video.currentTime,.08,'Map Play must resume the exact paused video frame');assert.equal(seeks,before);assert.equal(c.playing,true);
 elements.tvPauseButton.click();assert.equal(video.paused,true);assert.equal(c.playing,false);assert.equal(timers.size,0);
 video.currentTime=1;elements.tvPlayButton.click();assert.equal(video.currentTime,1,'Play beyond the loaded trajectory window must preserve the chosen video time');elements.tvPauseButton.click();
 elements.tvPlayButton.click();video.paused=true;video.emit('ended');assert.equal(c.playing,false);assert.equal(timers.size,0);assert.equal(elements.tvVideoPauseButton.disabled,true);assert.equal(elements.tvVideoPlayButton.disabled,false);
 video.error={code:3};video.emit('error');assert.equal(elements.tvVideoPlayButton.disabled,true);assert.equal(elements.tvVideoPauseButton.disabled,true);assert.equal(elements.tvVideoTimeline.disabled,true);
 c.openProcessedVideo('b.mp4');assert.equal(elements.tvVideoPlayButton.disabled,true,'Switching sources must clear the old enabled buttons immediately');
 video.duration=Infinity;video.readyState=1;video.emit('durationchange');assert.equal(elements.tvVideoPlayButton.disabled,true);
 video.duration=600;video.readyState=4;video.emit('loadedmetadata');c.activeVideoClockOrigin=1000;time=.08;failPlay=true;
 elements.tvPlayButton.click();await Promise.resolve();await Promise.resolve();assert.equal(c.playing,false,'Rejected play must not leave a running map timer');assert.equal(timers.size,0);assert.equal(video.paused,true);
 c.allTimes=[];c.stopPlayback();assert.equal(elements.tvPlayButton.disabled,true,'No trajectories means map Play remains disabled');
 console.log('PASS: repeated actual button clicks; exact-frame resume; review-window replay; end/error/load states; rejected play and cleared trajectories');
}
checks().catch(error=>{console.error(error);process.exitCode=1;});
