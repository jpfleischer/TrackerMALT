const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.argv[2]||'static/js/tracksviewer.js','utf8');
const tick=()=>new Promise(resolve=>setImmediate(resolve));
function setup({holdImage=false,mapFails=false}={}) {
 const images=[],messages=[],elements={},queries=[];
 for(const [id,value] of Object.entries({tvIntersectionId:'6',tvApproachId:'East_Bound',tvVideo:'new.mp4',tvStartDatetime:'',tvEndDatetime:'',tvVehicleClass:''}))elements[id]={value};
 const c=vm.createContext({URLSearchParams,AbortController,queueMicrotask,tracksAbortController:null,eventOpenVersion:7,
  videoPlayer:{dataset:{}},tracksData:[{track_id:99,video:'old.mp4',points:[{t:0,x:1,y:2}]}],allTimes:[0],orthoPreviewCache:null,orthoImage:'old map',activeVideoClockOrigin:null,
  tvLoadTracksButton:{},tvLoadMessage:{},tvTimeline:{disabled:false},tvPlayButton:{disabled:false},tvPauseButton:{},tvResetButton:{},tvPlaybackSpeed:{},tvExportAllButton:{disabled:false},tvExportSelectedButton:{},tvStatus:{},tvCurrentTime:{},
  document:{getElementById:id=>elements[id]??={}},canvas:{style:{}},ctx:{clearRect(){}},placeholder:{style:{}},
  window:{URL:{createObjectURL:()=> 'blob:test',revokeObjectURL(){}}},
  Image:class{constructor(){this.naturalWidth=50;this.naturalHeight=50;images.push(this);}set src(v){if(!holdImage)queueMicrotask(()=>this.onload());}},
  stopPlayback(){},drawSelectedVideoVehicle(){},selectVideoApproach(){},syncWindowEnd(){},renderTrackTable(){},
  buildTimeline(){c.allTimes=c.tracksData.flatMap(t=>t.points.map(p=>p.t));},
  formatRelativeTime:()=>'',formatRecordingTime:()=>'',drawTracks(){},
  showMessage:(element,message,type)=>messages.push({message,type}),
  fetchJson:async url=>{if(url.includes('/orthophoto/'))return{metadata_url:'/meta',preview_url:'/image',filename:'new map'};return new Promise((resolve,reject)=>queries.push({resolve,reject}));},
  fetch:async url=>({ok:!mapFails,status:mapFails?500:200,json:async()=>url==='/meta'?{width:100,height:100,transform_m:[1,0,0,0,-1,100],crs:'EPSG:32617'}:{crs:'EPSG:32617'},blob:async()=>({})})
 });
 for(const name of ['clearTracks','loadOrthophoto','loadTracks']) {
  const i=source.indexOf('function '+name+'(');const a=source.slice(i-6,i)==='async '?i-6:i;
  vm.runInContext(source.slice(a,source.indexOf('\n}',i)+2),c);
 }
 return {c,images,messages,queries};
}
(async()=>{
 {
  const {c,queries,images}=setup({holdImage:true});const pending=c.loadTracks();await tick();
  queries[0].reject(Error('Trajectory query failed'));await pending;
  for(const image of images)image.onload();await tick();
  assert.equal(c.tracksData.length,0,'Failed query must not retain old tracks');
  assert.equal(c.orthoImage,null,'A failed load must abort its pending map commit');
  assert.equal(c.tvPlayButton.disabled,true);assert.equal(c.tvExportAllButton.disabled,true);
  assert.equal(c.eventOpenVersion,7,'Loading must not invalidate the active openEvent request');
 }
 {
  const {c,queries}=setup({mapFails:true});const pending=c.loadTracks();await tick();
  queries[0].resolve({tracks:[{track_id:1,video:'new.mp4',points:[{t:1}]}],t0_ms:1});
  assert.equal(await pending,false);assert.equal(c.tracksData.length,0);assert.equal(c.tvPlayButton.disabled,true);
 }
 {
  const {c,queries,messages}=setup();const old=c.loadTracks();await tick();
  const current=c.loadTracks();await tick();
  queries[1].resolve({tracks:[{track_id:2,video:'new.mp4',points:[{t:1}]}],t0_ms:1});
  assert.equal(await current,true);const count=messages.length;
  queries[0].reject(Error('Late old query failure'));await old;
  assert.equal(c.tracksData[0].track_id,2,'Old failure cannot clear newer loaded tracks');
  assert.equal(messages.length,count,'Old failure cannot overwrite current success');
  assert.equal(c.tvPlayButton.disabled,false);assert.equal(c.eventOpenVersion,7);
 }
 console.log('PASS: failed loads clear stale tracks, abort late maps, disable stale controls and preserve newer selections/event activation.');
})().catch(e=>{console.error(e);process.exitCode=1;});
