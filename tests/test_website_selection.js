const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const read=name=>fs.readFileSync(process.env.WEBSITE_REVIEW_BEFORE
    ? `validation/website-review-2026-10-20/before-${name}.js` : `static/js/${name}.js`,'utf8');
function load(context,source,names){for(const name of names){const token=`function ${name}(`,i=source.indexOf(token);assert.ok(i>=0,name);const start=source.slice(Math.max(0,i-6),i)==='async '?i-6:i;vm.runInContext(source.slice(start,source.indexOf('\n}',i)+2),context);}}
function select(){let html='',value='';return {options:[],dataset:{},style:{},disabled:false,addEventListener(){},appendChild(o){this.options.push(o);},get innerHTML(){return html;},set innerHTML(s){html=s;this.options=[...s.matchAll(/<option value="([^"]*)"[^>]*>(.*?)<\/option>/g)].map(m=>({value:m[1],textContent:m[2],dataset:{}}));value=this.options[0]?.value||'';},get selectedOptions(){return this.options.filter(o=>o.value===value);},get value(){return value;},set value(v){value=this.options.some(o=>o.value===String(v))?String(v):'';}};}
function dom(){const elements={};return {elements,getElementById(id){return elements[id]??=(select());},createElement(){return {dataset:{}};}};}
function defer(){let resolve;const promise=new Promise(r=>resolve=r);return {promise,resolve};}
const tick=()=>new Promise(setImmediate);
async function links(){
 const views=[{intersection_id:'6',approach_id:'East_Bound'},{intersection_id:'6',approach_id:'Other'}];
 const window={location:{search:'?intersection_id=6&approach_id=East_Bound'}};
 let doc=dom(),profiles=0;
 let c=vm.createContext({document:doc,window,URLSearchParams,escapeHtml:s=>s,showMessage(){},readinessContainer:{},registeredViews:[],intersectionInput:select(),approachInput:select(),fetchJson:async()=>views,loadCalibrationProfiles(){profiles++;}});
 load(c,read('analysis'),['loadIntersectionOptions','updateApproaches']);await c.loadIntersectionOptions();
 assert.equal(c.intersectionInput.value,'6','Upload link must restore intersection');assert.equal(c.approachInput.value,'East_Bound');assert.equal(profiles,1);
 doc=dom();c=vm.createContext({document:doc,window,URLSearchParams,escapeHtml:s=>s,showMessage(){},loadMessage:{},knownIntersectionApproaches:[],intersectionIdInput:select(),approachIdInput:select(),fetchJson:async()=>views});
 load(c,read('geometry'),['intersectionApproachKey','loadIntersectionOptions','populateGeometryApproaches']);await c.loadIntersectionOptions();
 assert.equal(c.intersectionIdInput.value,'6','Geometry link must restore intersection');assert.equal(c.approachIdInput.value,'East_Bound');
 doc=dom();c=vm.createContext({document:doc,window,URLSearchParams,showMessage(){},tvLoadMessage:{},videosLoadVersion:0,approachesLoadVersion:0,displayVideoName:s=>s,fetchJson:async url=>url.includes('overview')?[{intersection_id:'6'}]:url.includes('approaches')?views:[{video:'clip',mapped_rows:1,approach_id:'East_Bound'}]});
 load(c,read('tracksviewer'),['loadIntersections','loadApproachesForIntersection','loadVideosForIntersection']);await c.loadIntersections();
 assert.equal(doc.getElementById('tvIntersectionId').value,'6','Tracks link must restore intersection');assert.equal(doc.getElementById('tvApproachId').value,'East_Bound');assert.equal(doc.getElementById('tvVideo').options[1].value,'clip');
 // Unknown URL values cannot create an unregistered selection.
 window.location.search='?intersection_id=unknown&approach_id=unknown';await c.loadIntersections();assert.notEqual(doc.getElementById('tvIntersectionId').value,'unknown');
 console.log('PASS: overview links restore validated intersection/approach on Upload, Geometry and Tracks Viewer');
}
async function races(){
 const source=read('tracksviewer'),doc=dom(),requests=[];
 const c=vm.createContext({document:doc,tvLoadMessage:{},videosLoadVersion:0,approachesLoadVersion:0,eventsLoadVersion:0,eventOpenVersion:0,brakingEvents:[],selectedEventIndex:-1,renderEvents(){},showMessage(){},displayVideoName:s=>s,URLSearchParams,fetchJson:url=>{const d=defer();requests.push({url,...d});return d.promise;}});
 const ix=doc.getElementById('tvIntersectionId'),ap=doc.getElementById('tvApproachId');ix.innerHTML='<option value="6">6</option><option value="7">7</option>';ap.innerHTML='<option value="East">East</option>';
 load(c,source,['loadVideosForIntersection','loadApproachesForIntersection','loadEvents','openEvent']);
 const old=c.loadVideosForIntersection();ix.value='7';const current=c.loadVideosForIntersection();requests[1].resolve([{video:'new',mapped_rows:1}]);await current;requests[0].resolve([{video:'old',mapped_rows:1}]);await old;
 assert.equal(doc.getElementById('tvVideo').options.length,2,'Late video list must not append stale options');assert.equal(doc.getElementById('tvVideo').options[1].value,'new');
 ix.value='6';const oldAp=c.loadApproachesForIntersection();ix.value='7';const newAp=c.loadApproachesForIntersection();requests[3].resolve([{approach_id:'New'}]);await newAp;requests[2].resolve([{approach_id:'Old'}]);await oldAp;assert.equal(ap.value,'New');
 const oldEvents=c.loadEvents();const newEvents=c.loadEvents();requests[5].resolve({events:[{video:'new'}]});await newEvents;requests[4].resolve({events:[{video:'old'}]});await oldEvents;assert.equal(c.brakingEvents[0].video,'new');
 let opened=0;const waiting=defer();c.loadVideosForIntersection=()=>waiting.promise;c.loadTracks=async()=>{opened++;return false;};c.brakingEvents=[{intersection_id:'7',approach_id:'New',video:'new'}];
 const opening=c.openEvent(0);++c.eventOpenVersion;waiting.resolve();await opening;assert.equal(opened,0,'Ordinary browsing must cancel a pending event open');
 console.log('PASS: reversed video/approach/event responses and canceled event opening preserve latest selection');
}
async function maps(){
 const source=read('tracksviewer'),doc=dom(),images=[],revoked=[];
 const c=vm.createContext({document:doc,window:{URL:{createObjectURL:()=>`blob:${images.length}`,revokeObjectURL:u=>revoked.push(u)}},Image:class{constructor(){images.push(this);this.naturalWidth=50;this.naturalHeight=50;}},fetchJson:async()=>({metadata_url:'/meta',preview_url:'/preview',filename:'map'}),fetch:async url=>({ok:true,json:async()=>url==='/meta'?{width:100,height:100,transform_m:[1,0,0,0,-1,100],crs:'EPSG:1'}:{crs:'EPSG:1'},blob:async()=>({})}),canvas:{style:{}},placeholder:{style:{}},drawTracks(){},showMessage(){},tvLoadMessage:{},viewerGeometry:'original',orthoImage:'original',orthoPreviewCache:null,AbortController});
 load(c,source,['loadOrthophoto']);
 const canceled=new AbortController();const old=c.loadOrthophoto('6','Old',canceled.signal);await tick();canceled.abort();images[0].onload();assert.equal(await old,false);assert.equal(c.orthoImage,'original','Canceled map decode cannot replace the current image');assert.equal(c.viewerGeometry,'original');
 const controller=new AbortController();const current=c.loadOrthophoto('6','Current',controller.signal);await tick();images[1].onload();assert.equal(await current,true);assert.equal(c.orthoImage,images[1]);assert.equal(c.orthoScaleX,.5);assert.equal(revoked.length,2,'Canceled and successful object URLs must both be released');
 console.log('PASS: canceled map image decode cannot overwrite current transform/geometry; current load commits together');
}
async function tracks(){
 const source=read('tracksviewer'),doc=dom(),maps=[],queries=[];
 for(const [id,value] of Object.entries({tvIntersectionId:'6',tvApproachId:'East',tvVideo:'clip'}))doc.getElementById(id).innerHTML=`<option value="${value}">${value}</option>`;
 const c=vm.createContext({document:doc,URLSearchParams,AbortController,tracksAbortController:null,videoPlayer:{dataset:{}},activeVideoClockOrigin:null,tvLoadTracksButton:{},tvLoadMessage:{},clearTracks(){},stopPlayback(){},drawSelectedVideoVehicle(){},selectVideoApproach(){},syncWindowEnd(){},showMessage(){},loadOrthophoto:()=>{const d=defer();maps.push(d);return d.promise;},fetchJson:(url,options)=>{const d=defer();queries.push({...d,signal:options.signal});return d.promise;},buildTimeline(){},allTimes:[],tvTimeline:{},tvPlayButton:{},tvPauseButton:{},tvResetButton:{},tvPlaybackSpeed:{},tvExportAllButton:{},tvExportSelectedButton:{},drawTracks(){},renderTrackTable(){},tvStatus:{}});
 load(c,source,['loadTracks']);
 const old=c.loadTracks(),current=c.loadTracks();assert.equal(queries.length,2,'Map and trajectory requests start together');assert.equal(queries[0].signal.aborted,true);assert.equal(queries[1].signal.aborted,false);maps[1].resolve(true);maps[0].resolve(true);queries[0].resolve({tracks:[{track_id:99}],t0_ms:0});await old;
 assert.equal(queries[1].signal.aborted,false,'Old completion cannot cancel the newer query');
 queries[1].resolve({tracks:[],t0_ms:0});assert.equal(await current,true);assert.equal(c.tracksData.length,0,'Stale tracks cannot overwrite the current result');
 console.log('PASS: late old map load cannot cancel or overwrite the current trajectory query');
}
async function overview(){
 const source=read('intersections'),requests=[],c=vm.createContext({overviewLoadVersion:0,intersectionSelect:{value:'6'},summary:{},grid:{},message:{},loadButton:{},showMessage(){},escapeHtml:s=>s,renderApproach:(_,item)=>item.approach_id,fetchJson:()=>{const d=defer();requests.push(d);return d.promise;}});
 load(c,source,['loadOverview']);const old=c.loadOverview();c.intersectionSelect.value='7';const current=c.loadOverview();requests[1].resolve({intersection_id:'7',approach_count:1,video_count:0,approaches:[{approach_id:'Current'}]});await current;requests[0].resolve({intersection_id:'6',approach_count:1,video_count:0,approaches:[{approach_id:'Stale'}]});await old;assert.equal(c.grid.innerHTML,'Current','Late overview cannot replace the selected intersection');c.intersectionSelect.value='';await c.loadOverview();assert.equal(c.grid.innerHTML,'');
 console.log('PASS: intersection overview ignores stale responses and clears a blank selection');
}
(async()=>{for(const [name,fn] of Object.entries({links,races,maps,tracks,overview}))if(!process.argv[2]||process.argv[2]===name)await fn();})().catch(e=>{console.error(e);process.exitCode=1;});
