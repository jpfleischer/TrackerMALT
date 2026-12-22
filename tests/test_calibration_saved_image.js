const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.env.CALIBRATION_SCRIPT||'static/js/calibration.js','utf8');
const elements=new Map(),messages=[],requests=[];
const element=id=>{if(!elements.has(id))elements.set(id,{value:'',hidden:false,disabled:false});return elements.get(id);};
element('calibIntersectionId').value='6';element('calibApproachId').value='East_Bound';element('calibTag').value='cam_to_map_shifted';
const matrix=[1,0,2,0,1,3,0,0,1],grid={size:[100,100],transform:[1,0,0,0,-1,100]};
const audit={approach_id:'East_Bound',tag:'cam_to_map_shifted',h_values:matrix,camera_filename:'saved.png',camera_points:[[10,20]],ortho_points:[[12,23]]};
const context=vm.createContext({$:element,calibrationLoadVersion:1,views:{camera:{image:{},sourceId:'registered',points:[]},ortho:{image:{},grid,points:[]}},homographyValues:null,
    calibrationSolveVersion:1,calibrationQuality:null,projectedPoints:[],inlierMask:[],solveKind:'',pointHistory:[],overlayRequestKey:'',overlayObjectUrl:'',
    fetchJson:async url=>url.includes('/records/')?{audits:[audit]}:{h_values:matrix,created_at:'2026-10-20'},
    loadRegisteredPair:async()=>{context.calibrationLoadVersion++;context.homographyValues=null;context.views.camera.points=[];context.views.ortho.points=[];},
    blobAsFile:async(url,name)=>{requests.push(url);return{name};},
    loadPreview:async(kind,file)=>{assert.equal(kind,'camera');assert.equal(file.name,'saved.png');context.views.camera.sourceId='exact-preview';},
    redraw(){},updatePointLists(){},showMessage(el,text,type){messages.push({text,type});},
    fetch:async(url,options)=>{requests.push(JSON.parse(options.body));return{ok:true,blob:async()=>({})};},
    URL:{createObjectURL:()=> 'overlay',revokeObjectURL(){}},
});
for(const name of ['loadSavedCalibration','renderPairedPreview']){const start=source.indexOf('async function '+name+'(');assert.ok(start>=0);vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),context);}
async function run(){
    await context.loadSavedCalibration();
    assert.ok(requests.some(url=>typeof url==='string'&&url.includes('/camera?tag=cam_to_map_shifted')),'Saved points must load their matching camera image');
    assert.equal(context.views.camera.sourceId,'exact-preview');
    assert.deepEqual(Array.from(context.views.camera.points,p=>[p.x,p.y]),[[10,20]]);
    await context.renderPairedPreview();const body=requests.find(r=>typeof r==='object');
    assert.equal(body.camera_source_id,'exact-preview');assert.deepEqual(body.ortho_grid,grid);
    context.blobAsFile=async()=>{throw new Error('Matching camera is unavailable');};
    await context.loadSavedCalibration();assert.equal(context.homographyValues,null);assert.equal(context.views.camera.points.length,0);
    assert.equal(messages.at(-1).type,'error');
    let resolve;context.blobAsFile=()=>new Promise(r=>{resolve=r;});
    const loading=context.loadSavedCalibration();await new Promise(setImmediate);
    context.calibrationLoadVersion++;resolve({name:'saved.png'});await loading;
    assert.equal(context.homographyValues,null,'A late saved-image response cannot restore another selection');
    console.log('PASS: saved camera matches points; overlay binds image/grid; missing and stale image responses cannot apply saved calibration');
}
run().catch(e=>{console.error(e);process.exitCode=1;});
