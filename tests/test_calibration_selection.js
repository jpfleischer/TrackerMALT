const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/calibration.js', 'utf8');
const elements = new Map(), requests = [], images = [];
const element = id => {
    if (!elements.has(id)) elements.set(id, {value:'', disabled:false, hidden:false});
    return elements.get(id);
};
const view = () => ({image:{}, sourceId:'old', fullWidth:1280, fullHeight:720,
    filename:'old.png', points:[], empty:{}, label:{}});
const context = vm.createContext({
    $:element, views:{camera:view(), ortho:view()}, calibrationLoadVersion:0,
    calibrationSolveVersion:0, homographyValues:[1], calibrationQuality:'pass',
    projectedPoints:[], inlierMask:[], solveKind:'robust', pointHistory:[],
    overlayRequestKey:'', overlayObjectUrl:'', redraw(){}, updatePointLists(){}, showMessage(){},
    URL:{createObjectURL:()=> 'preview', revokeObjectURL(){}}, FormData:class {append(){}},
    Image:class {constructor(){images.push(this);}},
    XMLHttpRequest:class {
        constructor(){requests.push(this);this.upload={};this.status=200;}
        open(){} send(){}
        getResponseHeader(name){return {'X-Source-ID':'new','X-Full-Width':'1280',
            'X-Full-Height':'720','X-Scale-X':'1','X-Scale-Y':'1'}[name] || null;}
    },
});
function load(name) {
    const start = source.indexOf(`async function ${name}(`) >= 0 ? source.indexOf(`async function ${name}(`) : source.indexOf(`function ${name}(`);
    const lineEnd = source.indexOf('\n', start);
    const end = source[lineEnd-1] === '}' ? lineEnd : source.indexOf('\n}', start)+2;
    assert.ok(start>=0);
    vm.runInContext(source.slice(start, end), context);
}
for (const name of ['clearSolution','clearAllPoints','loadPreview','loadRegisteredPair','loadRegisteredCamera','solve']) load(name);
const registeredCamera = context.loadRegisteredCamera;
context.loadRegisteredCamera = async()=>{};
context.loadRegisteredOrtho = async()=>{};

async function checks() {
    element('cameraImageInput').value = 'old-camera.png';
    const stale = context.loadPreview('camera', {name:'old.png'}, {});
    await context.loadRegisteredPair();
    assert.equal(element('cameraImageInput').value, '');
    assert.equal(context.views.camera.image, null);
    assert.equal(context.views.ortho.image, null);
    assert.equal(context.views.camera.sourceId, null);
    requests[0].onload(); await stale;
    assert.equal(images.length, 0, 'An old HTTP response must not start decoding');

    const decoding = context.loadPreview('camera', {name:'old.png'}, {});
    requests[1].onload();
    await context.loadRegisteredPair();
    images[0].onload(); await decoding;
    assert.equal(context.views.camera.image, null, 'Old image decoding must not cross selections');
    assert.equal(context.views.camera.sourceId, null, 'Metadata must stay with its image');

    const current = context.loadPreview('camera', {name:'current.png'}, {});
    requests[2].onload(); images[1].onload(); await current;
    assert.equal(context.views.camera.image, images[1]);
    assert.equal(context.views.camera.filename, 'current.png');
    assert.equal(context.views.camera.sourceId, 'new');

    element('calibIntersectionId').value='6'; element('calibApproachId').value='East_Bound';
    let finish;
    context.fetch=()=>new Promise(resolve=>{finish=resolve;});
    const registration = registeredCamera();
    await context.loadRegisteredPair();
    finish({ok:true, json:()=>{throw Error('Stale registration must be discarded');}});
    await registration;

    context.views.camera.points=Array.from({length:6},()=>({x:10,y:20}));
    context.views.ortho.points=Array.from({length:6},()=>({x:10,y:20}));
    context.fetchJson=()=>new Promise(resolve=>{finish=resolve;});
    const solving=context.solve('robust');
    context.clearAllPoints();
    finish({h_values:[1,0,0,0,1,0,0,0,1]});
    await solving;
    assert.equal(context.homographyValues, null, 'An old solve must not restore a cleared calibration');
    assert.equal(element('saveHomographyButton').disabled, true);
    console.log('PASS: calibration images, metadata and solutions stay with their selected camera and points');
}
checks().catch(error=>{console.error(error);process.exitCode=1;});
