const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/calibration.js', 'utf8');
const start = source.indexOf('async function saveCalibration(');
const elements = new Map();
const element = id => {
    if (!elements.has(id)) elements.set(id, {value: '', disabled: false});
    return elements.get(id);
};
element('calibIntersectionId').value = '6';
element('calibApproachId').value = 'East_Bound';
element('calibTag').value = 'cam_to_map';
const saved = [1,0,2,0,1,3,0,0,1];
const result = {h_values:saved,quality:{quality:'pass',projected_points:[[2,3]],inlier_mask:[true]}};
const messages = [];
let resolve;
const context = vm.createContext({
    $:element, calibrationLoadVersion:1, calibrationSolveVersion:1,
    homographyValues:[1,0,0,0,1,0,0,0,1], solveKind:'robust', calibrationQuality:'pass',
    views:{camera:{points:[]},ortho:{points:[]}}, projectedPoints:[], inlierMask:[],
    fetchJson:async()=>result, redraw(){}, showMessage(...args){messages.push(args);},
});
vm.runInContext(source.slice(start, source.indexOf('\n}',start)+2),context);
async function checks() {
    await context.saveCalibration();
    assert.equal(JSON.stringify(context.homographyValues),JSON.stringify(saved),
        'The overlay must use the matrix actually saved by the server');
    assert.equal(element('saveHomographyButton').disabled,false);
    context.fetchJson=()=>new Promise(r=>{resolve=r;});
    const saving=context.saveCalibration();
    context.calibrationLoadVersion++;
    context.homographyValues=null;
    const count=messages.length;
    resolve(result);
    await saving;
    assert.equal(context.homographyValues,null,'A late save cannot restore another camera solution');
    assert.equal(element('saveHomographyButton').disabled,true);
    assert.equal(messages.length,count);
    console.log('Calibration save uses the persisted matrix and ignores stale selection responses.');
}
checks().catch(error=>{console.error(error);process.exitCode=1;});
