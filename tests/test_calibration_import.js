const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/calibration.js', 'utf8');
const start = source.indexOf('async function importCalibration(');
const elements = new Map();
const element = id => {
    if (!elements.has(id)) elements.set(id, {value: '', disabled: false});
    return elements.get(id);
};
element('calibIntersectionId').value = '6';
element('calibApproachId').value = 'East_Bound';
const grid = {size:[1000,800], transform:[.1,0,423000,0,-.1,2717000], crs:'EPSG:32617', unit_scale:1};
const messages = [];
const context = vm.createContext({
    $: element,
    views: {camera:{image:{}, fullWidth:1280, fullHeight:720, points:[]},
        ortho:{image:{}, fullWidth:1000, fullHeight:800, points:[], filename:'map.tif', grid}},
    pointHistory: [], homographyValues: [1,0,0,0,1,0,0,0,1],
    calibrationQuality:'pass', projectedPoints:[], inlierMask:[], solveKind:'robust',
    clearSolution() {context.homographyValues = null; element('saveHomographyButton').disabled = true;},
    updatePointLists() {}, showMessage(where,message,kind) {messages.push({message,kind});},
});
vm.runInContext(source.slice(start, source.indexOf('\n}', start) + 2), context);
const exportStart = source.indexOf('function exportCalibration(');
vm.runInContext(source.slice(exportStart, source.indexOf('\n}', exportStart) + 2), context);
const points = [[10,10],[500,10],[10,500],[500,500]];
const file = data => ({text:async()=>JSON.stringify(data)});

async function importChecks() {
    await context.importCalibration(file({camera:'C:\\camera.png',ortho:'C:\\data\\map.tif',
        cam_pts:points.concat([[100,100]]),map_pts:points}));
    assert.equal(context.views.camera.points.length,4);
    assert.equal(context.views.ortho.points.length,4);
    assert.equal(context.homographyValues,null,'Points-only import must clear the previous matrix');
    assert.equal(element('saveHomographyButton').disabled,true,'Imported points require a solve before save');
    assert.equal(messages.at(-1).kind,'success');
    const previous = context.views.camera.points;
    await context.importCalibration({text:async()=> {
        element('calibIntersectionId').value = '3';
        return JSON.stringify({cam_pts:points,map_pts:points});
    }});
    assert.equal(messages.at(-1).kind,'error');
    assert.equal(context.views.camera.points,previous);
    element('calibIntersectionId').value = '6';
    for (const invalid of [
        {cam_pts:points,map_pts:points,ortho:'different-crop.tif'},
        {cam_pts:points,map_pts:points,ortho_grid:{...grid,transform:[.1,0,423001,0,-.1,2717000]}},
        {cam_pts:points,map_pts:points,ortho_size:[2000,1600]},
        {cam_pts:[[1300,10]],map_pts:[[10,10]]},
        {cam_pts:points,map_pts:points,h_values:[1,2]},
    ]) {
        await context.importCalibration(file(invalid));
        assert.equal(messages.at(-1).kind,'error');
        assert.equal(context.views.camera.points,previous,'Invalid input must preserve existing points');
    }
    const full = points.concat([[250,10],[10,250]]);
    await context.importCalibration(file({format:'trackermalt-calibration',cam_pts:full,map_pts:full,
        h_values:[1,0,0,0,1,0,0,0,1],ortho_grid:grid}));
    assert.equal(context.homographyValues.length,9);
    assert.equal(element('saveHomographyButton').disabled,false);
    assert.equal(messages.at(-1).kind,'success');
    let exported;
    context.Blob = class {constructor(parts) {exported = JSON.parse(parts[0]);}};
    context.URL = {createObjectURL:()=> 'blob:export', revokeObjectURL() {}};
    context.document = {createElement:()=> ({click() {}})};
    context.exportCalibration();
    assert.equal(JSON.stringify(exported.ortho_grid),JSON.stringify(grid));
    assert.equal(exported.cam_pts.length,6);
    console.log('RoadPairer point files and website calibrations import; incompatible maps are rejected.');
}
importChecks().catch(error => {console.error(error); process.exitCode = 1;});
