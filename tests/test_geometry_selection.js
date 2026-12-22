const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/geometry.js', 'utf8');
const requests = [], elements = new Map(), images = [];
const element = id => {
    if (!elements.has(id)) elements.set(id, {style: {}, value: '', disabled: false});
    return elements.get(id);
};
const context = vm.createContext({
    document: {getElementById: element},
    geometrySelectionVersion: 0, geometrySourceId: 'old', geometryImage: {},
    stopbarPoints: [{fullX: 1}], dividerPoints: [{fullX: 2}],
    sourceFileInput: {value: 'old.tif', files: [{name: 'new.tif'}]},
    canvas: element('canvas'), loadOrthoButton: element('load'),
    geometryStatus: element('status'), loadMessage: {},
    fullWidth: 0, fullHeight: 0, scaleX: 1, scaleY: 1,
    updateUI() {}, drawCanvas() {}, showMessage() {}, readBlobError() {},
    window: {URL: {createObjectURL: () => 'preview', revokeObjectURL() {}}, setTimeout() {}},
    FormData: class {append() {}},
    Image: class {constructor() { images.push(this); }},
    XMLHttpRequest: class {
        constructor() { requests.push(this); this.upload = {addEventListener() {}}; }
        open() {} send() {}
        status = 200;
        getResponseHeader(name) {
            return {'X-Source-ID':'new', 'X-Full-Width':'100', 'X-Full-Height':'100',
                'X-Display-Width':'100', 'X-Display-Height':'100', 'X-Scale-X':'1', 'X-Scale-Y':'1'}[name];
        }
    },
});
for (const name of ['intersectionApproachKey', 'invalidateGeometryMap', 'loadGeometryImage',
                    'loadRegisteredGeometryImage', 'loadSavedGeometry']) {
    const start = source.indexOf(`${name.startsWith('loadRegistered') || name === 'loadSavedGeometry' ? 'async ' : ''}function ${name}(`);
    vm.runInContext(source.slice(start, source.indexOf('\n}', start) + 2), context);
}
const savedPointLoader = context.loadSavedGeometry;
let automaticLoads = 0;
context.loadSavedGeometry = () => { automaticLoads++; };
context.invalidateGeometryMap();
assert.equal(context.geometrySourceId, null);
assert.equal(context.geometryImage, null);
assert.equal(context.stopbarPoints.length, 0);
assert.equal(context.dividerPoints.length, 0);
assert.equal(context.canvas.style.display, 'none');
context.loadGeometryImage();
context.invalidateGeometryMap();
requests[0].onload();
assert.equal(context.geometrySourceId, null, 'Late preview must not restore another approach map');
context.loadGeometryImage();
requests[1].onload();
assert.equal(context.geometrySourceId, 'new');
images[0].onload();
assert.equal(context.canvas.style.display, 'block', 'Current preview must load normally');
assert.equal(automaticLoads,1,'Loading the map must also load saved points');
context.loadGeometryImage();
requests[2].onload();
context.invalidateGeometryMap();
images[1].onload();
assert.equal(context.geometryImage, null, 'Late image decode must not restore an old selection');
assert.equal(context.canvas.style.display, 'none');
async function selectionChecks() {
    context.loadSavedGeometry = savedPointLoader;
    context.intersectionIdInput = {value: '6'};
    context.approachIdInput = {value: 'East_Bound'};
    context.registeredIntersectionApproaches = new Set(['6\u0000East_Bound']);
    context.fetchJson = async () => ({ortho_filename: 'map.tif', created_at: 'version'});
    context.fetch = async () => ({ok: true, blob: async () => ({})});
    context.File = class {constructor(blob, name) {this.name = name;}};
    context.DataTransfer = class {
        constructor() {this.files = []; this.items = {add: file => this.files.push(file)};}
    };
    await context.loadRegisteredGeometryImage();
    assert.equal(requests.length, 4, 'Selected registered map must reach preview normally');
    let resolve;
    context.fetchJson = () => new Promise(r => {resolve = r;});
    const loading = context.loadRegisteredGeometryImage();
    context.invalidateGeometryMap();
    resolve({ortho_filename: 'map.tif', created_at: 'version'});
    await loading;
    assert.equal(requests.length, 4, 'Stale registered map must not start another preview');
    context.geometryImage = {};
    context.loadBtn = element('loadPoints');
    context.geometryMessage = {};
    const points = context.loadSavedGeometry();
    context.invalidateGeometryMap();
    resolve({stopbar_points_px:[[1,1],[2,2]],divider_points_px:[[3,3],[4,4]]});
    await points;
    assert.equal(context.stopbarPoints.length, 0, 'Late saved points must not cross selections');
    context.geometryImage = {};
    const automatic = context.loadSavedGeometry({onlyIfUnedited:true});
    context.dividerPoints = [{fullX:77,fullY:88}];
    resolve({stopbar_points_px:[[1,1],[2,2]],divider_points_px:[[3,3],[4,4]]});
    await automatic;
    assert.equal(context.dividerPoints[0].fullX,77,'Automatic point loading must preserve edits made while waiting');
    console.log('Geometry selection clears old points and ignores stale map responses.');
}
selectionChecks().catch(error => {console.error(error); process.exitCode = 1;});
