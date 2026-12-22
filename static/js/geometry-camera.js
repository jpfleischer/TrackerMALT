// Camera coordinates use the worker/pairer's normalized 1280 x 720 space.
function laneProject(matrix, point) {
    const [x, y] = point;
    const w = matrix[6] * x + matrix[7] * y + matrix[8];
    const magnitude = Math.abs(matrix[6] * x) + Math.abs(matrix[7] * y) + Math.abs(matrix[8]);
    if (!Number.isFinite(w) || Math.abs(w) <= 1e-10 * magnitude) return null;
    const result = [(matrix[0]*x + matrix[1]*y + matrix[2])/w,
                    (matrix[3]*x + matrix[4]*y + matrix[5])/w];
    return result.every(Number.isFinite) ? result : null;
}

function laneInverse(values) {
    const scale = Math.max(...values.map(Math.abs));
    const [a,b,c,d,e,f,g,h,i] = values.map(v => v/scale);
    const inverse = [e*i-f*h,c*h-b*i,b*f-c*e,f*g-d*i,a*i-c*g,c*d-a*f,d*h-e*g,b*g-a*h,a*e-b*d];
    if (!inverse.every(Number.isFinite) || a*inverse[0]+b*inverse[3]+c*inverse[6] === 0) throw new Error('Invalid camera calibration.');
    return inverse; // Homogeneous scale cancels during projection.
}

function laneClip(polygon, line) {
    const value = p => line[0]*p[0]+line[1]*p[1]+line[2];
    const result = [];
    polygon.forEach((p, index) => {
        const q = polygon[(index+1)%polygon.length], a = value(p), b = value(q);
        if (a >= 0) result.push(p);
        if ((a >= 0) !== (b >= 0)) {
            const t = a/(a-b);
            result.push([p[0]+t*(q[0]-p[0]), p[1]+t*(q[1]-p[1])]);
        }
    });
    return result;
}

function laneCameraGeometry(H, grid, divider, stopbar) {
    const inverse = laneInverse(H);
    const project = p => laneProject(inverse, p);
    const stop = stopbar.map(project), ends = divider.map(project);
    const [p,q] = divider;
    const mapLine = divider.length === 2 ? [p[1]-q[1], q[0]-p[0], p[0]*q[1]-q[0]*p[1]] : [0,0,0];
    const line = [0,1,2].map(j => mapLine[0]*H[j]+mapLine[1]*H[3+j]+mapLine[2]*H[6+j]);
    let region = [];
    if (stopbar.length === 2 && divider.length === 2) {
        const [a,b,c,d,e,f] = grid.transform, unit = grid.unit_scale;
        const world = ([x,y]) => [(a*x+b*y+c)*unit,(d*x+e*y+f)*unit];
        const [u,v] = divider.map(world), center = world([(stopbar[0][0]+stopbar[1][0])/2,(stopbar[0][1]+stopbar[1][1])/2]);
        const length = Math.hypot(v[0]-u[0],v[1]-u[1]);
        if (length > 0) {
            const nx = -(v[1]-u[1])/length, ny = (v[0]-u[0])/length;
            const sideDistance = nx*(center[0]-u[0])+ny*(center[1]-u[1]);
            if (Math.abs(sideDistance) > .5) {
                const sign = Math.sign(sideDistance);
                // Signed metric distance composed with the GeoTIFF affine and camera H.
                const A = sign*(nx*a+ny*d)*unit, B = sign*(nx*b+ny*e)*unit;
                const C = sign*(nx*(c*unit-u[0])+ny*(f*unit-u[1]))-.5;
                const anchor = project([(stopbar[0][0]+stopbar[1][0])/2,(stopbar[0][1]+stopbar[1][1])/2]);
                if (anchor) {
                    const wSign = Math.sign(H[6]*anchor[0]+H[7]*anchor[1]+H[8]);
                    const boundary = [0,1,2].map(j => wSign*(A*H[j]+B*H[3+j]+C*H[6+j]));
                    region = laneClip([[0,0],[1280,0],[1280,720],[0,720]], H.slice(6).map(n => n*wSign));
                    region = laneClip(region, boundary);
                }
            }
        }
    }
    const norm = Math.hypot(line[0],line[1]);
    return {line: norm ? line.map(v => v/norm) : line, stop, ends, region};
}

function laneMatchingGrid(a,b) {
    return a && b && a.crs === b.crs && a.size.every((v,i) => v === b.size[i])
        && a.transform.every((v,i) => Math.abs(v-b.transform[i]) <= 1e-9)
        && Math.abs(a.unit_scale-b.unit_scale) <= 1e-12;
}

// Controls: both tabs edit the same canonical map geometry.
const laneCanvas = document.getElementById('geometryCameraCanvas');
const laneContext = laneCanvas.getContext('2d');
const laneStatus = document.getElementById('geometryCameraStatus');
let laneVersion = 0, laneImage = null, laneCalibration = null;

function resetGeometryCamera() {
    laneVersion++;
    laneImage = laneCalibration = null;
    laneCanvas.hidden = true;
    laneStatus.textContent = 'Load geometry to view the camera.';
}

async function loadGeometryCamera() {
    resetGeometryCamera();
    const version = laneVersion;
    try {
        await loadSavedGeometry({onlyIfUnedited:true});
        if (version !== laneVersion) return;
        await loadLaneCalibration();
    } catch (error) {
        if (version === laneVersion) laneStatus.textContent = error.message;
    }
}

async function loadLaneCalibration() {
    const version = ++laneVersion;
    laneCalibration = laneImage = null;
    laneCanvas.hidden = true;
    laneStatus.textContent = 'Loading camera calibration…';
    try {
        const data = await fetchJson(`/api/calibration/${encodeURIComponent(intersectionIdInput.value)}/${encodeURIComponent(approachIdInput.value)}`, {cache:'no-store'});
        if (version !== laneVersion) return;
        if (!laneMatchingGrid(geometryGrid, data.ortho_grid)) throw new Error('Camera calibration and loaded map grids differ. Reload the map.');
        laneInverse(data.h_values);
        laneCalibration = data;
        await loadLaneRegisteredImage();
    } catch (error) {
        if (version === laneVersion) laneStatus.textContent = error.message;
    }
}

async function loadLaneImage(blob, label, version) {
    const url = URL.createObjectURL(blob);
    try {
        const image = new Image();
        image.src = url;
        await image.decode();
        if (version !== laneVersion) return;
        laneImage = image;
        laneCanvas.hidden = false;
        laneStatus.textContent = "";
        drawGeometryCamera();
    } finally {
        URL.revokeObjectURL(url);
    }
}

async function loadLaneRegisteredImage() {
    const version = ++laneVersion;
    laneImage = null;
    laneCanvas.hidden = true;
    laneStatus.textContent = 'Loading saved calibration image…';
    try {
        const response = await fetch(`/api/calibration/${encodeURIComponent(intersectionIdInput.value)}/${encodeURIComponent(approachIdInput.value)}/camera`, {cache:'no-store'});
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'No saved calibration image is available. Save the matching image in Calibration.');
        }
        const blob = await response.blob();
        if (version !== laneVersion) return;
        await loadLaneImage(blob, 'camera', version);
    } catch (error) {
        if (version === laneVersion) laneStatus.textContent = error.message;
    }
}

function drawGeometryCamera() {
    if (!laneImage || !laneCalibration) return;
    const c = laneContext;
    c.clearRect(0,0,1280,720);
    c.drawImage(laneImage,0,0,1280,720);
    const data = laneCameraGeometry(laneCalibration.h_values, laneCalibration.ortho_grid,
        dividerPoints.map(p => [p.fullX,p.fullY]), stopbarPoints.map(p => [p.fullX,p.fullY]));
    if (data.region.length) {
        c.fillStyle = 'rgba(30,220,100,0.22)';
        c.beginPath(); data.region.forEach(([x,y],i) => i ? c.lineTo(x,y) : c.moveTo(x,y)); c.closePath(); c.fill();
    }
    const [a,b,d] = data.line;
    const crossings = [];
    if (Math.abs(b) > 1e-12) for (const x of [0,1280]) { const y = -(a*x+d)/b; if (y >= 0 && y <= 720) crossings.push([x,y]); }
    if (Math.abs(a) > 1e-12) for (const y of [0,720]) { const x = -(b*y+d)/a; if (x >= 0 && x <= 1280) crossings.push([x,y]); }
    c.lineWidth = 3; c.strokeStyle = '#00bfff';
    if (crossings.length >= 2) { c.beginPath(); c.moveTo(...crossings[0]); c.lineTo(...crossings[crossings.length-1]); c.stroke(); }
    if (data.stop.length === 2 && data.stop.every(Boolean)) {
        c.strokeStyle = '#ff3030'; c.beginPath(); c.moveTo(...data.stop[0]); c.lineTo(...data.stop[1]); c.stroke();
    }

    for (const [points,color] of [[data.ends,'#00bfff'],[data.stop,'#ff3030']]) {
        c.fillStyle = color;
        points.filter(Boolean).forEach(([x,y]) => {c.beginPath();c.arc(x,y,6,0,Math.PI*2);c.fill();});
    }
}

laneCanvas.addEventListener('click', event => {
    if (!laneImage || !laneCalibration || !geometryImage) return;
    const rect = laneCanvas.getBoundingClientRect();
    const camera = [(event.clientX-rect.left)*1280/rect.width,(event.clientY-rect.top)*720/rect.height];
    const map = laneProject(laneCalibration.h_values, camera);
    if (!map || Math.round(map[0])<0 || Math.round(map[1])<0 || Math.round(map[0])>=fullWidth || Math.round(map[1])>=fullHeight) {
        showMessage(geometryMessage,'This ground point projects outside the loaded map. Choose a point on the road within the calibrated area.','error');
        return;
    }
    const fullX = Math.round(map[0]), fullY = Math.round(map[1]);
    const point = {fullX,fullY,dispX:fullX*scaleX,dispY:fullY*scaleY};
    if (currentMode === 'stopbar') stopbarPoints = stopbarPoints.length === 2 ? [point] : [...stopbarPoints,point];
    else dividerPoints = dividerPoints.length === 2 ? [point] : [...dividerPoints,point];
    updateUI(); drawCanvas();
    showMessage(geometryMessage,'Boundary edit is unsaved. Review both views, then Save Geometry to apply it.','info');
});

function selectGeometryView(view, focus = false) {
    for (const name of ['Ortho','Camera']) {
        const active = name.toLowerCase() === view;
        const tab = document.getElementById(`geometry${name}Tab`);
        document.getElementById(`geometry${name}Panel`).hidden = !active;
        tab.setAttribute('aria-selected', String(active));
        tab.tabIndex = active ? 0 : -1;
        if (active && focus) tab.focus();
    }
}
for (const [name, view] of [['Ortho','ortho'],['Camera','camera']]) {
    const tab = document.getElementById(`geometry${name}Tab`);
    tab.addEventListener('click', () => selectGeometryView(view));
    tab.addEventListener('keydown', event => {
        if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
        event.preventDefault();
        selectGeometryView(event.key === 'Home' ? 'ortho' : event.key === 'End' ? 'camera' : view === 'ortho' ? 'camera' : 'ortho', true);
    });
}
