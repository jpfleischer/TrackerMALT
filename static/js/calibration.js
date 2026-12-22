const $ = (id) => document.getElementById(id);
const views = {
    camera: {pane: $("cameraPane"), canvas: $("cameraCanvas"), empty: $("cameraEmpty"), label: $("cameraPaneLabel"), image: null, fullWidth: 0, fullHeight: 0, scaleX: 1, scaleY: 1, zoom: 1, panX: 0, panY: 0, points: [], filename: "", sourceId: null},
    ortho: {pane: $("orthoPane"), canvas: $("orthoCanvas"), empty: $("orthoEmpty"), label: $("orthoPaneLabel"), image: null, fullWidth: 0, fullHeight: 0, scaleX: 1, scaleY: 1, zoom: 2, panX: 0, panY: 0, points: [], filename: "", sourceId: null, crs: ""},
};
let calibrationLoadVersion = 0, calibrationSolveVersion = 0;
let activeView = "ortho", pointHistory = [], homographyValues = null, calibrationQuality = null;
let projectedPoints = [], inlierMask = [], solveKind = "", registeredIntersectionApproaches = new Set(), registeredIntersectionRecords = [], intersectionNames = new Map();
const keyFor = (intersection, approach) => `${intersection}\u0000${approach}`;

function setActive(name) {
    activeView = name;
    Object.entries(views).forEach(([key, view]) => view.pane.classList.toggle("active", key === name));
    updateStatus();
}

function fitTransform(view) {
    if (!view.image) return null;
    const width = view.canvas.clientWidth, height = view.canvas.clientHeight;
    const fit = Math.min(width / view.image.naturalWidth, height / view.image.naturalHeight);
    const scale = fit * view.zoom;
    const drawnWidth = view.image.naturalWidth * scale, drawnHeight = view.image.naturalHeight * scale;
    return {scale, x: (width - drawnWidth) / 2 + view.panX, y: (height - drawnHeight) / 2 + view.panY, drawnWidth, drawnHeight};
}

function clampPan(view) {
    const t = fitTransform(view); if (!t) return;
    const width = view.canvas.clientWidth, height = view.canvas.clientHeight;
    const maxX = Math.max(0, (t.drawnWidth - width) / 2), maxY = Math.max(0, (t.drawnHeight - height) / 2);
    view.panX = Math.max(-maxX, Math.min(maxX, view.panX)); view.panY = Math.max(-maxY, Math.min(maxY, view.panY));
}

function resizeCanvas(view) {
    const dpr = window.devicePixelRatio || 1, width = Math.max(1, view.canvas.clientWidth), height = Math.max(1, view.canvas.clientHeight);
    if (view.canvas.width !== Math.round(width * dpr) || view.canvas.height !== Math.round(height * dpr)) {
        view.canvas.width = Math.round(width * dpr); view.canvas.height = Math.round(height * dpr);
    }
}

function pointColor(name, index) {
    if (inlierMask.length && index < inlierMask.length) return inlierMask[index] ? "#ff982f" : "#ef4444";
    return name === "camera" ? "#42c878" : "#ff982f";
}

function drawView(name) {
    const view = views[name]; resizeCanvas(view);
    const ctx = view.canvas.getContext("2d"), dpr = window.devicePixelRatio || 1, width = view.canvas.clientWidth, height = view.canvas.clientHeight;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, width, height); ctx.fillStyle = "#10151a"; ctx.fillRect(0, 0, width, height);
    if (!view.image) return;
    clampPan(view); const t = fitTransform(view);
    ctx.drawImage(view.image, t.x, t.y, t.drawnWidth, t.drawnHeight);
    view.points.forEach((point, index) => {
        const imageX = point.x * view.scaleX, imageY = point.y * view.scaleY;
        const x = t.x + imageX * t.scale, y = t.y + imageY * t.scale;
        ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.fillStyle = pointColor(name, index); ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.stroke();
        ctx.fillStyle = "#fff"; ctx.font = "bold 10px Arial"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(String(index + 1), x, y);
    });
    if (name === "ortho" && projectedPoints.length) projectedPoints.forEach((point, index) => {
        const target = view.points[index]; if (!target) return;
        const x = t.x + point[0] * view.scaleX * t.scale, y = t.y + point[1] * view.scaleY * t.scale;
        const tx = t.x + target.x * view.scaleX * t.scale, ty = t.y + target.y * view.scaleY * t.scale;
        ctx.strokeStyle = inlierMask[index] === false ? "#ef4444" : "#fff"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(tx, ty); ctx.stroke(); ctx.strokeRect(x - 3, y - 3, 6, 6);
    });
}

let overlayObjectUrl = "", overlayRequestKey = "";
async function renderPairedPreview() {
    const section = $("pairedPreviewSection"), image = $("pairedPreviewImage");
    if (!section || !image || !homographyValues || !views.camera.image || !views.ortho.image) {
        if (section) section.hidden = true;
        return;
    }
    const intersection = $("calibIntersectionId").value.trim(), approach = $("calibApproachId").value.trim();
    if (!intersection || !approach) return;
    const key = `${calibrationLoadVersion}|${calibrationSolveVersion}|${intersection}|${approach}|${homographyValues.join(",")}`;
    section.hidden = false;
    if (overlayRequestKey === key) return;
    overlayRequestKey = key;
    $("pairedPreviewSummary").textContent = "Building warped camera and orthophoto overlay…";
    try {
        const response = await fetch("/api/calibration/overlay", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({intersection_id: intersection, approach_id: approach, h_values: homographyValues, camera_source_id: views.camera.sourceId, ortho_grid: views.ortho.grid}),
        });
        if (!response.ok) {
            const data = await response.json().catch(() => ({}));
            throw new Error(data.detail || "Overlay could not be created");
        }
        const url = URL.createObjectURL(await response.blob());
        if (overlayRequestKey !== key) { URL.revokeObjectURL(url); return; }
        if (overlayObjectUrl) URL.revokeObjectURL(overlayObjectUrl);
        overlayObjectUrl = url;
        image.src = url;
        const pairs = Math.min(views.camera.points.length, views.ortho.points.length);
        $("pairedPreviewSummary").textContent = `${pairs} point pairs · ${calibrationQuality || "calculated"} quality · camera footprint blended over the orthophoto`;
    } catch (error) {
        if (overlayRequestKey !== key) return;
        overlayRequestKey = "";
        $("pairedPreviewSummary").textContent = error.message;
    }
}

function redraw() { drawView("camera"); drawView("ortho"); updateStatus(); renderPairedPreview(); }
function clearSolution() { calibrationSolveVersion++; homographyValues = null; calibrationQuality = null; projectedPoints = []; inlierMask = []; solveKind = ""; overlayRequestKey = ""; if (overlayObjectUrl) { URL.revokeObjectURL(overlayObjectUrl); overlayObjectUrl = ""; } $("saveHomographyButton").disabled = true; $("reprojectionInfo").hidden = true; $("pairedPreviewSection").hidden = true; redraw(); }
function clearAllPoints() { views.camera.points = []; views.ortho.points = []; pointHistory = []; clearSolution(); updatePointLists(); }

function handleCanvasClick(name, event) {
    const view = views[name]; if (!view.image || !views.camera.image || !views.ortho.image) return;
    const rect = view.canvas.getBoundingClientRect(), t = fitTransform(view);
    const imageX = (event.clientX - rect.left - t.x) / t.scale, imageY = (event.clientY - rect.top - t.y) / t.scale;
    if (imageX < 0 || imageY < 0 || imageX > view.image.naturalWidth || imageY > view.image.naturalHeight) return;
    view.points.push({x: Math.round(imageX / view.scaleX), y: Math.round(imageY / view.scaleY)}); pointHistory.push(name); clearSolution(); updatePointLists();
}

function updatePointLists() {
    for (const name of ["camera", "ortho"]) {
        $(name === "camera" ? "pointCountCamera" : "pointCountOrtho").textContent = views[name].points.length;
        $(name === "camera" ? "cameraPointList" : "orthoPointList").innerHTML = views[name].points.map((p, i) => `<p style="color:${pointColor(name,i)}">${i + 1}: (${p.x}, ${p.y})</p>`).join("");
    }
    $("undoPointButton").disabled = !pointHistory.length; updateStatus(); redraw();
}

function undoPoint() {
    if (!pointHistory.length) return;
    const cameraCount = views.camera.points.length, orthoCount = views.ortho.points.length;
    let name;
    if (cameraCount > orthoCount) name = "camera"; else if (orthoCount > cameraCount) name = "ortho"; else name = pointHistory[pointHistory.length - 1];
    const reverseIndex = [...pointHistory].reverse().indexOf(name); if (reverseIndex >= 0) pointHistory.splice(pointHistory.length - 1 - reverseIndex, 1);
    views[name].points.pop(); clearSolution(); updatePointLists();
}

function updateStatus(message = "") {
    const view = views[activeView], pairs = Math.min(views.camera.points.length, views.ortho.points.length);
    $("liveStatus").textContent = `Active: ${activeView}  |  Pairs: ${pairs}  |  Zoom: ${view.zoom.toFixed(2)}x  |  Pan: ${Math.round(view.panX)}, ${Math.round(view.panY)}${message ? `  |  ${message}` : ""}`;
}

function zoom(factor) { const view = views[activeView]; view.zoom = Math.max(.25, Math.min(16, view.zoom * factor)); clampPan(view); redraw(); }
function pan(direction) { const view = views[activeView]; if (direction === "reset") { view.panX = 0; view.panY = 0; } else { const step = Math.max(8, 70 / view.zoom); if (direction === "left") view.panX += step; if (direction === "right") view.panX -= step; if (direction === "up") view.panY += step; if (direction === "down") view.panY -= step; } clampPan(view); redraw(); }

function loadPreview(kind, file, messageElement, version = calibrationLoadVersion) {
    return new Promise((resolve, reject) => {
        const form = new FormData(); form.append("source_file", file); const xhr = new XMLHttpRequest(); xhr.open("POST", `/api/calibration/preview/${kind}`); xhr.responseType = "blob"; xhr.timeout = 300000;
        showMessage(messageElement, `Uploading ${file.name}…`, "info");
        xhr.upload.onprogress = event => {
            if (version !== calibrationLoadVersion || !event.lengthComputable) return;
            const percent = Math.round(event.loaded / event.total * 100);
            const label = kind === "ortho" ? "GeoTIFF" : "camera";
            showMessage(messageElement, percent < 100 ? `Uploading ${file.name}: ${percent}%` : `Upload complete. Processing ${label} preview…`, "info");
        };
        xhr.onload = () => { if (version !== calibrationLoadVersion) { resolve(); return; } if (xhr.status < 200 || xhr.status >= 300) { const reader = new FileReader(); reader.onload = () => { try { reject(new Error(JSON.parse(reader.result).detail)); } catch { reject(new Error(reader.result || `Could not load ${kind} image`)); } }; reader.readAsText(xhr.response); return; }
            const view = views[kind];
            const url = URL.createObjectURL(xhr.response), image = new Image(); image.onload = () => {
                URL.revokeObjectURL(url);
                if (version !== calibrationLoadVersion) { resolve(); return; }
                view.sourceId = xhr.getResponseHeader("X-Source-ID"); view.fullWidth = Number(xhr.getResponseHeader("X-Full-Width")); view.fullHeight = Number(xhr.getResponseHeader("X-Full-Height")); view.scaleX = Number(xhr.getResponseHeader("X-Scale-X")); view.scaleY = Number(xhr.getResponseHeader("X-Scale-Y")); view.crs = xhr.getResponseHeader("X-CRS") || ""; view.filename = file.name; view.grid = JSON.parse(xhr.getResponseHeader("X-Ortho-Grid") || "{}");
                view.image = image; view.empty.hidden = true;
                view.label.textContent = `${kind === "camera" ? "Camera screenshot" : "Orthophoto"} · ${file.name} · ${view.fullWidth} × ${view.fullHeight}`;
                redraw(); showMessage(messageElement, `Loaded ${file.name}.`, "success"); resolve();
            };
            image.onerror = () => { URL.revokeObjectURL(url); if (version === calibrationLoadVersion) reject(new Error("Image preview could not be decoded")); else resolve(); };
            image.src = url;
        }; xhr.onerror = () => version === calibrationLoadVersion ? reject(new Error(`Network error loading ${kind} image`)) : resolve(); xhr.ontimeout = () => version === calibrationLoadVersion ? reject(new Error(`Timed out loading ${kind} image`)) : resolve(); xhr.send(form);
    });
}

async function registerCamera() {
    const intersection = $("calibIntersectionId").value.trim(), approach = $("calibApproachId").value.trim(), input = $("cameraImageInput"); if (!intersection || !approach || !input.files.length) return showMessage($("cameraLoadMessage"), "Choose an intersection, approach, and camera image.", "error");
    const version = calibrationLoadVersion, file = input.files[0];
    const button = $("loadCameraButton"); button.disabled = true; try { const form = new FormData(); form.append("approach_id", approach); form.append("camera_file", file); await fetchJson(`/api/intersections/${encodeURIComponent(intersection)}/camera`, {method:"POST", body:form}); if (version !== calibrationLoadVersion) return; await loadRegisteredPair(); } catch (error) { showMessage($("cameraLoadMessage"), error.message, "error"); } finally { button.disabled = false; }
}

async function registerOrtho() {
    const intersection = $("calibIntersectionId").value.trim(), approach = $("calibApproachId").value.trim(), input = $("orthoImageInput"); if (!intersection || !approach || !input.files.length) return showMessage($("intersectionCreateMessage"), "Choose an intersection, approach, and GeoTIFF.", "error");
    const version = calibrationLoadVersion, file = input.files[0];
    const button = $("registerIntersectionButton"); button.disabled = true; try { const form = new FormData(); form.append("intersection_id", intersection); form.append("name", intersectionNames.get(intersection) || `Intersection ${intersection}`); form.append("approach_id", approach); form.append("ortho_file", file); await fetchJson("/api/intersections", {method:"POST",body:form}); if (version !== calibrationLoadVersion) return; await loadRegisteredIntersections(intersection, approach); if (version !== calibrationLoadVersion) return; await loadRegisteredPair(); showMessage($("intersectionCreateMessage"), `Registered intersection ${intersection}, ${approach}.`, "success"); } catch(error) { showMessage($("intersectionCreateMessage"), error.message, "error"); } finally { button.disabled = false; }
}

function populateApproaches(preferred = "") {
    const intersection = $("calibIntersectionId").value;
    const approaches = [...new Set(registeredIntersectionRecords
        .filter(record => String(record.intersection_id) === intersection)
        .map(record => String(record.approach_id)))].sort();
    const select = $("calibApproachId");
    select.innerHTML = '<option value="">Select approach</option>' + approaches.map(value => `<option value="${escapeHtml(value)}">${escapeHtml(value)}</option>`).join("");
    select.disabled = !approaches.length;
    if (preferred && approaches.includes(preferred)) select.value = preferred;
    else if (approaches.length === 1) select.value = approaches[0];
}
async function loadRegisteredIntersections(selected = "", preferredApproach = "") {
    const version = calibrationLoadVersion;
    const [assetRecords, optionRecords] = await Promise.all([
        fetchJson("/api/intersections"),
        fetchJson("/api/intersections/options"),
    ]);
    if (version !== calibrationLoadVersion) return;
    registeredIntersectionRecords = optionRecords;
    registeredIntersectionApproaches = new Set(assetRecords.map(r => keyFor(String(r.intersection_id), String(r.approach_id))));
    intersectionNames = new Map(assetRecords.map(record => [String(record.intersection_id), String(record.name || "")]));
    const ids = [...new Set(optionRecords.map(r => String(r.intersection_id)))].sort((a,b)=>a.localeCompare(b,undefined,{numeric:true}));
    $("calibIntersectionId").innerHTML = '<option value="">Select intersection</option>' + ids.map(id => `<option value="${escapeHtml(id)}">Intersection ${escapeHtml(id)}${intersectionNames.get(id) ? ` · ${escapeHtml(intersectionNames.get(id))}` : ""}</option>`).join("");
    if (selected && ids.includes(String(selected))) $("calibIntersectionId").value = String(selected);
    populateApproaches(preferredApproach);
}
async function blobAsFile(url, filename) { const response = await fetch(url, {cache:"no-store"}); if (!response.ok) throw new Error(response.status === 404 ? "Not found" : "Image could not be loaded"); const blob = await response.blob(); return new File([blob], filename, {type:blob.type}); }

async function loadRegisteredCamera(version = calibrationLoadVersion) {
    const intersection = $("calibIntersectionId").value.trim(), approach = $("calibApproachId").value.trim();
    if (!intersection || !approach) return;
    try {
        const query = `approach_id=${encodeURIComponent(approach)}`;
        const response = await fetch(`/api/intersections/${encodeURIComponent(intersection)}/camera-info?${query}`, {cache:"no-store"});
        if (version !== calibrationLoadVersion) return;
        if (response.status === 404) return showMessage($("cameraLoadMessage"), "No saved camera image for this approach.", "info");
        if (!response.ok) throw new Error("Could not read camera registration");
        const info = await response.json();
        const file = await blobAsFile(`/api/intersections/${encodeURIComponent(intersection)}/camera?${query}&v=${encodeURIComponent(info.created_at || Date.now())}`, info.image_filename);
        if (version !== calibrationLoadVersion) return;
        await loadPreview("camera", file, $("cameraLoadMessage"), version);
    } catch(error) { if (version === calibrationLoadVersion) showMessage($("cameraLoadMessage"), error.message, "error"); }
}
async function loadRegisteredOrtho(version = calibrationLoadVersion) {
    const intersection = $("calibIntersectionId").value.trim(), approach = $("calibApproachId").value.trim();
    if (!intersection || !approach || !registeredIntersectionApproaches.has(keyFor(intersection, approach))) return;
    try {
        const query = `approach_id=${encodeURIComponent(approach)}`;
        const info = await fetchJson(`/api/intersections/${encodeURIComponent(intersection)}?${query}`, {cache:"no-store"});
        if (version !== calibrationLoadVersion) return;
        const file = await blobAsFile(`/api/intersections/${encodeURIComponent(intersection)}/ortho?${query}&v=${encodeURIComponent(info.created_at || Date.now())}`, info.ortho_filename);
        if (version !== calibrationLoadVersion) return;
        await loadPreview("ortho", file, $("orthoLoadMessage"), version);
    } catch(error) { if (version === calibrationLoadVersion) showMessage($("orthoLoadMessage"), error.message, "error"); }
}
async function loadRegisteredPair() {
    const version = ++calibrationLoadVersion;
    clearAllPoints();
    $("cameraImageInput").value = "";
    $("orthoImageInput").value = "";
    for (const [name, view] of Object.entries(views)) {
        view.image = null; view.sourceId = null; view.filename = "";
        view.fullWidth = 0; view.fullHeight = 0; view.grid = null;
        view.empty.hidden = false; view.label.textContent = `${name === "camera" ? "Camera screenshot" : "Orthophoto"} · not loaded`;
    }
    redraw();
    await Promise.all([loadRegisteredCamera(version), loadRegisteredOrtho(version)]);
}

async function loadSavedCalibration() {
    const version = calibrationLoadVersion;
    const intersection = $("calibIntersectionId").value, approach = $("calibApproachId").value;
    if (!intersection || !approach) return showMessage($("calibrationMessage"), "Select an intersection and approach first.", "error");
    try {
        const tag = $("calibTag").value || "cam_to_map";
        const record = await fetchJson(`/api/calibration/${encodeURIComponent(intersection)}/${encodeURIComponent(approach)}?tag=${encodeURIComponent(tag)}`);
        const history = await fetchJson(`/api/calibration/records/${encodeURIComponent(intersection)}`);
        const audit = (history.audits || []).find(a => a.approach_id === approach && a.tag === tag && JSON.stringify(a.h_values) === JSON.stringify(record.h_values));
        if (version !== calibrationLoadVersion || tag !== ($("calibTag").value || "cam_to_map")) return;
        const loading = loadRegisteredPair(), pairVersion = calibrationLoadVersion;
        await loading;
        if (pairVersion !== calibrationLoadVersion || tag !== ($("calibTag").value || "cam_to_map")) return;
        if (intersection !== $("calibIntersectionId").value || approach !== $("calibApproachId").value) return;
        const cameraFile = await blobAsFile(`/api/calibration/${encodeURIComponent(intersection)}/${encodeURIComponent(approach)}/camera?tag=${encodeURIComponent(tag)}`, audit?.camera_filename || "saved-calibration.png");
        if (pairVersion !== calibrationLoadVersion || tag !== ($("calibTag").value || "cam_to_map")) return;
        await loadPreview("camera", cameraFile, $("cameraLoadMessage"), pairVersion);
        if (pairVersion !== calibrationLoadVersion || tag !== ($("calibTag").value || "cam_to_map")) return;
        views.camera.points = (audit?.camera_points || []).map(p => ({x:p[0], y:p[1]}));
        views.ortho.points = (audit?.ortho_points || []).map(p => ({x:p[0], y:p[1]}));
        pointHistory = Array.from({length:Math.min(views.camera.points.length, views.ortho.points.length)}, () => ["camera", "ortho"]).flat();
        homographyValues = record.h_values;
        solveKind = "robust";
        calibrationQuality = audit?.quality?.quality || "saved";
        projectedPoints = audit?.quality?.projected_points || [];
        inlierMask = audit?.quality?.inlier_mask || [];
        const quality = audit?.quality;
        $("reprojectionInfo").hidden = !quality;
        if (quality) $("reprojectionInfo").textContent = `Saved calibration · ${quality.inlier_count}/${quality.total_points} inliers · P95 error ${Number(quality.p95_reprojection_error).toFixed(2)} px · ${quality.quality_issues?.join("; ") || "Quality checks passed"}`;
        $("calibNote").value = record.note || "";
        updatePointLists();
        redraw();
        showMessage($("calibrationMessage"), `Loaded saved calibration from ${record.created_at}.${audit ? " Saved point pairs restored." : " Original point pairs are unavailable; the saved transform and overlay are loaded."}`, "success");
    } catch (error) { showMessage($("calibrationMessage"), error.message, "error"); }
}

function exportCalibration() {
    const intersection = $("calibIntersectionId").value.trim();
    const approach = $("calibApproachId").value.trim();
    if (!intersection || !approach) return showMessage($("calibrationMessage"), "Select an intersection and approach first.", "error");
    if (!homographyValues) return showMessage($("calibrationMessage"), "Load or solve a calibration before exporting it.", "error");
    const pairs = Math.min(views.camera.points.length, views.ortho.points.length);
    const data = {
        format: "trackermalt-calibration",
        version: 1,
        intersection_id: intersection,
        approach_id: approach,
        tag: $("calibTag").value.trim(),
        note: $("calibNote").value.trim(),
        method: solveKind,
        quality: calibrationQuality,
        h_values: homographyValues,
        cam_pts: views.camera.points.slice(0, pairs).map(point => [point.x, point.y]),
        map_pts: views.ortho.points.slice(0, pairs).map(point => [point.x, point.y]),
        camera_size: [views.camera.fullWidth, views.camera.fullHeight],
        ortho_size: [views.ortho.fullWidth, views.ortho.fullHeight],
        camera_filename: views.camera.filename,
        ortho_filename: views.ortho.filename,
        ortho_crs: views.ortho.crs,
        ortho_grid: views.ortho.grid,
        exported_at: new Date().toISOString(),
    };
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
    link.download = `calibration_${intersection}_${approach}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
    showMessage($("calibrationMessage"), "Calibration JSON exported.", "success");
}

async function importCalibration(file) {
    const targetIntersection = $("calibIntersectionId").value.trim();
    const targetApproach = $("calibApproachId").value.trim();
    if (!targetIntersection || !targetApproach) return showMessage($("calibrationMessage"), "Select the destination intersection and approach before importing.", "error");
    if (!views.camera.image || !views.ortho.image) return showMessage($("calibrationMessage"), "The destination camera image and orthophoto must be loaded before importing.", "error");
    const cameraImage = views.camera.image, orthoImage = views.ortho.image;
    try {
        const data = JSON.parse(await file.text());
        if (targetIntersection !== $("calibIntersectionId").value.trim() || targetApproach !== $("calibApproachId").value.trim() || cameraImage !== views.camera.image || orthoImage !== views.ortho.image) throw new Error("The selected images changed during import. Import again for the selected approach.");
        if (data.format && data.format !== "trackermalt-calibration") throw new Error("This is not a TrackerMALT calibration file.");
        const hasMatrix = data.h_values !== undefined;
        if (hasMatrix && (!Array.isArray(data.h_values) || data.h_values.length !== 9 || !data.h_values.every(value => Number.isFinite(Number(value))))) throw new Error("Calibration JSON must contain 9 numeric homography values.");
        if (!hasMatrix && Array.isArray(data.cam_pts) && Array.isArray(data.map_pts)) {
            // RoadPairer trims an unfinished last pair when loading its point file.
            const pairs = Math.min(data.cam_pts.length, data.map_pts.length);
            data.cam_pts = data.cam_pts.slice(0, pairs);
            data.map_pts = data.map_pts.slice(0, pairs);
        }
        if (!Array.isArray(data.cam_pts) || !Array.isArray(data.map_pts) || data.cam_pts.length !== data.map_pts.length || !data.cam_pts.length) throw new Error("Calibration JSON must contain complete camera/map point pairs.");
        const validPoint = point => Array.isArray(point) && point.length >= 2 && Number.isFinite(Number(point[0])) && Number.isFinite(Number(point[1]));
        if (!data.cam_pts.every(validPoint) || !data.map_pts.every(validPoint)) throw new Error("Every imported point must be a numeric [x, y] pair.");
        for (const [label, imported, actual] of [["camera", data.camera_size, [views.camera.fullWidth, views.camera.fullHeight]], ["orthophoto", data.ortho_size, [views.ortho.fullWidth, views.ortho.fullHeight]]]) {
            if (Array.isArray(imported) && imported.length === 2 && imported.some((value, index) => Number(value) !== Number(actual[index]))) throw new Error(`The ${label} dimensions do not match the selected destination.`);
        }
        if (data.ortho_grid) {
            const gridKey = grid => JSON.stringify([grid?.size, grid?.transform, grid?.crs, grid?.unit_scale]);
            if (gridKey(data.ortho_grid) !== gridKey(views.ortho.grid)) throw new Error("Imported points belong to a different map grid. Load their original orthophoto or redraw the points.");
        } else {
            const savedMap = String(data.ortho || data.ortho_filename || "").split(/[\\/]/).pop();
            if (savedMap && savedMap.toLowerCase() !== views.ortho.filename.toLowerCase()) throw new Error(`These points were saved for ${savedMap}. Load that orthophoto before importing.`);
        }
        for (const [label, points, view] of [["camera", data.cam_pts, views.camera], ["orthophoto", data.map_pts, views.ortho]]) {
            if (points.some(point => Number(point[0]) < 0 || Number(point[1]) < 0 || Number(point[0]) >= view.fullWidth || Number(point[1]) >= view.fullHeight)) throw new Error(`Imported ${label} points are outside the selected image.`);
        }
        clearSolution();
        views.camera.points = data.cam_pts.map(point => ({x:Number(point[0]), y:Number(point[1])}));
        views.ortho.points = data.map_pts.map(point => ({x:Number(point[0]), y:Number(point[1])}));
        pointHistory = Array.from({length:data.cam_pts.length}, () => ["camera", "ortho"]).flat();
        homographyValues = hasMatrix ? data.h_values.map(Number) : null;
        calibrationQuality = hasMatrix ? (typeof data.quality === "string" ? data.quality : data.quality?.quality || "imported") : null;
        projectedPoints = [];
        inlierMask = [];
        solveKind = hasMatrix ? "robust" : "";
        if (data.tag) $("calibTag").value = String(data.tag);
        if (data.note) $("calibNote").value = String(data.note);
        $("saveHomographyButton").disabled = !hasMatrix || data.cam_pts.length < 6;
        $("reprojectionInfo").hidden = false;
        $("reprojectionInfo").textContent = `Imported ${data.cam_pts.length} point pairs from Intersection ${data.intersection_id || "unknown"} / ${data.approach_id || "unknown"}. Save to store them for Intersection ${targetIntersection} / ${targetApproach}.`;
        updatePointLists();
        showMessage($("calibrationMessage"), hasMatrix ? "Calibration imported. Review the overlay, then save it to the selected destination." : "RoadPairer points imported. Solve robust calibration before saving; at least 6 complete pairs are required to save.", "success");
    } catch (error) {
        showMessage($("calibrationMessage"), error.message, "error");
    } finally {
        $("calibrationFileInput").value = "";
    }
}

async function solve(method) {
    const minimum = method === "piecewise_affine" ? 3 : 4, pairs = Math.min(views.camera.points.length, views.ortho.points.length); if (pairs < minimum) return showMessage($("calibrationMessage"), `${minimum} complete point pairs are required.`, "error");
    clearSolution();
    const version = calibrationSolveVersion;
    const labels = {robust:"robust MAGSAC++", least_squares:"least squares", piecewise_affine:"piecewise affine"}; showMessage($("calibrationMessage"), `Solving ${labels[method]}…`, "info");
    try { const data = await fetchJson("/api/calibration/compute", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({method,camera_points:views.camera.points.slice(0,pairs).map(p=>[p.x,p.y]),ortho_points:views.ortho.points.slice(0,pairs).map(p=>[p.x,p.y]),camera_size:[views.camera.fullWidth,views.camera.fullHeight],ortho_size:[views.ortho.fullWidth,views.ortho.fullHeight]})}); if (version !== calibrationSolveVersion) return; homographyValues = data.h_values; calibrationQuality = data.quality; projectedPoints = data.projected_points; inlierMask = data.inlier_mask; solveKind = method; const result = $("reprojectionInfo"); result.hidden = false; result.innerHTML = `<strong>${escapeHtml(data.method)}</strong><br>Pairs: ${data.total_points} · Inliers: ${data.inlier_count} (${data.inlier_percent.toFixed(1)}%)<br>RMSE: ${Number(data.rmse_reprojection_error).toFixed(2)} px · Median: ${data.median_reprojection_error.toFixed(2)} px · P95: ${data.p95_reprojection_error.toFixed(2)} px<br>Quality: ${escapeHtml(data.quality)}${data.quality_issues.length ? `<br>Review: ${escapeHtml(data.quality_issues.join("; "))}` : ""}`; $("saveHomographyButton").disabled = method !== "robust" || data.quality !== "pass"; redraw(); showMessage($("calibrationMessage"), method === "robust" && data.quality === "pass" ? `${data.method} completed. Click “Save calibration to ClickHouse” to persist it.` : `${data.method} completed.`, data.quality === "review" ? "info" : "success"); } catch(error) { showMessage($("calibrationMessage"), error.message, "error"); }
}

async function saveCalibration() {
    if (!homographyValues || solveKind !== "robust") return showMessage($("calibrationMessage"), "Solve a robust homography first.", "error"); const intersection = $("calibIntersectionId").value.trim(), approach = $("calibApproachId").value.trim(), tag = $("calibTag").value.trim(); if (!intersection || !approach || !tag) return showMessage($("calibrationMessage"), "Intersection, approach, and tag are required.", "error"); const pairs = Math.min(views.camera.points.length, views.ortho.points.length), button = $("saveHomographyButton"); button.disabled = true;
    const loadVersion = calibrationLoadVersion, solveVersion = calibrationSolveVersion;
    try { const data = await fetchJson("/api/calibration/save", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({intersection_id:intersection,approach_id:approach,tag,note:$("calibNote").value.trim(),h_values:homographyValues,camera_points:views.camera.points.slice(0,pairs).map(p=>[p.x,p.y]),ortho_points:views.ortho.points.slice(0,pairs).map(p=>[p.x,p.y]),camera_size:[views.camera.fullWidth,views.camera.fullHeight],ortho_size:[views.ortho.fullWidth,views.ortho.fullHeight],camera_filename:views.camera.filename,camera_source_id:views.camera.sourceId || "",ortho_filename:views.ortho.filename,ortho_crs:views.ortho.crs,ortho_grid:views.ortho.grid})}); if (loadVersion !== calibrationLoadVersion || solveVersion !== calibrationSolveVersion) return; homographyValues = data.h_values; calibrationQuality = data.quality.quality; projectedPoints = data.quality.projected_points; inlierMask = data.quality.inlier_mask; redraw(); showMessage($("calibrationMessage"), `Saved to ClickHouse. Audit: ${data.audit_id || "created"}.`, "success"); } catch(error) { if (loadVersion === calibrationLoadVersion && solveVersion === calibrationSolveVersion) showMessage($("calibrationMessage"), error.message, "error"); } finally { if (loadVersion === calibrationLoadVersion && solveVersion === calibrationSolveVersion) button.disabled = calibrationQuality !== "pass"; }
}

async function importPoints(file) { try { const data = JSON.parse(await file.text()); if (!Array.isArray(data.cam_pts) || !Array.isArray(data.map_pts)) throw new Error("JSON must contain cam_pts and map_pts arrays"); const length = Math.min(data.cam_pts.length, data.map_pts.length); if (!length) throw new Error("Point file contains no complete pairs"); const valid = p => Array.isArray(p) && p.length >= 2 && Number.isFinite(Number(p[0])) && Number.isFinite(Number(p[1])); if (!data.cam_pts.slice(0,length).every(valid) || !data.map_pts.slice(0,length).every(valid)) throw new Error("Every point must be a numeric [x, y] pair"); views.camera.points = data.cam_pts.slice(0,length).map(p=>({x:Number(p[0]),y:Number(p[1])})); views.ortho.points = data.map_pts.slice(0,length).map(p=>({x:Number(p[0]),y:Number(p[1])})); pointHistory = Array.from({length},()=>["camera","ortho"]).flat(); clearSolution(); updatePointLists(); showMessage($("calibrationMessage"), `Loaded ${length} complete point pairs${data.cam_pts.length !== data.map_pts.length ? "; unequal trailing points were trimmed" : ""}.`, "success"); } catch(error) { showMessage($("calibrationMessage"), error.message, "error"); } }

async function showHistory() { const intersection = $("calibIntersectionId").value.trim(); if (!intersection) return showMessage($("calibrationMessage"), "Select an intersection first.", "error"); try { const data = await fetchJson(`/api/calibration/records/${encodeURIComponent(intersection)}`); $("calibrationHistory").innerHTML = data.records.length ? `<div class="table-wrapper"><table><thead><tr><th>Created</th><th>Approach</th><th>Tag</th><th>Note</th></tr></thead><tbody>${data.records.map(r=>`<tr><td>${escapeHtml(r.created_at)}</td><td>${escapeHtml(r.approach_id)}</td><td>${escapeHtml(r.tag)}</td><td>${escapeHtml(r.note||"")}</td></tr>`).join("")}</tbody></table></div>` : "No saved calibrations."; $("historyDialog").showModal(); } catch(error) { showMessage($("calibrationMessage"), error.message, "error"); } }

function installSplitter(splitter, orientation) { splitter.addEventListener("pointerdown", event => { splitter.setPointerCapture(event.pointerId); splitter.classList.add("dragging"); const move = e => { if (orientation === "row") { const box = $("viewStack").getBoundingClientRect(), top = Math.max(150, Math.min(box.height - 155, e.clientY - box.top)); $("viewStack").style.gridTemplateRows = `${top}px 5px minmax(150px,1fr)`; } else { const shell = $("calibrationShell"), box = shell.getBoundingClientRect(), controls = Math.max(340, Math.min(700, box.right - e.clientX)); shell.style.gridTemplateColumns = `minmax(150px,1fr) 5px ${controls}px`; } redraw(); }; const up = () => { splitter.classList.remove("dragging"); splitter.removeEventListener("pointermove", move); splitter.removeEventListener("pointerup", up); }; splitter.addEventListener("pointermove", move); splitter.addEventListener("pointerup", up); }); }

Object.entries(views).forEach(([name, view]) => { view.pane.addEventListener("mouseenter",()=>setActive(name)); view.canvas.addEventListener("click",e=>handleCanvasClick(name,e)); new ResizeObserver(()=>drawView(name)).observe(view.pane); });
$("zoomInButton").onclick=()=>zoom(1.25); $("zoomOutButton").onclick=()=>zoom(1/1.25); document.querySelectorAll("[data-pan]").forEach(b=>b.onclick=()=>pan(b.dataset.pan)); $("undoPointButton").onclick=undoPoint; $("clearPointsButton").onclick=clearAllPoints; $("loadCameraButton").onclick=registerCamera; $("registerIntersectionButton").onclick=registerOrtho; $("computeHomographyButton").onclick=()=>solve("robust"); $("solveLsqButton").onclick=()=>solve("least_squares"); $("solvePwaButton").onclick=()=>solve("piecewise_affine"); $("loadSavedCalibrationButton").onclick=loadSavedCalibration; $("exportCalibrationButton").onclick=exportCalibration; $("importCalibrationButton").onclick=()=>$("calibrationFileInput").click(); $("calibrationFileInput").onchange=e=>e.target.files[0]&&importCalibration(e.target.files[0]); $("saveHomographyButton").onclick=saveCalibration; $("loadCalibrationHistoryButton").onclick=showHistory; $("calibIntersectionId").onchange=async()=>{populateApproaches(); await loadRegisteredPair();}; $("calibApproachId").onchange=loadRegisteredPair;
document.addEventListener("keydown", event => { if (["INPUT","TEXTAREA"].includes(document.activeElement.tagName)) return; const key=event.key.toLowerCase(); if (["+","=","]"].includes(key)) zoom(1.25); else if (["-","["].includes(key)) zoom(1/1.25); else if (["arrowleft","a"].includes(key)) pan("left"); else if (["arrowright","d"].includes(key)) pan("right"); else if (["arrowup","w"].includes(key)) pan("up"); else if (["arrowdown","s"].includes(key)) pan("down"); else if (key==="u") undoPoint(); else if (key==="q") location.href="/"; else return; event.preventDefault(); });
installSplitter($("rowSplitter"),"row"); installSplitter($("columnSplitter"),"column"); updatePointLists();
const initialSelection = new URLSearchParams(window.location.search);
loadRegisteredIntersections(initialSelection.get("intersection_id") || "", initialSelection.get("approach_id") || "")
    .then(() => { if ($("calibIntersectionId").value && $("calibApproachId").value) return loadRegisteredPair(); })
    .catch(error=>showMessage($("calibrationMessage"),error.message,"error"));
