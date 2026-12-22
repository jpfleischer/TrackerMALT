const intersectionIdInput = document.getElementById("geometryIntersectionId");
const approachIdInput = document.getElementById("geometryApproachId");
const sourceFileInput = document.getElementById("geometrySourceFile");
const loadOrthoButton = document.getElementById("loadGeometryImageButton");
const loadMessage = document.getElementById("geometryLoadMessage");
const stopbarModeBtn = document.getElementById("stopbarModeButton");
const dividerModeBtn = document.getElementById("dividerModeButton");
const stopbarList = document.getElementById("stopbarPointList");
const dividerList = document.getElementById("dividerPointList");
const undoBtn = document.getElementById("undoGeometryPointButton");
const clearBtn = document.getElementById("clearGeometryButton");
const saveBtn = document.getElementById("saveGeometryButton");
const noteInput = document.getElementById("geometryNote");
const geometryMessage = document.getElementById("geometryMessage");
const geometryStatus = document.getElementById("geometryStatus");
const canvas = document.getElementById("geometryCanvas");
const ctx = canvas ? canvas.getContext("2d") : null;

let geometryImage = null;
let geometrySourceId = null;
let fullWidth = 0;
let fullHeight = 0;
let scaleX = 1;
let scaleY = 1;
let geometrySelectionVersion = 0;
let geometryGrid = null;

let currentMode = "stopbar";
let stopbarPoints = [];
let dividerPoints = [];
let registeredIntersectionApproaches = new Set();
let knownIntersectionApproaches = [];

function intersectionApproachKey(intersectionId, approachId) {
    return `${intersectionId}\u0000${approachId}`;
}

const COLOR_STOPBAR = "#d7191c";
const COLOR_DIVIDER = "#225ea8";

if (loadOrthoButton) {
    loadOrthoButton.addEventListener("click", loadRegisteredGeometryImage);
}

intersectionIdInput.addEventListener("change", () => {
    invalidateGeometryMap();
    populateGeometryApproaches();
});
approachIdInput.addEventListener("change", invalidateGeometryMap);

if (stopbarModeBtn) {
    stopbarModeBtn.addEventListener("click", () => setMode("stopbar"));
}

if (dividerModeBtn) {
    dividerModeBtn.addEventListener("click", () => setMode("divider"));
}

if (canvas) {
    canvas.addEventListener("click", handleCanvasClick);
}

if (undoBtn) {
    undoBtn.addEventListener("click", undoPoint);
}

if (clearBtn) {
    clearBtn.addEventListener("click", clearGeometry);
}

if (saveBtn) {
    saveBtn.addEventListener("click", saveGeometry);
}

function setMode(mode) {
    currentMode = mode;

    if (stopbarModeBtn && dividerModeBtn) {
        if (mode === "stopbar") {
            stopbarModeBtn.classList.add("active");
            dividerModeBtn.classList.remove("active");
        } else {
            dividerModeBtn.classList.add("active");
            stopbarModeBtn.classList.remove("active");
        }
    }
}

function updateUI() {
    if (stopbarList) {
        stopbarList.innerHTML = stopbarPoints.length === 0
            ? "No points selected."
            : stopbarPoints.map((p, i) =>
                `<p>Point ${i + 1}: (${p.fullX}, ${p.fullY})</p>`
            ).join("");
    }

    if (dividerList) {
        dividerList.innerHTML = dividerPoints.length === 0
            ? "No points selected."
            : dividerPoints.map((p, i) =>
                `<p>Point ${i + 1}: (${p.fullX}, ${p.fullY})</p>`
            ).join("");
    }

    const stopbarStatusEl = document.getElementById("stopbarStatus");
    const dividerStatusEl = document.getElementById("dividerStatus");

    if (stopbarStatusEl) {
        stopbarStatusEl.textContent =
            stopbarPoints.length === 2 ? "Ready" : `${stopbarPoints.length}/2`;
    }

    if (dividerStatusEl) {
        dividerStatusEl.textContent =
            dividerPoints.length === 2 ? "Ready" : `${dividerPoints.length}/2`;
    }

    if (saveBtn) {
        saveBtn.disabled = !(
            stopbarPoints.length === 2
            && dividerPoints.length === 2
            && geometrySourceId
        );
    }
}

function drawLineAndPoints(points, color) {
    if (!ctx || points.length === 0) {
        return;
    }

    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;

    if (points.length === 2) {
        ctx.beginPath();
        ctx.moveTo(points[0].dispX, points[0].dispY);
        ctx.lineTo(points[1].dispX, points[1].dispY);
        ctx.stroke();
    }

    points.forEach((point) => {
        ctx.beginPath();
        ctx.arc(point.dispX, point.dispY, 5, 0, Math.PI * 2);
        ctx.fill();
    });
}

function drawCanvas() {
    if (!geometryImage || !ctx) {
        return;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(geometryImage, 0, 0, canvas.width, canvas.height);

    drawLineAndPoints(stopbarPoints, COLOR_STOPBAR);
    drawLineAndPoints(dividerPoints, COLOR_DIVIDER);
    if (typeof drawGeometryCamera === "function") drawGeometryCamera();
}

function handleCanvasClick(event) {
    if (!geometryImage) {
        return;
    }

    const rect = canvas.getBoundingClientRect();
    const canvasScaleX = canvas.width / rect.width;
    const canvasScaleY = canvas.height / rect.height;

    // Match the desktop pairer: round once, in full-resolution map pixels.
    const dispX = (event.clientX - rect.left) * canvasScaleX;
    const dispY = (event.clientY - rect.top) * canvasScaleY;

    const fullX = Math.round(dispX / scaleX);
    const fullY = Math.round(dispY / scaleY);

    const point = { dispX, dispY, fullX, fullY };

    if (currentMode === "stopbar") {
        stopbarPoints = stopbarPoints.length === 2
            ? [point]
            : [...stopbarPoints, point];
    } else {
        dividerPoints = dividerPoints.length === 2
            ? [point]
            : [...dividerPoints, point];
    }

    updateUI();
    drawCanvas();
}

function undoPoint() {
    if (currentMode === "stopbar" && stopbarPoints.length > 0) {
        stopbarPoints.pop();
    } else if (currentMode === "divider" && dividerPoints.length > 0) {
        dividerPoints.pop();
    }

    updateUI();
    drawCanvas();
}

function clearGeometry() {
    stopbarPoints = [];
    dividerPoints = [];

    updateUI();
    drawCanvas();

    showMessage(geometryMessage, "Geometry cleared.", "info");
}

function invalidateGeometryMap() {
    geometrySelectionVersion++;
    geometryGrid = null;
    if (typeof resetGeometryCamera === "function") resetGeometryCamera();
    geometrySourceId = null;
    geometryImage = null;
    stopbarPoints = [];
    dividerPoints = [];
    sourceFileInput.value = "";
    canvas.style.display = "none";
    const placeholder = document.getElementById("geometryCanvasPlaceholder");
    if (placeholder) placeholder.style.display = "block";
    const progress = document.getElementById("loadProgressContainer");
    if (progress) progress.style.display = "none";
    loadOrthoButton.disabled = false;
    loadOrthoButton.textContent = "Load Geometry";
    if (geometryStatus) geometryStatus.textContent = "Load the selected approach's map";
    updateUI();
}

function loadGeometryImage() {
    if (!sourceFileInput || !sourceFileInput.files.length) {
        showMessage(
            loadMessage,
            "Select a GeoTIFF first.",
            "error"
        );
        return;
    }

    const file = sourceFileInput.files[0];
    invalidateGeometryMap();
    const version = geometrySelectionVersion;
    const formData = new FormData();
    formData.append("source_file", file);

    const progressContainer =
        document.getElementById("loadProgressContainer");

    const progressBar =
        document.getElementById("loadProgressBar");

    const progressLabel =
        document.getElementById("loadProgressLabel");

    loadOrthoButton.disabled = true;
    loadOrthoButton.textContent = "Loading";

    if (progressContainer) {
        progressContainer.style.display = "block";
    }

    if (progressBar) {
        progressBar.style.width = "0%";
    }

    if (progressLabel) {
        progressLabel.textContent = "Uploading GeoTIFF for preview";
    }

    const request = new XMLHttpRequest();
    request.open("POST", "/api/geometry/preview");
    request.responseType = "blob";
    request.timeout = 300000;

    request.upload.addEventListener("progress", (event) => {
        if (version !== geometrySelectionVersion) return;
        if (!event.lengthComputable || !progressBar || !progressLabel) {
            return;
        }

        const percentage = Math.round(
            (event.loaded / event.total) * 70
        );

        progressBar.style.width = `${percentage}%`;
        progressLabel.textContent = `Uploading: ${percentage}%`;
    });

    request.onload = () => {
        if (version !== geometrySelectionVersion) return;
        loadOrthoButton.disabled = false;
        loadOrthoButton.textContent = "Load Geometry";

        if (request.status < 200 || request.status >= 300) {
            readBlobError(
                request.response,
                loadMessage,
                "Could not load orthophoto."
            );

            if (progressContainer) {
                progressContainer.style.display = "none";
            }

            return;
        }

        geometrySourceId =
            request.getResponseHeader("X-Source-ID");

        fullWidth = Number(
            request.getResponseHeader("X-Full-Width")
        );

        fullHeight = Number(
            request.getResponseHeader("X-Full-Height")
        );

        const displayWidth = Number(
            request.getResponseHeader("X-Display-Width")
        );

        const displayHeight = Number(
            request.getResponseHeader("X-Display-Height")
        );

        scaleX = Number(
            request.getResponseHeader("X-Scale-X")
        );

        scaleY = Number(
            request.getResponseHeader("X-Scale-Y")
        );

        if (
            !geometrySourceId
            || !displayWidth
            || !displayHeight
            || !scaleX
            || !scaleY
        ) {
            showMessage(
                loadMessage,
                "Preview response is missing image metadata.",
                "error"
            );

            if (progressContainer) {
                progressContainer.style.display = "none";
            }

            return;
        }

        geometryGrid = JSON.parse(request.getResponseHeader("X-Ortho-Grid") || "null");

        const previewUrl =
            window.URL.createObjectURL(request.response);

        geometryImage = new Image();

        geometryImage.onload = () => {
            if (version !== geometrySelectionVersion) {
                window.URL.revokeObjectURL(previewUrl);
                return;
            }
            canvas.width = displayWidth;
            canvas.height = displayHeight;
            canvas.style.display = "block";

            const placeholder = document.getElementById(
                "geometryCanvasPlaceholder"
            );

            if (placeholder) {
                placeholder.style.display = "none";
            }

            if (geometryStatus) {
                geometryStatus.textContent =
                    `${fullWidth} x ${fullHeight} pixels`;
            }

            stopbarPoints = [];
            dividerPoints = [];

            updateUI();
            drawCanvas();
            loadSavedGeometry({onlyIfUnedited:true});

            if (progressBar) {
                progressBar.style.width = "100%";
            }

            if (progressLabel) {
                progressLabel.textContent = "Preview ready";
            }

            showMessage(
                loadMessage,
                `Loaded ${file.name}. ` +
                `Full resolution: ${fullWidth} x ${fullHeight} pixels.`,
                "success"
            );

            window.URL.revokeObjectURL(previewUrl);

            window.setTimeout(() => {
                if (progressContainer) {
                    progressContainer.style.display = "none";
                }
            }, 800);
        };

        geometryImage.onerror = () => {
            if (version !== geometrySelectionVersion) {
                window.URL.revokeObjectURL(previewUrl);
                return;
            }
            showMessage(
                loadMessage,
                "The preview image could not be displayed.",
                "error"
            );

            window.URL.revokeObjectURL(previewUrl);
        };

        geometryImage.src = previewUrl;
    };

    request.onerror = () => {
        if (version !== geometrySelectionVersion) return;
        loadOrthoButton.disabled = false;
        loadOrthoButton.textContent = "Load Geometry";

        if (progressContainer) {
            progressContainer.style.display = "none";
        }

        showMessage(
            loadMessage,
            "Network error while loading orthophoto.",
            "error"
        );
    };

    request.ontimeout = () => {
        if (version !== geometrySelectionVersion) return;
        loadOrthoButton.disabled = false;
        loadOrthoButton.textContent = "Load Geometry";

        if (progressContainer) {
            progressContainer.style.display = "none";
        }

        showMessage(
            loadMessage,
            "The orthophoto preview request timed out.",
            "error"
        );
    };

    request.send(formData);
}

async function loadIntersectionOptions() {
    try {
        const [intersections, options] = await Promise.all([
            fetchJson("/api/intersections"),
            fetchJson("/api/intersections/options"),
        ]);
        registeredIntersectionApproaches = new Set(
            intersections.map((item) => intersectionApproachKey(
                String(item.intersection_id), String(item.approach_id)
            ))
        );
        knownIntersectionApproaches = options;
        const names = new Map(intersections.map(item => [String(item.intersection_id), String(item.name || "")]));
        const ids = [...new Set(options.map(item => String(item.intersection_id)))]
            .sort((a, b) => a.localeCompare(b, undefined, {numeric: true}));
        intersectionIdInput.innerHTML = '<option value="">Select intersection</option>'
            + ids.map(id => `<option value="${escapeHtml(id)}">Intersection ${escapeHtml(id)}${names.get(id) ? ` · ${escapeHtml(names.get(id))}` : ""}</option>`).join("");
        const requested = new URLSearchParams(window.location.search);
        if (ids.includes(requested.get("intersection_id"))) {
            intersectionIdInput.value = requested.get("intersection_id");
        }
        populateGeometryApproaches(requested.get("approach_id"));
    } catch (error) {
        showMessage(loadMessage, error.message, "error");
    }
}

function populateGeometryApproaches(requested = null) {
    const previous = typeof requested === "string" ? requested : approachIdInput.value;
    const intersectionId = intersectionIdInput.value;
    const approaches = [...new Set(knownIntersectionApproaches
        .filter(item => String(item.intersection_id) === intersectionId)
        .map(item => String(item.approach_id)))].sort();
    approachIdInput.innerHTML = '<option value="">Select approach</option>'
        + approaches.map(id => `<option value="${escapeHtml(id)}">${escapeHtml(id)}</option>`).join("");
    approachIdInput.disabled = !approaches.length;
    if (approaches.includes(previous)) approachIdInput.value = previous;
    else if (approaches.length === 1) approachIdInput.value = approaches[0];
}

async function loadRegisteredGeometryImage() {
    const intersectionId = intersectionIdInput.value.trim();
    const approachId = approachIdInput.value.trim();
    if (!intersectionId) {
        showMessage(loadMessage, "Enter an intersection number first.", "error");
        return;
    }
    if (!approachId) {
        showMessage(loadMessage, "Enter an approach first.", "error");
        return;
    }
    if (!registeredIntersectionApproaches.has(
        intersectionApproachKey(intersectionId, approachId)
    )) {
        showMessage(
            loadMessage,
            "This intersection and approach have no registered GeoTIFF. Register it on Calibration first.",
            "error"
        );
        return;
    }

    invalidateGeometryMap();
    const version = geometrySelectionVersion;
    loadOrthoButton.disabled = true;
    loadOrthoButton.textContent = "Fetching";
    try {
        const query = `approach_id=${encodeURIComponent(approachId)}`;
        const record = await fetchJson(
            `/api/intersections/${encodeURIComponent(intersectionId)}?${query}`,
            {cache: "no-store"}
        );
        const cacheVersion = encodeURIComponent(record.created_at || Date.now());
        const response = await fetch(
            `/api/intersections/${encodeURIComponent(intersectionId)}/ortho?${query}&v=${cacheVersion}`,
            {cache: "no-store"}
        );
        if (!response.ok) throw new Error("Could not load the registered GeoTIFF.");
        const blob = await response.blob();
        if (version !== geometrySelectionVersion) return;
        const file = new File([blob], record.ortho_filename, {type: blob.type});
        const transfer = new DataTransfer();
        transfer.items.add(file);
        sourceFileInput.files = transfer.files;
        loadGeometryImage();
    } catch (error) {
        if (version !== geometrySelectionVersion) return;
        loadOrthoButton.disabled = false;
        loadOrthoButton.textContent = "Load Geometry";
        showMessage(loadMessage, error.message, "error");
    }
}

async function saveGeometry() {
    if (!geometrySourceId) {
        showMessage(geometryMessage, "Load an orthophoto first.", "error");
        return;
    }

    if (stopbarPoints.length !== 2 || dividerPoints.length !== 2) {
        showMessage(
            geometryMessage,
            "Exactly 2 stop-bar points and 2 divider points are required.",
            "error"
        );
        return;
    }

    const intersectionId = intersectionIdInput.value.trim();
    const approachId = approachIdInput.value.trim();

    if (!intersectionId || !approachId) {
        showMessage(
            geometryMessage,
            "Intersection ID and Approach ID are required.",
            "error"
        );
        return;
    }

    saveBtn.disabled = true;
    saveBtn.textContent = "Saving";

    try {
        const data = await fetchJson("/api/geometry", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                source_id: geometrySourceId,
                intersection_id: intersectionId,
                approach_id: approachId,
                stopbar_points_px: stopbarPoints.map(
                    p => [p.fullX, p.fullY]
                ),
                divider_points_px: dividerPoints.map(
                    p => [p.fullX, p.fullY]
                ),
                note: noteInput ? noteInput.value.trim() : "",
            }),
        });

        showMessage(
            geometryMessage,
            data.message || "Geometry saved to ClickHouse.",
            "success"
        );

    } catch (error) {
        showMessage(geometryMessage, error.message, "error");
    } finally {
        updateUI();
    }
}

async function loadSavedGeometry(options = {}) {
    const pointsBefore = JSON.stringify([stopbarPoints, dividerPoints]);
    const intersectionId = intersectionIdInput.value.trim();
    const approachId = approachIdInput.value.trim();

    if (!intersectionId || !approachId) {
        showMessage(
            geometryMessage,
            "Intersection ID and Approach ID are required to load saved geometry.",
            "error"
        );
        return;
    }

    if (!geometryImage) {
        showMessage(
            geometryMessage,
            "Load an orthophoto first so saved points can be displayed.",
            "error"
        );
        return;
    }

    const version = geometrySelectionVersion;
    try {
        const data = await fetchJson(
            `/api/geometry/${encodeURIComponent(intersectionId)}`
            + `/${encodeURIComponent(approachId)}?source_id=${encodeURIComponent(geometrySourceId)}`
        );
        if (version !== geometrySelectionVersion) return;

        if (options.onlyIfUnedited && JSON.stringify([stopbarPoints, dividerPoints]) !== pointsBefore) return;

        const savedPoints = [
            ...(data.stopbar_points_px || []),
            ...(data.divider_points_px || []),
        ];
        const fitsLoadedImage = savedPoints.every(
            point => point[0] >= 0 && point[1] >= 0
                && point[0] < fullWidth && point[1] < fullHeight
        );
        if (!fitsLoadedImage) {
            throw new Error(
                "Saved points belong to a different orthophoto. Replace the registered GeoTIFF in Calibration or redraw the points on this map."
            );
        }

        stopbarPoints = (data.stopbar_points_px || []).map(p => ({
            fullX: p[0],
            fullY: p[1],
            dispX: Math.round(p[0] * scaleX),
            dispY: Math.round(p[1] * scaleY),
        }));

        dividerPoints = (data.divider_points_px || []).map(p => ({
            fullX: p[0],
            fullY: p[1],
            dispX: Math.round(p[0] * scaleX),
            dispY: Math.round(p[1] * scaleY),
        }));

        if (noteInput && data.note) {
            noteInput.value = data.note;
        }

        updateUI();
        drawCanvas();

        showMessage(
            geometryMessage,
            "Saved geometry points loaded from ClickHouse.",
            "success"
        );

    } catch (error) {
        showMessage(geometryMessage, error.message, "error");
    }
}

function readBlobError(blob, element, fallback) {
    if (!blob) {
        showMessage(element, fallback, "error");
        return;
    }

    const reader = new FileReader();

    reader.onload = () => {
        let detail = fallback;

        try {
            const data = JSON.parse(reader.result);
            detail = data.detail || fallback;
        } catch {
            if (reader.result) {
                detail = reader.result;
            }
        }

        showMessage(element, detail, "error");
    };

    reader.onerror = () => {
        showMessage(element, fallback, "error");
    };

    reader.readAsText(blob);
}

loadIntersectionOptions();
updateUI();
