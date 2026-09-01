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
const loadBtn = document.getElementById("loadGeometryButton");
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

let currentMode = "stopbar";
let stopbarPoints = [];
let dividerPoints = [];

const COLOR_STOPBAR = "#d7191c";
const COLOR_DIVIDER = "#225ea8";

if (loadOrthoButton) {
    loadOrthoButton.addEventListener("click", loadGeometryImage);
}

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

if (loadBtn) {
    loadBtn.addEventListener("click", loadSavedGeometry);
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
}

function handleCanvasClick(event) {
    if (!geometryImage) {
        return;
    }

    const rect = canvas.getBoundingClientRect();
    const canvasScaleX = canvas.width / rect.width;
    const canvasScaleY = canvas.height / rect.height;

    const dispX = Math.round(
        (event.clientX - rect.left) * canvasScaleX
    );

    const dispY = Math.round(
        (event.clientY - rect.top) * canvasScaleY
    );

    const fullX = Math.round(dispX / scaleX);
    const fullY = Math.round(dispY / scaleY);

    const point = { dispX, dispY, fullX, fullY };

    if (currentMode === "stopbar") {
        if (stopbarPoints.length < 2) {
            stopbarPoints.push(point);
        } else {
            showMessage(
                geometryMessage,
                "Stop bar already has 2 points. Undo or clear first.",
                "error"
            );
            return;
        }
    } else {
        if (dividerPoints.length < 2) {
            dividerPoints.push(point);
        } else {
            showMessage(
                geometryMessage,
                "Divider line already has 2 points. Undo or clear first.",
                "error"
            );
            return;
        }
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
        loadOrthoButton.disabled = false;
        loadOrthoButton.textContent = "Load Orthophoto";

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

        const previewUrl =
            window.URL.createObjectURL(request.response);

        geometryImage = new Image();

        geometryImage.onload = () => {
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
        loadOrthoButton.disabled = false;
        loadOrthoButton.textContent = "Load Orthophoto";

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
        loadOrthoButton.disabled = false;
        loadOrthoButton.textContent = "Load Orthophoto";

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

async function loadSavedGeometry() {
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

    if (loadBtn) {
        loadBtn.disabled = true;
        loadBtn.textContent = "Loading";
    }

    try {
        const data = await fetchJson(
            `/api/geometry/${encodeURIComponent(intersectionId)}`
            + `/${encodeURIComponent(approachId)}`
        );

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
            "Saved geometry loaded from ClickHouse.",
            "success"
        );

    } catch (error) {
        showMessage(geometryMessage, error.message, "error");
    } finally {
        if (loadBtn) {
            loadBtn.disabled = false;
            loadBtn.textContent = "Load Saved";
        }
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

updateUI();