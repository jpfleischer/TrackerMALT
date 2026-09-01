const loadCameraButton =
    document.getElementById("loadCameraButton");

const loadOrthoButton =
    document.getElementById("loadOrthoButton");

const computeHomographyButton =
    document.getElementById("computeHomographyButton");

const saveHomographyButton =
    document.getElementById("saveHomographyButton");

const clearPointsButton =
    document.getElementById("clearPointsButton");

const undoPointButton =
    document.getElementById("undoPointButton");

const pointCountCamera =
    document.getElementById("pointCountCamera");

const pointCountOrtho =
    document.getElementById("pointCountOrtho");

const reprojectionInfo =
    document.getElementById("reprojectionInfo");

const calibrationMessage =
    document.getElementById("calibrationMessage");

const PAIR_W = 1280;
const PAIR_H = 720;
const MIN_PAIRS = 4;

let cameraCanvas = null;
let cameraContext = null;
let orthoCanvas = null;
let orthoContext = null;

let cameraImage = null;
let orthoImage = null;

let cameraSourceId = null;
let orthoSourceId = null;

let cameraScaleX = 1;
let cameraScaleY = 1;
let orthoScaleX = 1;
let orthoScaleY = 1;

let cameraFullWidth = 0;
let cameraFullHeight = 0;
let orthoFullWidth = 0;
let orthoFullHeight = 0;

let cameraPoints = [];
let orthoPoints = [];

let homographyValues = null;

const COLORS = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8",
    "#f58231", "#911eb4", "#42d4f4", "#f032e6",
    "#bfef45", "#fabed4", "#469990", "#dcbeff",
];

function getPointColor(index) {
    return COLORS[index % COLORS.length];
}

function createCanvas(wrapperId, width, height) {
    const wrapper = document.getElementById(wrapperId);

    if (!wrapper) {
        return null;
    }

    wrapper.innerHTML = "";

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.style.maxWidth = "100%";
    canvas.style.display = "block";
    canvas.style.cursor = "crosshair";

    wrapper.appendChild(canvas);

    return canvas;
}

function drawPoints(canvas, context, image, points, scaleX, scaleY) {
    if (!context || !image) {
        return;
    }

    context.clearRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);

    for (let index = 0; index < points.length; index++) {
        const point = points[index];
        const color = getPointColor(index);

        const displayX = point.displayX;
        const displayY = point.displayY;

        context.beginPath();
        context.arc(displayX, displayY, 6, 0, Math.PI * 2);
        context.fillStyle = color;
        context.fill();
        context.strokeStyle = "white";
        context.lineWidth = 1.5;
        context.stroke();

        context.fillStyle = "white";
        context.font = "bold 11px Arial";
        context.textAlign = "center";
        context.textBaseline = "middle";
        context.fillText(String(index + 1), displayX, displayY);
    }
}

function updatePointLists() {
    const cameraList =
        document.getElementById("cameraPointList");

    const orthoList =
        document.getElementById("orthoPointList");

    if (cameraList) {
        cameraList.innerHTML = cameraPoints
            .map((point, index) => `
                <p style="color: ${getPointColor(index)}">
                    ${index + 1}: (${point.fullX}, ${point.fullY})
                </p>
            `)
            .join("");
    }

    if (orthoList) {
        orthoList.innerHTML = orthoPoints
            .map((point, index) => `
                <p style="color: ${getPointColor(index)}">
                    ${index + 1}: (${point.fullX}, ${point.fullY})
                </p>
            `)
            .join("");
    }

    const cameraCount = cameraPoints.length;
    const orthoCount = orthoPoints.length;
    const pairs = Math.min(cameraCount, orthoCount);

    if (pointCountCamera) {
        pointCountCamera.textContent = String(cameraCount);
    }

    if (pointCountOrtho) {
        pointCountOrtho.textContent = String(orthoCount);
    }

    if (computeHomographyButton) {
        computeHomographyButton.disabled = pairs < MIN_PAIRS;
    }
}

function getCanvasPoint(event, canvas) {
    const rectangle = canvas.getBoundingClientRect();

    const scaleX = canvas.width / rectangle.width;
    const scaleY = canvas.height / rectangle.height;

    return {
        x: Math.round(
            (event.clientX - rectangle.left) * scaleX
        ),
        y: Math.round(
            (event.clientY - rectangle.top) * scaleY
        ),
    };
}

function handleCameraClick(event) {
    if (!cameraImage) {
        return;
    }

    const point = getCanvasPoint(event, cameraCanvas);

    const fullX = Math.round(point.x / cameraScaleX);
    const fullY = Math.round(point.y / cameraScaleY);

    cameraPoints.push({
        displayX: point.x,
        displayY: point.y,
        fullX,
        fullY,
    });

    drawPoints(
        cameraCanvas,
        cameraContext,
        cameraImage,
        cameraPoints,
        cameraScaleX,
        cameraScaleY,
    );

    updatePointLists();
}

function handleOrthoClick(event) {
    if (!orthoImage) {
        return;
    }

    const point = getCanvasPoint(event, orthoCanvas);

    const fullX = Math.round(point.x / orthoScaleX);
    const fullY = Math.round(point.y / orthoScaleY);

    orthoPoints.push({
        displayX: point.x,
        displayY: point.y,
        fullX,
        fullY,
    });

    drawPoints(
        orthoCanvas,
        orthoContext,
        orthoImage,
        orthoPoints,
        orthoScaleX,
        orthoScaleY,
    );

    updatePointLists();
}

function clearAllPoints() {
    cameraPoints = [];
    orthoPoints = [];
    homographyValues = null;

    if (saveHomographyButton) {
        saveHomographyButton.disabled = true;
    }

    if (reprojectionInfo) {
        reprojectionInfo.style.display = "none";
        reprojectionInfo.textContent = "";
    }

    drawPoints(
        cameraCanvas,
        cameraContext,
        cameraImage,
        cameraPoints,
        cameraScaleX,
        cameraScaleY,
    );

    drawPoints(
        orthoCanvas,
        orthoContext,
        orthoImage,
        orthoPoints,
        orthoScaleX,
        orthoScaleY,
    );

    updatePointLists();
}

function undoLastPoint() {
    if (cameraPoints.length > orthoPoints.length) {
        cameraPoints.pop();
    } else if (orthoPoints.length > 0) {
        orthoPoints.pop();

        if (cameraPoints.length > orthoPoints.length) {
            cameraPoints.pop();
        }
    }

    homographyValues = null;

    if (saveHomographyButton) {
        saveHomographyButton.disabled = true;
    }

    drawPoints(
        cameraCanvas,
        cameraContext,
        cameraImage,
        cameraPoints,
        cameraScaleX,
        cameraScaleY,
    );

    drawPoints(
        orthoCanvas,
        orthoContext,
        orthoImage,
        orthoPoints,
        orthoScaleX,
        orthoScaleY,
    );

    updatePointLists();
}

function loadCameraImage() {
    const fileInput =
        document.getElementById("cameraImageInput");

    const message =
        document.getElementById("cameraLoadMessage");

    if (!fileInput || !fileInput.files.length) {
        showMessage(
            message,
            "Select a camera image first.",
            "error"
        );
        return;
    }

    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append("source_file", file);

    loadCameraButton.disabled = true;
    loadCameraButton.textContent = "Loading";

    showMessage(
        message,
        "Uploading camera image.",
        "info"
    );

    const request = new XMLHttpRequest();
    request.open("POST", "/api/calibration/preview/camera");
    request.responseType = "blob";
    request.timeout = 120000;

    request.onload = () => {
        loadCameraButton.disabled = false;
        loadCameraButton.textContent = "Load Camera Image";

        if (request.status < 200 || request.status >= 300) {
            readBlobError(
                request.response,
                message,
                "Could not load camera image."
            );
            return;
        }

        cameraSourceId = request.getResponseHeader(
            "X-Source-ID"
        );

        cameraFullWidth = Number(
            request.getResponseHeader("X-Full-Width")
        );

        cameraFullHeight = Number(
            request.getResponseHeader("X-Full-Height")
        );

        const displayWidth = Number(
            request.getResponseHeader("X-Display-Width")
        );

        const displayHeight = Number(
            request.getResponseHeader("X-Display-Height")
        );

        cameraScaleX = Number(
            request.getResponseHeader("X-Scale-X")
        );

        cameraScaleY = Number(
            request.getResponseHeader("X-Scale-Y")
        );

        const previewUrl = window.URL.createObjectURL(
            request.response
        );

        cameraImage = new Image();

        cameraImage.onload = () => {
            cameraCanvas = createCanvas(
                "cameraCanvasWrapper",
                displayWidth,
                displayHeight
            );

            cameraContext = cameraCanvas.getContext("2d");

            cameraCanvas.addEventListener(
                "click",
                handleCameraClick
            );

            drawPoints(
                cameraCanvas,
                cameraContext,
                cameraImage,
                cameraPoints,
                cameraScaleX,
                cameraScaleY,
            );

            showMessage(
                message,
                `Loaded ${file.name}. ` +
                `Resolution: ${cameraFullWidth} x ${cameraFullHeight}.`,
                "success"
            );

            window.URL.revokeObjectURL(previewUrl);
        };

        cameraImage.src = previewUrl;
    };

    request.onerror = () => {
        loadCameraButton.disabled = false;
        loadCameraButton.textContent = "Load Camera Image";
        readBlobError(
            request.response,
            message,
            "Network error while loading camera image."
        );
    };

    request.send(formData);
}

function loadOrthoImage() {
    const fileInput =
        document.getElementById("orthoImageInput");

    const message =
        document.getElementById("orthoLoadMessage");

    if (!fileInput || !fileInput.files.length) {
        showMessage(
            message,
            "Select a GeoTIFF first.",
            "error"
        );
        return;
    }

    const file = fileInput.files[0];
    const formData = new FormData();
    formData.append("source_file", file);

    loadOrthoButton.disabled = true;
    loadOrthoButton.textContent = "Loading";

    showMessage(
        message,
        "Uploading GeoTIFF for preview.",
        "info"
    );

    const request = new XMLHttpRequest();
    request.open("POST", "/api/calibration/preview/ortho");
    request.responseType = "blob";
    request.timeout = 300000;

    request.upload.addEventListener("progress", (event) => {
        if (!event.lengthComputable) {
            return;
        }

        const percentage = Math.round(
            (event.loaded / event.total) * 100
        );

        showMessage(
            message,
            `Uploading: ${percentage}%`,
            "info"
        );
    });

    request.onload = () => {
        loadOrthoButton.disabled = false;
        loadOrthoButton.textContent = "Load Orthophoto";

        if (request.status < 200 || request.status >= 300) {
            readBlobError(
                request.response,
                message,
                "Could not load orthophoto."
            );
            return;
        }

        orthoSourceId = request.getResponseHeader(
            "X-Source-ID"
        );

        orthoFullWidth = Number(
            request.getResponseHeader("X-Full-Width")
        );

        orthoFullHeight = Number(
            request.getResponseHeader("X-Full-Height")
        );

        const displayWidth = Number(
            request.getResponseHeader("X-Display-Width")
        );

        const displayHeight = Number(
            request.getResponseHeader("X-Display-Height")
        );

        orthoScaleX = Number(
            request.getResponseHeader("X-Scale-X")
        );

        orthoScaleY = Number(
            request.getResponseHeader("X-Scale-Y")
        );

        const previewUrl = window.URL.createObjectURL(
            request.response
        );

        orthoImage = new Image();

        orthoImage.onload = () => {
            orthoCanvas = createCanvas(
                "orthoCanvasWrapper",
                displayWidth,
                displayHeight
            );

            orthoContext = orthoCanvas.getContext("2d");

            orthoCanvas.addEventListener(
                "click",
                handleOrthoClick
            );

            drawPoints(
                orthoCanvas,
                orthoContext,
                orthoImage,
                orthoPoints,
                orthoScaleX,
                orthoScaleY,
            );

            showMessage(
                message,
                `Loaded ${file.name}. ` +
                `Resolution: ${orthoFullWidth} x ${orthoFullHeight}.`,
                "success"
            );

            window.URL.revokeObjectURL(previewUrl);
        };

        orthoImage.src = previewUrl;
    };

    request.onerror = () => {
        loadOrthoButton.disabled = false;
        loadOrthoButton.textContent = "Load Orthophoto";
        readBlobError(
            request.response,
            message,
            "Network error while loading orthophoto."
        );
    };

    request.send(formData);
}

async function computeHomography() {
    if (!calibrationMessage) {
        return;
    }

    const pairs = Math.min(
        cameraPoints.length,
        orthoPoints.length
    );

    if (pairs < MIN_PAIRS) {
        showMessage(
            calibrationMessage,
            `At least ${MIN_PAIRS} point pairs are required. ` +
            `Currently have ${pairs}.`,
            "error"
        );
        return;
    }

    computeHomographyButton.disabled = true;
    computeHomographyButton.textContent = "Computing";

    showMessage(
        calibrationMessage,
        "Computing homography using USAC_MAGSAC.",
        "info"
    );

    const cameraCoords = cameraPoints
        .slice(0, pairs)
        .map((point) => [point.fullX, point.fullY]);

    const orthoCoords = orthoPoints
        .slice(0, pairs)
        .map((point) => [point.fullX, point.fullY]);

    try {
        const data = await fetchJson(
            "/api/calibration/compute",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({
                    camera_points: cameraCoords,
                    ortho_points: orthoCoords,
                }),
            }
        );

        homographyValues = data.h_values;

        const meanError = data.mean_reprojection_error.toFixed(2);
        const maxError = data.max_reprojection_error.toFixed(2);
        const inliers = data.inlier_count;
        const total = data.total_points;
        const method = data.method;

        if (reprojectionInfo) {
            reprojectionInfo.style.display = "block";
            reprojectionInfo.innerHTML =
                `<strong>Method:</strong> ${escapeHtml(method)}<br>` +
                `<strong>Inliers:</strong> ${inliers} / ${total}<br>` +
                `<strong>Mean reprojection error:</strong> ${meanError} px<br>` +
                `<strong>Max reprojection error:</strong> ${maxError} px`;
        }

        showMessage(
            calibrationMessage,
            `Homography computed. Mean reprojection error: ${meanError} px.`,
            "success"
        );

        if (saveHomographyButton) {
            saveHomographyButton.disabled = false;
        }

    } catch (error) {
        showMessage(
            calibrationMessage,
            error.message,
            "error"
        );
    } finally {
        computeHomographyButton.disabled = false;
        computeHomographyButton.textContent =
            "Compute Homography";
    }
}

async function saveHomography() {
    if (!homographyValues) {
        showMessage(
            calibrationMessage,
            "Compute the homography first.",
            "error"
        );
        return;
    }

    const intersectionId = document
        .getElementById("calibIntersectionId")
        .value
        .trim();

    const approachId = document
        .getElementById("calibApproachId")
        .value
        .trim();

    const tag = document
        .getElementById("calibTag")
        .value
        .trim();

    const note = document
        .getElementById("calibNote")
        .value
        .trim();

    if (!intersectionId || !approachId || !tag) {
        showMessage(
            calibrationMessage,
            "Intersection ID, approach ID, and tag are required.",
            "error"
        );
        return;
    }

    saveHomographyButton.disabled = true;
    saveHomographyButton.textContent = "Saving";

    const pairs = Math.min(
        cameraPoints.length,
        orthoPoints.length
    );

    const cameraCoords = cameraPoints
        .slice(0, pairs)
        .map((point) => [point.fullX, point.fullY]);

    const orthoCoords = orthoPoints
        .slice(0, pairs)
        .map((point) => [point.fullX, point.fullY]);

    try {
        const data = await fetchJson(
            "/api/calibration/save",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({
                    intersection_id: intersectionId,
                    approach_id: approachId,
                    tag,
                    note,
                    h_values: homographyValues,
                    camera_points: cameraCoords,
                    ortho_points: orthoCoords,
                }),
            }
        );

        showMessage(
            calibrationMessage,
            `Homography saved to ClickHouse for ` +
            `intersection ${intersectionId}, ` +
            `approach ${approachId}, ` +
            `tag ${tag}.`,
            "success"
        );

    } catch (error) {
        showMessage(
            calibrationMessage,
            error.message,
            "error"
        );
    } finally {
        saveHomographyButton.disabled = false;
        saveHomographyButton.textContent =
            "Save to ClickHouse";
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

if (loadCameraButton) {
    loadCameraButton.addEventListener(
        "click",
        loadCameraImage
    );
}

if (loadOrthoButton) {
    loadOrthoButton.addEventListener(
        "click",
        loadOrthoImage
    );
}

if (computeHomographyButton) {
    computeHomographyButton.addEventListener(
        "click",
        computeHomography
    );
}

if (saveHomographyButton) {
    saveHomographyButton.addEventListener(
        "click",
        saveHomography
    );
}

if (clearPointsButton) {
    clearPointsButton.addEventListener(
        "click",
        clearAllPoints
    );
}

if (undoPointButton) {
    undoPointButton.addEventListener(
        "click",
        undoLastPoint
    );
}

updatePointLists();