const loadCropForm = document.getElementById("loadCropForm");
const loadCropButton = document.getElementById("loadCropButton");
const saveCropButton = document.getElementById("saveCropButton");
const resetCropButton = document.getElementById("resetCropButton");

const cropCanvas = document.getElementById("cropCanvas");
const cropContext = cropCanvas
    ? cropCanvas.getContext("2d")
    : null;

const cropPreviewCard = document.getElementById("cropPreviewCard");
const selectionInfo = document.getElementById("selectionInfo");

let sourceFile = null;
let sourceId = null;
let previewImage = null;

let fullWidth = 0;
let fullHeight = 0;
let displayWidth = 0;
let displayHeight = 0;

let scaleX = 1;
let scaleY = 1;

let firstPoint = null;
let secondPoint = null;
let selection = null;


function clamp(value, minimum, maximum) {
    return Math.max(
        minimum,
        Math.min(maximum, value)
    );
}


function getCanvasPoint(event) {
    const rectangle = cropCanvas.getBoundingClientRect();

    const canvasScaleX =
        cropCanvas.width / rectangle.width;

    const canvasScaleY =
        cropCanvas.height / rectangle.height;

    return {
        x: Math.round(
            (event.clientX - rectangle.left)
            * canvasScaleX
        ),
        y: Math.round(
            (event.clientY - rectangle.top)
            * canvasScaleY
        ),
    };
}


function normalizePoint(point) {
    return {
        x: clamp(
            point.x,
            0,
            cropCanvas.width - 1
        ),
        y: clamp(
            point.y,
            0,
            cropCanvas.height - 1
        ),
    };
}


function normalizeSelection(pointA, pointB) {
    return {
        x0: Math.min(pointA.x, pointB.x),
        y0: Math.min(pointA.y, pointB.y),
        x1: Math.max(pointA.x, pointB.x),
        y1: Math.max(pointA.y, pointB.y),
    };
}


function drawPreview() {
    if (!previewImage || !cropContext) {
        return;
    }

    cropContext.clearRect(
        0,
        0,
        cropCanvas.width,
        cropCanvas.height
    );

    cropContext.drawImage(
        previewImage,
        0,
        0,
        cropCanvas.width,
        cropCanvas.height
    );

    if (firstPoint && !selection) {
        cropContext.fillStyle = "#003366";
        cropContext.beginPath();
        cropContext.arc(
            firstPoint.x,
            firstPoint.y,
            5,
            0,
            Math.PI * 2
        );
        cropContext.fill();
    }

    if (!selection) {
        return;
    }

    const width = selection.x1 - selection.x0;
    const height = selection.y1 - selection.y0;

    cropContext.fillStyle =
        "rgba(0, 51, 102, 0.20)";

    cropContext.fillRect(
        selection.x0,
        selection.y0,
        width,
        height
    );

    cropContext.strokeStyle = "#003366";
    cropContext.lineWidth = 2;
    cropContext.setLineDash([7, 4]);

    cropContext.strokeRect(
        selection.x0,
        selection.y0,
        width,
        height
    );

    cropContext.setLineDash([]);
    cropContext.fillStyle = "#003366";

    const handleSize = 7;

    const corners = [
        [selection.x0, selection.y0],
        [selection.x1, selection.y0],
        [selection.x0, selection.y1],
        [selection.x1, selection.y1],
    ];

    for (const [x, y] of corners) {
        cropContext.fillRect(
            x - handleSize / 2,
            y - handleSize / 2,
            handleSize,
            handleSize
        );
    }
}


function updateSelectionInfo() {
    if (!selection) {
        selectionInfo.textContent = "No crop selected.";
        return;
    }

    const xMin = Math.round(selection.x0 / scaleX);
    const yMin = Math.round(selection.y0 / scaleY);
    const xMax = Math.round(selection.x1 / scaleX);
    const yMax = Math.round(selection.y1 / scaleY);

    const width = xMax - xMin;
    const height = yMax - yMin;

    selectionInfo.textContent =
        `Crop area: ${width} x ${height} full-resolution pixels ` +
        `from (${xMin}, ${yMin}) to (${xMax}, ${yMax}).`;
}


function resetSelection() {
    firstPoint = null;
    secondPoint = null;
    selection = null;

    if (saveCropButton) {
        saveCropButton.disabled = true;
    }

    const cropDownload =
        document.getElementById("cropDownload");

    if (cropDownload) {
        cropDownload.innerHTML = "";
    }

    updateSelectionInfo();
    drawPreview();
}


function handleCanvasClick(event) {
    if (!previewImage) {
        return;
    }

    const point = normalizePoint(
        getCanvasPoint(event)
    );

    if (!firstPoint || selection) {
        firstPoint = point;
        secondPoint = null;
        selection = null;

        saveCropButton.disabled = true;

        selectionInfo.textContent =
            "First point selected. Click the opposite corner.";

        drawPreview();
        return;
    }

    secondPoint = point;

    selection = normalizeSelection(
        firstPoint,
        secondPoint
    );

    const width = selection.x1 - selection.x0;
    const height = selection.y1 - selection.y0;

    if (width < 4 || height < 4) {
        selection = null;
        saveCropButton.disabled = true;

        selectionInfo.textContent =
            "Selection is too small. Click two points again.";

        drawPreview();
        return;
    }

    saveCropButton.disabled = false;

    updateSelectionInfo();
    drawPreview();
}


function loadPreview() {
    const fileInput =
        document.getElementById("sourceTiff");

    const message =
        document.getElementById("loadMessage");

    if (!fileInput || !fileInput.files.length) {
        showMessage(
            message,
            "Select a GeoTIFF first.",
            "error"
        );
        return;
    }

    sourceFile = fileInput.files[0];

    const formData = new FormData();
    formData.append("source_file", sourceFile);

    const progressContainer =
        document.getElementById("loadProgressContainer");

    const progressBar =
        document.getElementById("loadProgressBar");

    const progressLabel =
        document.getElementById("loadProgressLabel");

    loadCropButton.disabled = true;
    loadCropButton.textContent = "Loading";

    progressContainer.style.display = "block";
    progressBar.style.width = "0%";
    progressLabel.textContent =
        "Uploading GeoTIFF for preview";

    const request = new XMLHttpRequest();

    request.open(
        "POST",
        "/api/geotiff/preview"
    );

    request.responseType = "blob";
    request.timeout = 300000;

    request.upload.addEventListener(
        "progress",
        (event) => {
            if (!event.lengthComputable) {
                return;
            }

            const percentage = Math.round(
                (event.loaded / event.total) * 70
            );

            progressBar.style.width =
                `${percentage}%`;

            progressLabel.textContent =
                `Uploading: ${percentage}%`;
        }
    );

    request.onload = () => {
        loadCropButton.disabled = false;
        loadCropButton.textContent = "Load GeoTIFF";

        if (
            request.status < 200
            || request.status >= 300
        ) {
            readBlobError(
                request.response,
                message,
                "Could not create GeoTIFF preview."
            );

            progressContainer.style.display = "none";
            return;
        }

        sourceId = request.getResponseHeader(
            "X-Source-ID"
        );

        fullWidth = Number(
            request.getResponseHeader(
                "X-Full-Width"
            )
        );

        fullHeight = Number(
            request.getResponseHeader(
                "X-Full-Height"
            )
        );

        displayWidth = Number(
            request.getResponseHeader(
                "X-Display-Width"
            )
        );

        displayHeight = Number(
            request.getResponseHeader(
                "X-Display-Height"
            )
        );

        scaleX = Number(
            request.getResponseHeader(
                "X-Scale-X"
            )
        );

        scaleY = Number(
            request.getResponseHeader(
                "X-Scale-Y"
            )
        );

        if (
            !sourceId
            || !fullWidth
            || !fullHeight
            || !displayWidth
            || !displayHeight
            || !scaleX
            || !scaleY
        ) {
            showMessage(
                message,
                "Preview response is missing image metadata.",
                "error"
            );

            progressContainer.style.display = "none";
            return;
        }

        const previewUrl =
            window.URL.createObjectURL(
                request.response
            );

        previewImage = new Image();

        previewImage.onload = () => {
            cropCanvas.width = displayWidth;
            cropCanvas.height = displayHeight;

            cropPreviewCard.style.display = "block";

            resetSelection();
            drawPreview();

            progressBar.style.width = "100%";
            progressLabel.textContent = "Preview ready";

            showMessage(
                message,
                `Loaded ${sourceFile.name}. ` +
                `Full resolution: ${fullWidth} x ${fullHeight} pixels.`,
                "success"
            );

            window.URL.revokeObjectURL(previewUrl);

            window.setTimeout(() => {
                progressContainer.style.display = "none";
            }, 800);
        };

        previewImage.onerror = () => {
            showMessage(
                message,
                "The PNG preview could not be displayed.",
                "error"
            );

            window.URL.revokeObjectURL(previewUrl);
        };

        previewImage.src = previewUrl;
    };

    request.onerror = () => {
        loadCropButton.disabled = false;
        loadCropButton.textContent = "Load GeoTIFF";
        progressContainer.style.display = "none";

        showMessage(
            message,
            "Network error while loading the GeoTIFF.",
            "error"
        );
    };

    request.ontimeout = () => {
        loadCropButton.disabled = false;
        loadCropButton.textContent = "Load GeoTIFF";
        progressContainer.style.display = "none";

        showMessage(
            message,
            "The preview request timed out.",
            "error"
        );
    };

    request.send(formData);
}


function saveCrop() {
    const message =
        document.getElementById("cropMessage");

    const intersectionId =
        document.getElementById("intersectionId")
            .value
            .trim();

    const outputFilename =
        document.getElementById("outputFilename")
            .value
            .trim();

    if (!sourceId) {
        showMessage(
            message,
            "Load a GeoTIFF before saving a crop.",
            "error"
        );
        return;
    }

    if (!selection) {
        showMessage(
            message,
            "Select two crop points first.",
            "error"
        );
        return;
    }

    if (!intersectionId || !outputFilename) {
        showMessage(
            message,
            "Intersection ID and output filename are required.",
            "error"
        );
        return;
    }

    const xMin = Math.round(
        selection.x0 / scaleX
    );

    const yMin = Math.round(
        selection.y0 / scaleY
    );

    const xMax = Math.round(
        selection.x1 / scaleX
    );

    const yMax = Math.round(
        selection.y1 / scaleY
    );

    const formData = new FormData();

    formData.append("source_id", sourceId);
    formData.append("intersection_id", intersectionId);
    formData.append("x_min", String(xMin));
    formData.append("y_min", String(yMin));
    formData.append("x_max", String(xMax));
    formData.append("y_max", String(yMax));
    formData.append("output_filename", outputFilename);

    const progressContainer =
        document.getElementById("saveProgressContainer");

    const progressBar =
        document.getElementById("saveProgressBar");

    const progressLabel =
        document.getElementById("saveProgressLabel");

    saveCropButton.disabled = true;
    progressContainer.style.display = "block";
    progressBar.style.width = "0%";
    progressLabel.textContent =
        "Creating cropped GeoTIFF";

    const request = new XMLHttpRequest();

    request.open(
        "POST",
        "/api/geotiff/crop"
    );

    request.responseType = "text";
    request.timeout = 300000;

    request.upload.addEventListener(
        "progress",
        (event) => {
            if (!event.lengthComputable) {
                return;
            }

            const percentage = Math.round(
                (event.loaded / event.total) * 50
            );

            progressBar.style.width =
                `${percentage}%`;

            progressLabel.textContent =
                `Uploading crop request: ${percentage}%`;
        }
    );

    request.onload = () => {
        saveCropButton.disabled = false;

        if (
            request.status < 200
            || request.status >= 300
        ) {
            readTextError(
                request.responseText,
                message,
                "Could not save crop."
            );

            progressContainer.style.display = "none";
            return;
        }

        let data = {};

        try {
            data = JSON.parse(
                request.responseText
            );
        } catch {
            showMessage(
                message,
                "Crop saved, but the server returned invalid JSON.",
                "error"
            );

            progressContainer.style.display = "none";
            return;
        }

        progressBar.style.width = "100%";
        progressLabel.textContent = "Crop saved";

        showMessage(
            message,
            `Saved ${data.filename || outputFilename}.`,
            "success"
        );

        const downloadContainer =
            document.getElementById("cropDownload");

        if (downloadContainer) {
            downloadContainer.innerHTML = "";

            if (data.download_url) {
                const downloadLink =
                    document.createElement("a");

                downloadLink.href = data.download_url;
                downloadLink.download = data.filename
                    || outputFilename;
                downloadLink.textContent =
                    "Download Cropped GeoTIFF";

                downloadContainer.appendChild(
                    downloadLink
                );
            } else {
                const fallbackUrl =
                    `/api/geotiff/download/` +
                    `intersection_${encodeURIComponent(
                        intersectionId
                    )}/` +
                    `${encodeURIComponent(
                        outputFilename
                    )}`;

                const downloadLink =
                    document.createElement("a");

                downloadLink.href = fallbackUrl;
                downloadLink.download = outputFilename;
                downloadLink.textContent =
                    "Download Cropped GeoTIFF";

                downloadContainer.appendChild(
                    downloadLink
                );
            }
        }

        window.setTimeout(() => {
            progressContainer.style.display = "none";
        }, 1000);
    };

    request.onerror = () => {
        saveCropButton.disabled = false;
        progressContainer.style.display = "none";

        showMessage(
            message,
            "Network error while saving the crop.",
            "error"
        );
    };

    request.ontimeout = () => {
        saveCropButton.disabled = false;
        progressContainer.style.display = "none";

        showMessage(
            message,
            "The crop request timed out.",
            "error"
        );
    };

    request.send(formData);
}


function readBlobError(
    blob,
    element,
    fallback
) {
    const reader = new FileReader();

    reader.onload = () => {
        let detail = fallback;

        try {
            const data = JSON.parse(
                reader.result
            );

            detail = data.detail || fallback;
        } catch {
            if (reader.result) {
                detail = reader.result;
            }
        }

        showMessage(
            element,
            detail,
            "error"
        );
    };

    reader.onerror = () => {
        showMessage(
            element,
            fallback,
            "error"
        );
    };

    reader.readAsText(blob);
}


function readTextError(
    text,
    element,
    fallback
) {
    let detail = fallback;

    try {
        const data = JSON.parse(text);
        detail = data.detail || fallback;
    } catch {
        if (text) {
            detail = text;
        }
    }

    showMessage(
        element,
        detail,
        "error"
    );
}


if (loadCropForm) {
    loadCropForm.addEventListener(
        "submit",
        (event) => {
            event.preventDefault();
            loadPreview();
        }
    );
}

if (cropCanvas) {
    cropCanvas.addEventListener(
        "click",
        handleCanvasClick
    );
}

if (resetCropButton) {
    resetCropButton.addEventListener(
        "click",
        resetSelection
    );
}

if (saveCropButton) {
    saveCropButton.addEventListener(
        "click",
        saveCrop
    );
}