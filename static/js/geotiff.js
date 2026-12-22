const geotiffForm = document.getElementById("geotiffForm");
const loadGeotiffsButton = document.getElementById(
    "loadGeotiffsButton"
);

if (geotiffForm) {
    geotiffForm.addEventListener(
        "submit",
        handleGeotiffDownload
    );
}

if (loadGeotiffsButton) {
    loadGeotiffsButton.addEventListener(
        "click",
        loadGeotiffFiles
    );
}

function getFilenameFromHeader(
    contentDisposition,
    fallbackFilename
) {
    if (!contentDisposition) {
        return fallbackFilename;
    }

    const quotedFilename = contentDisposition.match(
        /filename="([^"]+)"/i
    );

    if (quotedFilename) {
        return quotedFilename[1];
    }

    const unquotedFilename = contentDisposition.match(
        /filename=([^;]+)/i
    );

    if (unquotedFilename) {
        return unquotedFilename[1].trim();
    }

    return fallbackFilename;
}

function downloadBlob(blob, filename) {
    const blobUrl = window.URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = blobUrl;
    link.download = filename;

    document.body.appendChild(link);
    link.click();
    link.remove();

    window.setTimeout(() => {
        window.URL.revokeObjectURL(blobUrl);
    }, 1000);
}

function setDownloadProgress(
    progressContainer,
    progressBar,
    progressLabel,
    percentage,
    label
) {
    progressContainer.style.display = "block";
    progressBar.style.width = `${percentage}%`;
    progressLabel.textContent = label;
}

function resetDownloadState() {
    const button = document.getElementById(
        "downloadGeotiffButton"
    );

    const progressContainer = document.getElementById(
        "downloadProgressContainer"
    );

    const progressBar = document.getElementById(
        "downloadProgressBar"
    );

    const progressLabel = document.getElementById(
        "downloadProgressLabel"
    );

    button.disabled = false;
    button.textContent = "Download GeoTIFF";
    progressContainer.style.display = "none";
    progressBar.style.width = "0%";
    progressLabel.textContent = "";
}

function handleGeotiffDownload(event) {
    event.preventDefault();

    const form = event.currentTarget;
    const button = document.getElementById(
        "downloadGeotiffButton"
    );

    const message = document.getElementById(
        "geotiffMessage"
    );

    const progressContainer = document.getElementById(
        "downloadProgressContainer"
    );

    const progressBar = document.getElementById(
        "downloadProgressBar"
    );

    const progressLabel = document.getElementById(
        "downloadProgressLabel"
    );

    const outputFilename = document.getElementById(
        "outputFilename"
    ).value.trim();

    const request = new XMLHttpRequest();
    const formData = new FormData(form);

    button.disabled = true;
    button.textContent = "Downloading";

    setDownloadProgress(
        progressContainer,
        progressBar,
        progressLabel,
        5,
        "Submitting ImageServer request"
    );

    request.open(
        "POST",
        "/api/geotiff/download",
        true
    );

    request.responseType = "blob";
    request.timeout = 1800000;

    request.upload.addEventListener(
        "progress",
        (event) => {
            if (!event.lengthComputable) {
                return;
            }

            const percentage = Math.round(
                (event.loaded / event.total) * 20
            );

            setDownloadProgress(
                progressContainer,
                progressBar,
                progressLabel,
                percentage,
                "Sending request"
            );
        }
    );

    request.addEventListener(
        "progress",
        (event) => {
            if (event.lengthComputable) {
                const percentage =
                    20 +
                    Math.round(
                        (event.loaded / event.total) * 80
                    );

                setDownloadProgress(
                    progressContainer,
                    progressBar,
                    progressLabel,
                    percentage,
                    `Downloading GeoTIFF: ${percentage}%`
                );
            } else {
                setDownloadProgress(
                    progressContainer,
                    progressBar,
                    progressLabel,
                    50,
                    "Downloading GeoTIFF"
                );
            }
        }
    );

    request.onload = () => {
        if (
            request.status < 200 ||
            request.status >= 300
        ) {
            handleGeotiffError(
                request,
                message
            );
            resetDownloadState();
            return;
        }

        const contentDisposition =
            request.getResponseHeader(
                "Content-Disposition"
            );

        const filename = getFilenameFromHeader(
            contentDisposition,
            outputFilename || "orthophoto.tif"
        );

        setDownloadProgress(
            progressContainer,
            progressBar,
            progressLabel,
            100,
            "Download complete"
        );

        downloadBlob(
            request.response,
            filename
        );

        const cacheHit = request.getResponseHeader("X-GeoTIFF-Cache") === "hit";

        showMessage(
            message,
            cacheHit
                ? `Downloaded cached ${filename}. No ImageServer regeneration was needed.`
                : `GeoTIFF generated and downloaded as ${filename}. Future identical requests will use the cache.`,
            "success"
        );

        button.disabled = false;
        button.textContent = "Download GeoTIFF";

        window.setTimeout(() => {
            progressContainer.style.display = "none";
        }, 1800);

        loadGeotiffFiles();
    };

    request.onerror = () => {
        resetDownloadState();

        showMessage(
            message,
            "A network error occurred while downloading the GeoTIFF.",
            "error"
        );
    };

    request.ontimeout = () => {
        resetDownloadState();

        showMessage(
            message,
            "The GeoTIFF download timed out.",
            "error"
        );
    };

    request.send(formData);
}

function handleGeotiffError(request, message) {
    const reader = new FileReader();

    reader.onload = () => {
        let detail = "GeoTIFF download failed.";

        try {
            const data = JSON.parse(reader.result);

            if (data.detail) {
                detail = data.detail;
            }
        } catch {
            if (reader.result) {
                detail = reader.result;
            }
        }

        showMessage(
            message,
            detail,
            "error"
        );
    };

    reader.onerror = () => {
        showMessage(
            message,
            "GeoTIFF download failed.",
            "error"
        );
    };

    reader.readAsText(request.response);
}

async function loadGeotiffFiles() {
    const container = document.getElementById(
        "geotiffList"
    );

    if (!container) {
        return;
    }

    container.textContent = "Loading orthophotos.";

    try {
        const files = await fetchJson(
            "/api/geotiff/files"
        );

        if (!Array.isArray(files) || files.length === 0) {
            container.textContent =
                "No GeoTIFF files are available.";
            return;
        }

        const rows = files.map((file) => {
            const filename = escapeHtml(
                file.filename || ""
            );

            const downloadUrl = encodeURI(
                file.download_url || ""
            );

            const size = formatFileSize(file.size_bytes);
            const modified = formatModifiedTime(file.modified_at);

            return `
                <tr>
                    <td>
                        <span class="geotiff-file-name">${filename}</span>
                    </td>
                    <td>${modified}</td>
                    <td>${size}</td>
                    <td>
                        <a href="${downloadUrl}">
                            <button
                                type="button"
                                class="geotiff-download"
                                title="Download ${filename}"
                                aria-label="Download ${filename}"
                            >
                                &#8595;
                            </button>
                        </a>
                    </td>
                </tr>
            `;
        }).join("");

        container.innerHTML = `
            <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>Filename</th>
                            <th>Updated</th>
                            <th>Size</th>
                            <th>Action</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${rows}
                    </tbody>
                </table>
            </div>
        `;
    } catch (error) {
        showMessage(
            container,
            error.message,
            "error"
        );
    }
}

function formatFileSize(bytes) {
    const value = Number(bytes || 0);
    if (value < 1024) return `${value} B`;
    if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
    return `${(value / (1024 * 1024)).toFixed(1)} MB`;
}

function formatModifiedTime(timestamp) {
    const date = new Date(Number(timestamp || 0) * 1000);
    if (Number.isNaN(date.getTime())) return "Unknown";
    const datePart = date.toLocaleDateString([], {
        year: "2-digit",
        month: "numeric",
        day: "numeric",
    });
    const timePart = date.toLocaleTimeString([], {
        hour: "numeric",
        minute: "2-digit",
    });
    return `<span class="geotiff-date">${datePart}</span>`
        + `<span class="geotiff-time">${timePart}</span>`;
}

loadGeotiffFiles();
