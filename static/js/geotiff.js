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

        showMessage(
            message,
            `GeoTIFF downloaded to your computer as ${filename}.`,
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

            const relativePath = escapeHtml(
                file.relative_path || ""
            );

            const downloadUrl = encodeURI(
                file.download_url || ""
            );

            const metadataUrl = encodeURI(
                file.metadata_url || ""
            );

            return `
                <tr>
                    <td>${filename}</td>
                    <td>${relativePath}</td>
                    <td>
                        <a href="${downloadUrl}">
                            <button
                                type="button"
                                class="button-small"
                            >
                                Download TIFF
                            </button>
                        </a>
                        ${metadataUrl
                    ? `
                                    <a href="${metadataUrl}"
                                       target="_blank"
                                       rel="noopener">
                                        <button
                                            type="button"
                                            class="button-secondary button-small"
                                        >
                                            Metadata
                                        </button>
                                    </a>
                                  `
                    : ""
                }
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
                            <th>Path</th>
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