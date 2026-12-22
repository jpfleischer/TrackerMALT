const intersectionSelect = document.getElementById("overviewIntersectionId");
const loadButton = document.getElementById("loadOverviewButton");
const message = document.getElementById("overviewMessage");
const summary = document.getElementById("overviewSummary");
const grid = document.getElementById("approachGrid");
let overviewLoadVersion = 0;

function statusItem(label, ready, detail) {
    return `<div class="setup-item ${ready ? "ready" : ""}">
        <span>${ready ? "✓" : "○"} ${escapeHtml(label)}</span>
        <strong>${ready ? "Ready" : "Missing"}</strong>
    </div>`;
}

function pageLink(path, label) {
    return `<a href="${path}">${escapeHtml(label)}</a>`;
}

function renderApproach(intersectionId, item) {
    const approachId = item.approach_id;
    const ortho = item.orthophoto;
    const camera = item.camera_image;
    const query = `?intersection_id=${encodeURIComponent(intersectionId)}&approach_id=${encodeURIComponent(approachId)}`;
    const image = ortho
        ? `<img src="${escapeHtml(ortho.preview_url)}" alt="Orthophoto for ${escapeHtml(approachId)}">`
        : '<span class="ortho-empty">No registered orthophoto</span>';
    const cameraImage = camera
        ? `<img src="${escapeHtml(camera.image_url)}" alt="Camera image for ${escapeHtml(approachId)}">`
        : '<span class="ortho-empty">No saved camera image</span>';
    const orthoDetail = ortho
        ? `${ortho.ortho_width} × ${ortho.ortho_height} · ${ortho.ortho_filename}`
        : "";
    const download = ortho
        ? `<a class="ortho-download" href="${escapeHtml(ortho.download_url)}" download>↓ Download TIFF</a>`
        : "";
    const cameraDownload = camera
        ? `<a class="ortho-download" href="${escapeHtml(camera.download_url)}" download>↓ Download camera image</a>`
        : "";

    return `<article class="approach-card">
        <header><h3>${escapeHtml(approachId)}</h3></header>
        <div class="approach-images">
            <div class="image-preview"><span class="image-label">Camera</span>${cameraImage}</div>
            <div class="image-preview"><span class="image-label">Orthophoto</span>${image}</div>
        </div>
        <div class="approach-body">
            <div class="setup-status">
                ${statusItem("Orthophoto", Boolean(ortho), orthoDetail)}
                ${statusItem("Camera image", Boolean(camera), camera ? camera.image_filename : "")}
                ${statusItem("Calibration", item.calibration.exists, item.calibration.exists ? `${item.calibration.record_count} saved` : "")}
                ${statusItem("Geometry points", item.geometry.exists, item.geometry.exists ? `${item.geometry.record_count} saved` : "")}
            </div>
            <details class="video-details"><summary>${item.videos.length} linked video${item.videos.length === 1 ? "" : "s"}</summary>
                ${item.videos.length
                    ? `<ul class="video-list">${(item.video_details || []).map(video => `<li>${escapeHtml(video.video.replace(/^[0-9a-fA-F]{16}__/, ""))} · ${Number(video.mapped_rows) ? `${Number(video.mapped_rows).toLocaleString()} mapped points` : video.status === "processing" ? "Processing — trajectories pending" : video.status === "queued" ? "Queued for processing" : "No mapped trajectories"}</li>`).join("")}</ul>`
                    : '<p class="muted">No videos linked to this approach.</p>'}
            </details>
            <div class="approach-links">
                ${pageLink(`/calibration-page${query}`, "Calibration")}
                ${pageLink(`/geometry-page${query}`, "Geometry")}
                ${pageLink(`/analysis${query}`, "Upload")}
                ${pageLink(`/tracksviewer-page${query}`, "Tracks Viewer")}
                ${cameraDownload}${download}
            </div>
        </div>
    </article>`;
}

async function loadIntersectionList() {
    try {
        const items = await fetchJson("/api/overview/intersections");
        intersectionSelect.innerHTML = '<option value="">Select an intersection</option>'
            + items.map(item => `<option value="${escapeHtml(item.intersection_id)}">Intersection ${escapeHtml(item.intersection_id)}${item.name ? ` · ${escapeHtml(item.name)}` : ""}</option>`).join("");
        const requested = new URLSearchParams(window.location.search).get("intersection_id");
        if (requested && items.some(item => String(item.intersection_id) === requested)) {
            intersectionSelect.value = requested;
            await loadOverview();
        }
    } catch (error) {
        showMessage(message, error.message, "error");
    }
}

async function loadOverview() {
    const version = ++overviewLoadVersion;
    const intersectionId = intersectionSelect.value;
    if (!intersectionId) {
        summary.innerHTML = "";
        grid.innerHTML = "";
        loadButton.disabled = false;
        loadButton.textContent = "Load overview";
        showMessage(message, "Select an intersection first.", "error");
        return;
    }
    loadButton.disabled = true;
    loadButton.textContent = "Loading";
    try {
        const data = await fetchJson(`/api/overview/intersections/${encodeURIComponent(intersectionId)}`);
        if (version !== overviewLoadVersion) return;
        summary.innerHTML = `<span class="summary-chip">Intersection <strong>${escapeHtml(data.intersection_id)}</strong>${data.name ? ` · ${escapeHtml(data.name)}` : ""}</span>
            <span class="summary-chip"><strong>${data.approach_count}</strong> approaches</span>
            <span class="summary-chip"><strong>${data.video_count}</strong> unique videos</span>`;
        grid.innerHTML = data.approaches.map(item => renderApproach(intersectionId, item)).join("");
        message.textContent = "";
    } catch (error) {
        if (version !== overviewLoadVersion) return;
        summary.innerHTML = "";
        grid.innerHTML = "";
        showMessage(message, error.message, "error");
    } finally {
        if (version === overviewLoadVersion) {
            loadButton.disabled = false;
            loadButton.textContent = "Load overview";
        }
    }
}

loadButton.addEventListener("click", loadOverview);
intersectionSelect.addEventListener("change", loadOverview);
loadIntersectionList();
