const tvLoadTracksButton =
    document.getElementById("tvLoadTracksButton");

const tvClearButton =
    document.getElementById("tvClearButton");

const tvPlayButton =
    document.getElementById("tvPlayButton");

const tvPauseButton =
    document.getElementById("tvPauseButton");

const tvResetButton =
    document.getElementById("tvResetButton");

const tvPlaybackSpeed =
    document.getElementById("tvPlaybackSpeed");

const tvTimeline =
    document.getElementById("tracksTimeline");

const tvCurrentTime =
    document.getElementById("tvCurrentTime");

const tvStatus =
    document.getElementById("tvStatus");

const tvLoadMessage =
    document.getElementById("tvLoadMessage");

const tvExportAllButton =
    document.getElementById("tvExportAllButton");

const tvExportSelectedButton =
    document.getElementById("tvExportSelectedButton");

const canvas =
    document.getElementById("tracksCanvas");

const ctx = canvas ? canvas.getContext("2d") : null;

const placeholder =
    document.getElementById("tvCanvasPlaceholder");

let orthoImage = null;
// One decoded preview, keyed by the current file revision; geometry stays fresh.
let orthoPreviewCache = null;
document.getElementById("tvApproachId").addEventListener("change", () => {
    clearIntersectionSelectionState();
    loadVideosForIntersection();
});
let orthoTransform = null;
let orthoMeterCoordinates = false;
let orthoCrs = "";
let orthoWorldProjectionSafe = true;
let orthoFullWidth = 0;
let orthoFullHeight = 0;
let orthoDisplayWidth = 0;
let orthoDisplayHeight = 0;
let orthoScaleX = 1;
let orthoScaleY = 1;

let tracksData = [];
let t0Ms = null;
let activeVideoClockOrigin = null;
let allTimes = [];
let currentIdx = 0;
let playing = false;
let playInterval = null;
let selectedTrackId = null;
let brakingEvents = [];
let selectedEventIndex = -1;
let selectedEventSnapshot = null;
let tracksAbortController = null;
let videosLoadVersion = 0, approachesLoadVersion = 0, eventsLoadVersion = 0, eventOpenVersion = 0;
let eventSortKey = "event_ts";
let eventSortDirection = "asc";

const COLOR_TRACK = "#36b36b";
const COLOR_SELECTED = "#ef4444";
const COLOR_POSITION = "#67b982";
const TICK_MS = 40;


function formatRelativeTime(ms) {
    const totalMs = Math.max(0, Math.floor(ms));
    const h = Math.floor(totalMs / 3600000);
    const m = Math.floor((totalMs % 3600000) / 60000);
    const s = Math.floor((totalMs % 60000) / 1000);
    const ms_ = totalMs % 1000;

    return (
        String(h).padStart(2, "0") + ":" +
        String(m).padStart(2, "0") + ":" +
        String(s).padStart(2, "0") + "." +
        String(ms_).padStart(3, "0")
    );
}


function buildTimeline() {
    const times = new Set();

    tracksData.forEach((track) => {
        track.points.forEach((point) => {
            times.add(point.t);
        });
    });

    allTimes = Array.from(times).sort((a, b) => a - b);
}


function getTrailLength() {
    return parseInt(
        document.getElementById("tvTrailLength").value || "30",
        10
    );
}


function getShowTrails() {
    return document.getElementById("tvShowTrails").checked;
}


function getShowIds() {
    return document.getElementById("tvShowIds").checked;
}

function pointsThrough(points, timestamp) {
    let low = 0;
    let high = points.length;
    while (low < high) {
        const middle = (low + high) >> 1;
        if (points[middle].t <= timestamp) low = middle + 1;
        else high = middle;
    }
    return low;
}


function visiblePointEnd(points, timestamp) {
    if (!points.length || timestamp < points[0].t || timestamp > points[points.length - 1].t + 1000) return 0;
    const end = pointsThrough(points, timestamp);
    return end && timestamp - points[end - 1].t <= 1000 ? end : 0;
}

function mapMeterToCanvas(mx, my) {
    if (!orthoWorldProjectionSafe || !orthoMeterCoordinates || !orthoTransform || !orthoDisplayWidth || !orthoFullWidth
        || !Number.isFinite(Number(mx)) || !Number.isFinite(Number(my))) {
        return null;
    }

    const [a, b, c, d, e, f] = orthoTransform;

    const det = a * e - b * d;

    if (Math.abs(det) < 1e-12) {
        return null;
    }

    const pixX = (e * (mx - c) - b * (my - f)) / det;
    const pixY = (a * (my - f) - d * (mx - c)) / det;

    const displayX = pixX * orthoScaleX;
    const displayY = pixY * orthoScaleY;

    return { x: displayX, y: displayY };
}


function trackPointToCanvas(point) {
    if (point.x != null && point.y != null) {
        const mapped = mapMeterToCanvas(Number(point.x), Number(point.y));
        if (mapped) return mapped;
    }
    if (Number.isFinite(Number(point.px_x)) && Number.isFinite(Number(point.px_y))) {
        return {
            x: Number(point.px_x) * orthoScaleX,
            y: Number(point.px_y) * orthoScaleY,
        };
    }
    return mapMeterToCanvas(point.x, point.y);
}


let viewerGeometry = null;

function drawGeometryOverlay() {
    if (!viewerGeometry || !document.getElementById("tvShowGeometry").checked) return;
    ctx.save();
    for (const [key, label, color] of [["stopbar_points_px", "Stop line", "#ff5252"], ["divider_points_px", "Divider", "#49b8ff"]]) {
        const points = viewerGeometry[key];
        if (!Array.isArray(points) || points.length !== 2 || !points.every(p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite))) continue;
        const metric = viewerGeometry[key.replace("_px", "_m")];
        if (viewerGeometry.crs && orthoCrs && viewerGeometry.crs !== orthoCrs) continue;
        const projected = Array.isArray(metric) && metric.length === 2
            ? metric.map(p => mapMeterToCanvas(p[0], p[1])) : null;
        const [a, b] = projected && projected.every(Boolean) ? projected
            : points.map(p => ({x:p[0] * orthoScaleX, y:p[1] * orthoScaleY}));
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
        ctx.strokeStyle = "#111"; ctx.lineWidth = 5; ctx.stroke();
        ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.stroke();
        for (const p of [a,b]) { ctx.beginPath(); ctx.arc(p.x,p.y,4,0,Math.PI*2); ctx.fillStyle=color; ctx.fill(); }
        ctx.font = "bold 12px sans-serif";
        ctx.textAlign = "left"; ctx.textBaseline = "bottom";
        const x = Math.max(4, Math.min(canvas.width - ctx.measureText(label).width - 4, (a.x+b.x)/2 + 5));
        const y = Math.max(16, Math.min(canvas.height - 4, (a.y+b.y)/2 - 5));
        ctx.strokeStyle="#111"; ctx.lineWidth=3; ctx.strokeText(label,x,y);
        ctx.fillStyle=color; ctx.fillText(label,x,y);
    }
    ctx.restore();
}

function playbackTimestamp() {
    return activeVideoClockOrigin != null
        ? activeVideoClockOrigin + videoPlayer.currentTime * 1000
        : allTimes[currentIdx];
}

function drawTracks() {
    // Decoded-frame callbacks already update the video box during playback.
    // Map timer ticks must not read and scan the same video frame again.
    if (!videoPlayer?.requestVideoFrameCallback || videoPlayer.paused) drawSelectedVideoVehicle();
    if (!ctx || !orthoImage) {
        return;
    }

    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    ctx.drawImage(
        orthoImage,
        0,
        0,
        canvas.width,
        canvas.height
    );

    drawGeometryOverlay();
    if (!allTimes.length || currentIdx >= allTimes.length) {
        return;
    }

    const currentT = playbackTimestamp();
    const trailLen = getTrailLength();
    const showTrails = getShowTrails();
    const showIds = getShowIds();

    [...tracksData].sort((a, b) => Number(a._key === selectedTrackId) - Number(b._key === selectedTrackId)).forEach((track) => {
        const isSelected = track._key === selectedTrackId;
        const color = isSelected ? COLOR_SELECTED : COLOR_TRACK;

        const pointEnd = visiblePointEnd(track.points, currentT);
        if (!pointEnd) {
            return;
        }

        const recentPoints = showTrails
            ? track.points.slice(Math.max(0, pointEnd - trailLen), pointEnd)
            : [];

        if (recentPoints.length >= 2) {
            ctx.beginPath();
            ctx.strokeStyle = color;
            ctx.lineWidth = isSelected ? 2.5 : 1.5;
            ctx.globalAlpha = isSelected ? 1.0 : 0.6;

            recentPoints.forEach((point, index) => {
                const pos = trackPointToCanvas(point);

                if (!pos) return;

                if (index === 0) {
                    ctx.moveTo(pos.x, pos.y);
                } else {
                    ctx.lineTo(pos.x, pos.y);
                }
            });

            ctx.stroke();
            ctx.globalAlpha = 1.0;
        }

        const latest = track.points[pointEnd - 1];
        const pos = trackPointToCanvas(latest);

        if (!pos) {
            return;
        }

        const radius = isSelected ? 10 : 8;

        ctx.beginPath();
        ctx.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
        ctx.fillStyle = isSelected
            ? COLOR_SELECTED
            : COLOR_POSITION;
        ctx.fill();

        if (showIds) {
            ctx.fillStyle = "white";
            ctx.font = "bold 14px Arial";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(
                String(track.track_id),
                pos.x,
                pos.y
            );
        }
    });

    ctx.fillStyle = "rgba(0, 0, 0, .62)";
    ctx.fillRect(8, 8, 250, 42);
    ctx.fillStyle = "white";
    ctx.font = "12px Arial";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`Sample ${currentIdx + 1} / ${allTimes.length}`, 15, 14);
    ctx.fillText(formatRecordingTime(currentT), 15, 30);

    if (orthoMeterCoordinates && orthoTransform) {
        const metresPerPixel = Math.hypot(orthoTransform[0], orthoTransform[3]) / orthoScaleX;
        const barMetres = [10, 5, 2, 1, .5, .2, .1].find(m => m / metresPerPixel <= 160);
        const barPixels = barMetres / metresPerPixel;
        if (Number.isFinite(barPixels)) {
        const y = canvas.height - 20;
        ctx.strokeStyle = "white";
        ctx.lineWidth = 3;
        ctx.beginPath(); ctx.moveTo(15, y); ctx.lineTo(15 + barPixels, y); ctx.stroke();
        ctx.fillStyle = "white"; ctx.fillText(`${barMetres} m`, 15, y - 16);
        }
    }

    const relativeMs = currentT - t0Ms;
    tvCurrentTime.textContent = formatRelativeTime(relativeMs);
    tvTimeline.value = String(currentIdx);
}


function updateSelectedTrackPanel() {
    if (!selectedTrackId) {
        return;
    }

    const track = tracksData.find(
        (t) => t._key === selectedTrackId
    );

    if (!track) {
        return;
    }

    const currentT =
        allTimes.length > currentIdx
            ? playbackTimestamp()
            : null;

    const pointEnd = currentT ? pointsThrough(track.points, currentT) : 0;
    const latest = pointEnd ? track.points[pointEnd - 1] : null;

    document.getElementById("tvSelTrackId").textContent =
        String(track.track_id);

    document.getElementById("tvSelClass").textContent =
        track.class || "-";

    document.getElementById("tvSelVideo").textContent =
        displayVideoName(track.video) || "-";

    const firstT = track.points[0]?.t;
    const lastT = track.points[track.points.length - 1]?.t;

    document.getElementById("tvSelFirst").textContent =
        firstT != null
            ? formatRelativeTime(firstT - t0Ms)
            : "-";

    document.getElementById("tvSelLast").textContent =
        lastT != null
            ? formatRelativeTime(lastT - t0Ms)
            : "-";

    document.getElementById("tvSelPoints").textContent =
        String(track.points.length);

    document.getElementById("tvSelMapX").textContent =
        latest ? latest.x.toFixed(2) : "-";

    document.getElementById("tvSelMapY").textContent =
        latest ? latest.y.toFixed(2) : "-";

    tvExportSelectedButton.disabled = false;
}


function renderTrackTable() {
    const container = document.getElementById("tvTrackTable");

    if (!tracksData.length) {
        container.innerHTML =
            '<p class="muted" style="padding:8px; font-size:12px;">No tracks loaded.</p>';
        return;
    }

    const visibleTracks = tracksData.slice(0, 1000);
    const rows = visibleTracks.map((track) => {
        const isSelected =
            track._key === selectedTrackId;

        const firstT = track.points[0]?.t;
        const lastT =
            track.points[track.points.length - 1]?.t;

        return `
            <tr class="${isSelected ? "track-row-selected" : ""}"
                data-track-key="${escapeHtml(track._key)}">
                <td>${escapeHtml(String(track.track_id))}</td>
                <td>${escapeHtml(track.class || "-")}</td>
                <td>${escapeHtml(displayVideoName(track.video) || "-")}</td>
                <td>
                    ${firstT != null
                        ? formatRelativeTime(firstT - t0Ms)
                        : "-"}
                </td>
                <td>
                    ${lastT != null
                        ? formatRelativeTime(lastT - t0Ms)
                        : "-"}
                </td>
                <td>${track.points.length}</td>
            </tr>
        `;
    }).join("");

    const notice = tracksData.length > visibleTracks.length
        ? `<p class="muted" style="padding:6px">Showing the first ${visibleTracks.length.toLocaleString()} of ${tracksData.length.toLocaleString()} tracks. Export includes all loaded tracks.</p>`
        : "";
    container.innerHTML = `${notice}
        <table>
            <thead>
                <tr>
                    <th>Track ID</th>
                    <th>Class</th>
                    <th>Video</th>
                    <th>Start</th>
                    <th>End</th>
                    <th>Points</th>
                </tr>
            </thead>
            <tbody>${rows}</tbody>
        </table>
    `;
}


function selectTrack(trackKey) {
    ++eventOpenVersion;
    selectedEventSnapshot = null;
    videoPlayer.dataset.highlightEventKey = "";
    selectedTrackId = trackKey;
    updateSelectedTrackPanel();
    renderTrackTable();
    drawTracks();
}


function startPlayback() {
    if (playing) {
        return;
    }

    if (!allTimes.length) return;
    playing = true;
    tvPlayButton.disabled = true;
    tvPauseButton.disabled = false;

    const speed = parseFloat(
        tvPlaybackSpeed.value || "1"
    );
    if (activeVideoClockOrigin != null) {
        videoPlayer.playbackRate = speed;
        // The loaded trajectories cover only a short review window. Their
        // bounds must never rewind or constrain the video's playback clock.
        if (videoPlayer.paused) {
            const origin = activeVideoClockOrigin;
            videoPlayer.play().catch(error => {
                if (error?.name !== "AbortError" && activeVideoClockOrigin === origin) stopPlayback();
            });
        }
    }

    if (!allTimes.length) {
        return;
    }

    let playbackTime = allTimes[currentIdx];
    let lastTick = performance.now();

    playInterval = setInterval(() => {
        const now = performance.now();
        if (activeVideoClockOrigin != null) {
            syncMapToVideo();
            return;
        }
        playbackTime += (now - lastTick) * speed;
        lastTick = now;
        if (playbackTime >= allTimes[allTimes.length - 1]) {
            currentIdx = allTimes.length - 1;
            drawTracks();
            stopPlayback();
            return;
        }

        if (allTimes[currentIdx] > playbackTime) currentIdx = 0;
        while (currentIdx + 1 < allTimes.length && allTimes[currentIdx + 1] <= playbackTime) currentIdx++;
        tvTimeline.value = String(currentIdx);
        drawTracks();
        updateSelectedTrackPanel();

    }, TICK_MS);
}

function syncMapToVideo() {
    if (activeVideoClockOrigin == null || !allTimes.length) return;
    const target = activeVideoClockOrigin + videoPlayer.currentTime * 1000;
    let low = 0, high = allTimes.length;
    while (low < high) {
        const mid = (low + high) >>> 1;
        if (allTimes[mid] <= target) low = mid + 1; else high = mid;
    }
    currentIdx = Math.max(0, low - 1);
    tvTimeline.value = String(currentIdx);
    drawTracks(); updateSelectedTrackPanel();
}


function stopPlayback() {
    playing = false;
    if (activeVideoClockOrigin != null) videoPlayer.pause();
    clearInterval(playInterval);
    playInterval = null;
    tvPlayButton.disabled = !allTimes.length;
    tvPauseButton.disabled = true;
}


function resetPlayback() {
    stopPlayback();
    currentIdx = 0;
    if (activeVideoClockOrigin != null && allTimes.length) videoPlayer.currentTime = Math.max(0, (allTimes[0] - activeVideoClockOrigin) / 1000);
    tvTimeline.value = "0";
    tvCurrentTime.textContent = "00:00:00.000";
    drawTracks();
}


async function loadIntersections() {
    try {
        const data = await fetchJson(
            "/api/overview/intersections"
        );

        const select =
            document.getElementById("tvIntersectionId");

        const existing = select.innerHTML;

        data.forEach((item) => {
            const option =
                document.createElement("option");

            option.value = item.intersection_id;
            option.textContent = `Intersection ${item.intersection_id}${item.name ? ` · ${item.name}` : ""}`;
            select.appendChild(option);
        });

        select.addEventListener("change", async () => {
            clearIntersectionSelectionState();
            await loadApproachesForIntersection();
            await loadVideosForIntersection();
        });
        const requested = new URLSearchParams(window.location.search);
        if (data.some(item => String(item.intersection_id) === requested.get("intersection_id"))) {
            select.value = requested.get("intersection_id");
            await loadApproachesForIntersection();
            const approach = requested.get("approach_id");
            const approaches = document.getElementById("tvApproachId");
            if ([...approaches.options].some(option => option.value === approach)) approaches.value = approach;
            await loadVideosForIntersection();
        }

    } catch (error) {
        showMessage(
            tvLoadMessage,
            error.message,
            "error"
        );
    }
}


async function loadVideosForIntersection() {
    const version = ++videosLoadVersion;
    const approach = document.getElementById("tvApproachId").value;
    const intersectionId =
        document.getElementById("tvIntersectionId").value;

    const videoSelect =
        document.getElementById("tvVideo");

    videoSelect.innerHTML =
        '<option value="">All videos</option>';

    if (!intersectionId) {
        return;
    }

    try {
        const data = await fetchJson(
            `/api/tracksviewer/videos?intersection_id=${encodeURIComponent(intersectionId)}&approach_id=${encodeURIComponent(approach)}`
        );

        if (version !== videosLoadVersion || document.getElementById("tvIntersectionId").value !== intersectionId || document.getElementById("tvApproachId").value !== approach) return;
        data.sort((a, b) => displayVideoName(a.video).localeCompare(displayVideoName(b.video)));
        data.forEach((item) => {
            const option =
                document.createElement("option");

            option.value = item.video;
            const pending = item.status === "processing" ? "processing — trajectories pending" : item.status === "queued" ? "queued for processing" : "no mapped trajectories";
            option.textContent = displayVideoName(item.video) + (Number(item.mapped_rows) ? "" : ` — ${pending}`);
            option.dataset.approachId = item.approach_id || "";
            option.dataset.firstTimestamp = item.first_timestamp || "";
            option.dataset.lastTimestamp = item.last_timestamp || "";
            option.dataset.recordingStartMs = item.recording_start_ms ?? "";
            videoSelect.appendChild(option);
        });
        videoSelect.options[0].textContent = `All videos (${data.length})`;
        showMessage(
            tvLoadMessage,
            data.length
                ? `${data.length} linked video(s); ${data.filter(item => Number(item.mapped_rows) > 0).length} with mapped trajectories.`
                : "No linked videos found for this intersection.",
            data.length ? "info" : "warning"
        );

    } catch (error) {
        if (version !== videosLoadVersion) return;
        showMessage(
            tvLoadMessage,
            error.message,
            "error"
        );
    }
}

async function loadApproachesForIntersection() {
    const version = ++approachesLoadVersion;
    const intersectionId = document.getElementById("tvIntersectionId").value;
    const select = document.getElementById("tvApproachId");
    select.innerHTML = '<option value="">All approaches</option>';
    if (!intersectionId) return;
    try {
        const data = await fetchJson(`/api/tracksviewer/approaches?intersection_id=${encodeURIComponent(intersectionId)}`);
        if (version !== approachesLoadVersion || document.getElementById("tvIntersectionId").value !== intersectionId) return;
        data.forEach((item) => {
            const option = document.createElement("option");
            option.value = item.approach_id;
            option.textContent = item.approach_id;
            select.appendChild(option);
        });
        if (data.length === 1) {
            select.value = data[0].approach_id;
        } else if (data.some((item) => item.approach_id === "toward_cam_main")) {
            select.value = "toward_cam_main";
        }
    } catch (error) {
        if (version !== approachesLoadVersion) return;
        showMessage(document.getElementById("tvEventMessage"), error.message, "error");
    }
}

function recordingTimestamp(value) {
    if (value == null || value === "") return null;
    const text = String(value).replace(" ", "T");
    // Database epochs encode the recording clock in UTC, not browser local time.
    const epoch = Date.parse(/(?:Z|[+-]\d{2}:?\d{2})$/i.test(text) ? text : `${text}Z`);
    return Number.isFinite(epoch) ? epoch : null;
}

function formatRecordingTime(ms) {
    return new Date(ms).toLocaleString(undefined, {timeZone: "UTC"});
}

function toDatetimeInput(ms) {
    return new Date(ms).toISOString().slice(0, 19);
}

function syncWindowEnd() {
    const start = document.getElementById("tvStartDatetime").value;
    const seconds = Math.max(5, Math.min(3600, Number(document.getElementById("tvWindowSeconds").value) || 60));
    document.getElementById("tvWindowSeconds").value = String(seconds);
    const startMs = recordingTimestamp(start);
    document.getElementById("tvEndDatetime").value = startMs != null
        ? toDatetimeInput(startMs + seconds * 1000)
        : "";

}


async function loadOrthophoto(intersectionId, approachId, signal) {
    let url;
    try {
        const info = await fetchJson(
            `/api/tracksviewer/orthophoto/${encodeURIComponent(intersectionId)}`
            + `?approach_id=${encodeURIComponent(approachId)}`, {cache:"no-store", signal}
        );
        if (signal.aborted) return false;
        const cacheKey = info.revision ? JSON.stringify([intersectionId, approachId, info.path, info.revision]) : null;
        const metadata = (async () => {
            const response = await fetch(info.metadata_url, {cache:"no-store", signal});
            if (!response.ok) throw new Error(`Orthophoto metadata could not be loaded (${response.status}).`);
            return response.json();
        })();
        const image = (async () => {
            if (cacheKey && orthoPreviewCache?.key === cacheKey) return orthoPreviewCache.image;
            const response = await fetch(info.preview_url, {signal});
            if (!response.ok) throw new Error(`Orthophoto preview could not be loaded (${response.status}).`);
            const blob = await response.blob();
            if (signal.aborted) return null;
            url = window.URL.createObjectURL(blob);
            const img = new Image();
            await new Promise((resolve, reject) => {
                img.onload = resolve;
                img.onerror = () => reject(new Error("The orthophoto preview could not be decoded."));
                img.src = url;
            });
            if (cacheKey && !signal.aborted) orthoPreviewCache = {key:cacheKey, image:img};
            return img;
        })();
        const geometryInput = (async () => {
            try {
                const response = await fetch(`/api/geometry/${encodeURIComponent(intersectionId)}/${encodeURIComponent(approachId)}`, {cache:"no-store", signal});
                if (response.ok) return {geometry:await response.json(), geometryNote:""};
                if (response.status === 404) return {geometry:null, geometryNote:" · No saved geometry"};
            } catch (error) { /* An aborted request is discarded below. */ }
            return {geometry:null, geometryNote:" · Could not load geometry"};
        })();
        const [meta, img, {geometry, geometryNote}] = await Promise.all([metadata, image, geometryInput]);
        if (signal.aborted) return false;
        // Commit the image, transform and geometry together, only for the active request.
        orthoMeterCoordinates = Array.isArray(meta.transform_m) && meta.transform_m.length === 6;
        orthoTransform = orthoMeterCoordinates ? meta.transform_m : meta.transform;
        orthoCrs = meta.crs || "";
        orthoFullWidth = meta.width;
        orthoFullHeight = meta.height;
        orthoDisplayWidth = img.naturalWidth;
        orthoDisplayHeight = img.naturalHeight;
        orthoScaleX = orthoDisplayWidth / orthoFullWidth;
        orthoScaleY = orthoDisplayHeight / orthoFullHeight;
        orthoImage = img;
        viewerGeometry = geometry;
        orthoWorldProjectionSafe = !(geometry?.crs && orthoCrs && geometry.crs !== orthoCrs);
        document.getElementById("tvMapStatus").textContent = info.filename + geometryNote
            + (orthoWorldProjectionSafe ? "" : " · Saved geometry uses a different map CRS; review Geometry");
        canvas.width = orthoDisplayWidth;
        canvas.height = orthoDisplayHeight;
        canvas.style.display = "block";
        if (placeholder) placeholder.style.display = "none";
        drawTracks();
        return true;
    } catch (error) {
        if (!signal.aborted) showMessage(tvLoadMessage, error.message || "Could not load the orthophoto.", "error");
        return false;
    } finally {
        if (url) window.URL.revokeObjectURL(url);
    }
}


function selectVideoWindow() {
    const option = document.getElementById("tvVideo").selectedOptions[0];
    if (!option?.value || !option.dataset.firstTimestamp) return;
    const first = option.dataset.firstTimestamp.replace(" ", "T");
    const last = (option.dataset.lastTimestamp || "").replace(" ", "T");
    document.getElementById("tvStartDatetime").value = first;
    const span = recordingTimestamp(last) - recordingTimestamp(first);
    if (Number.isFinite(span) && span >= 0) {
        document.getElementById("tvWindowSeconds").value = String(Math.max(5, Math.min(3600, Math.floor(span / 1000) + 1)));
    }
    syncWindowEnd();
}

function selectVideoApproach() {
    const option = document.getElementById("tvVideo").selectedOptions[0];
    if (option?.value && option.dataset.approachId) {
        document.getElementById("tvApproachId").value = option.dataset.approachId;
    }
}

async function loadTracks() {
    clearTracks(false);
    selectVideoApproach();
    syncWindowEnd();
    const intersectionId =
        document.getElementById("tvIntersectionId").value;

    const approachId =
        document.getElementById("tvApproachId").value;

    const video =
        document.getElementById("tvVideo").value;

    const startDatetime =
        document.getElementById("tvStartDatetime").value;

    const endDatetime =
        document.getElementById("tvEndDatetime").value;

    const vehicleClass =
        document.getElementById("tvVehicleClass").value;

    if (!intersectionId || !approachId || !video) {
        showMessage(
            tvLoadMessage,
            "Select an intersection, a specific approach, and a specific video to load trajectories.",
            "error"
        );
        return;
    }

    tvLoadTracksButton.disabled = true;
    tvLoadTracksButton.textContent = "Loading";

    showMessage(
        tvLoadMessage,
        "Loading orthophoto and querying tracks.",
        "info"
    );

    if (tracksAbortController) tracksAbortController.abort();
    const controller = new AbortController();
    tracksAbortController = controller;
    const params = new URLSearchParams();

    params.set("intersection_id", intersectionId);
    params.set("approach_id", approachId);

    if (video) {
        params.set("video", video);
    }

    if (startDatetime) {
        params.set(
            "start_datetime",
            startDatetime.replace("T", " ")
        );
    }

    if (endDatetime) {
        params.set(
            "end_datetime",
            endDatetime.replace("T", " ")
        );
    }

    if (vehicleClass) {
        params.set("vehicle_class", vehicleClass);
    }

    try {
        const [orthoLoaded, data] = await Promise.all([
            loadOrthophoto(intersectionId, approachId, controller.signal),
            fetchJson(`/api/tracksviewer/query?${params.toString()}`, {signal: controller.signal}),
        ]);

        if (controller.signal.aborted) return false;
        if (!orthoLoaded) {
            clearTracks(false);
            return false;
        }
        tracksData = (data.tracks || []).map((track) => ({
            ...track,
            _key: `${track.video}::${track.track_id}`
        }));
        t0Ms = data.t0_ms;
        selectedTrackId = null;
        currentIdx = 0;

        buildTimeline();

        tvTimeline.max = String(
            Math.max(0, allTimes.length - 1)
        );

        tvTimeline.value = "0";
        tvTimeline.disabled = allTimes.length === 0;

        tvPlayButton.disabled = allTimes.length === 0;
        tvPauseButton.disabled = true;
        tvResetButton.disabled = allTimes.length === 0;
        tvPlaybackSpeed.disabled = allTimes.length === 0;
        tvExportAllButton.disabled = tracksData.length === 0;
        tvExportSelectedButton.disabled = true;

        drawTracks();
        renderTrackTable();

        const sampleCount = tracksData.reduce((sum, track) => sum + track.points.length, 0);
        const span = allTimes.length > 1 ? formatRelativeTime(allTimes.at(-1) - allTimes[0]) : "00:00:00.000";
        const first = allTimes.length ? formatRecordingTime(allTimes[0]) : "-";
        tvStatus.textContent = `${tracksData.length} tracks · ${sampleCount} samples · ${span} · ${first}`;

        showMessage(
            tvLoadMessage,
            `Loaded ${tracksData.length} track(s).`,
            "success"
        );
        return true;

    } catch (error) {
        if (controller.signal.aborted) return false;
        clearTracks(false);
        showMessage(
            tvLoadMessage,
            error.message,
            "error"
        );
    } finally {
        if (tracksAbortController === controller) {
            tvLoadTracksButton.disabled = false;
            tvLoadTracksButton.textContent = "Load trajectories";
        }
    }
}


function clearTracks(invalidateEvent = true) {
    if (invalidateEvent) ++eventOpenVersion;
    selectedEventSnapshot = null;
    tvLoadTracksButton.disabled = false;
    tvLoadTracksButton.textContent = "Load trajectories";
    videoPlayer.dataset.highlightEventKey = "";
    viewerGeometry = null;
    if (tracksAbortController) tracksAbortController.abort();
    stopPlayback();
    activeVideoClockOrigin = null;

    tracksData = [];
    t0Ms = null;
    allTimes = [];
    currentIdx = 0;
    selectedTrackId = null;
    orthoImage = null;

    if (ctx) {
        ctx.clearRect(
            0,
            0,
            canvas.width,
            canvas.height
        );
    }

    canvas.style.display = "none";

    if (placeholder) {
        placeholder.style.display = "flex";
    }

    tvTimeline.value = "0";
    tvTimeline.disabled = true;
    tvCurrentTime.textContent = "00:00:00.000";
    tvStatus.textContent = "No data loaded";

    tvPlayButton.disabled = true;
    tvPauseButton.disabled = true;
    tvResetButton.disabled = true;
    tvPlaybackSpeed.disabled = true;
    tvExportAllButton.disabled = true;
    tvExportSelectedButton.disabled = true;

    renderTrackTable();
    drawSelectedVideoVehicle();

    showMessage(tvLoadMessage, "Cleared.", "info");
}


function clearIntersectionSelectionState() {
    ++videosLoadVersion; ++approachesLoadVersion; ++eventsLoadVersion; ++eventOpenVersion;
    clearTracks();
    brakingEvents = [];
    selectedEventIndex = -1;
    renderEvents();
    document.getElementById("tvExportEventsButton").disabled = true;

    if (videoPlayer) {
        videoPlayer.pause();
        videoPlayer.dataset.videoName = "";
        videoPlayer.removeAttribute("src");
        videoPlayer.load();
        videoPlayer.style.display = "none";
    }
    if (videoPlaceholder) {
        videoPlaceholder.textContent = "Select a video or open a braking event.";
        videoPlaceholder.style.display = "block";
    }
    document.getElementById("tvVideoStatus").textContent = "No video selected";
}


function exportAllTracks() {
    const intersection = document.getElementById("tvIntersectionId").value;
    const video = document.getElementById("tvVideo").value;
    if (!intersection || !video) {
        showMessage(tvLoadMessage, "Select a trajectory video to export.", "error");
        return;
    }
    const params = new URLSearchParams({intersection_id: intersection, video, full_video: "true"});
    window.location.href = `/api/tracksviewer/export?${params.toString()}`;
}


function exportSelectedTrack() {
    if (!selectedTrackId) {
        return;
    }

    const intersectionId =
        document.getElementById("tvIntersectionId").value;

    const params = new URLSearchParams();

    const selected = tracksData.find((track) => track._key === selectedTrackId);
    if (!selected) return;
    params.set("track_id", String(selected.track_id));
    params.set("video", selected.video);

    if (intersectionId) {
        params.set("intersection_id", intersectionId);
    }

    window.location.href =
        `/api/tracksviewer/export?${params.toString()}`;
}

const videoPlayer = document.getElementById("tvVideoPlayer");
const videoPlaceholder = document.getElementById("tvVideoPlaceholder");
const videoTimeline = document.getElementById("tvVideoTimeline");
const videoPlayButton = document.getElementById("tvVideoPlayButton");
const videoPauseButton = document.getElementById("tvVideoPauseButton");

const videoHighlight = document.getElementById("tvVideoHighlight");
const videoHighlightContext = videoHighlight?.getContext("2d");
const videoBoxFrame = document.createElement("canvas");
const videoBoxFrameContext = videoBoxFrame.getContext("2d", {willReadFrequently: true});
let lastVideoHighlight = null;

function drawSavedEventPosition(context, snapshot, mediaTime, width, height) {
    if (!snapshot || snapshot.schema !== 1 || !Array.isArray(snapshot.points) ||
            snapshot.frame_width !== videoPlayer.videoWidth ||
            snapshot.frame_height !== videoPlayer.videoHeight ||
            !Number.isFinite(mediaTime) || !Number.isFinite(snapshot.fps) || snapshot.fps <= 0) return;
    const frame = Math.round(mediaTime * snapshot.fps);
    const pointIndex = snapshot.points.findIndex(p => p[0] === frame);
    if (pointIndex < 0) return; // No invented position in an occlusion or gap.
    const point = snapshot.points[pointIndex];
    if (!Number.isFinite(point[2]) || !Number.isFinite(point[3])) return;
    const scale = Math.min(width / snapshot.frame_width, height / snapshot.frame_height);
    const offsetX = (width - snapshot.frame_width * scale) / 2;
    const offsetY = (height - snapshot.frame_height * scale) / 2;
    const xy = p => [offsetX + p[2] * scale, offsetY + p[3] * scale];
    const color = snapshot.source === "cotracker3" ? "#00e5ff" : "#ffcf48";
    context.strokeStyle = color;
    context.fillStyle = color;
    context.lineWidth = 2.5;
    context.beginPath();
    for (let i = Math.max(0, pointIndex - Math.ceil(snapshot.fps)); i <= pointIndex; i++) {
        const p = snapshot.points[i];
        if (!Number.isFinite(p[2]) || !Number.isFinite(p[3])) continue;
        const [x, y] = xy(p);
        if (i > 0 && snapshot.points[i - 1][0] === p[0] - 1 && i > Math.max(0, pointIndex - Math.ceil(snapshot.fps))) context.lineTo(x, y);
        else context.moveTo(x, y);
    }
    context.stroke();
    const [x, y] = xy(point);
    context.beginPath();
    context.arc(x, y, 6, 0, 2 * Math.PI);
    context.fill();
    context.strokeStyle = "#10202a";
    context.stroke();
    context.font = "bold 12px sans-serif";
    context.fillText(snapshot.source === "cotracker3" ? "CoTracker position" : "Saved box position", x + 10, y - 9);
}

function drawSavedEventBox(context, snapshot, mediaTime, width, height) {
    if (!snapshot || !Array.isArray(snapshot.boxes) ||
            snapshot.frame_width !== videoPlayer.videoWidth ||
            snapshot.frame_height !== videoPlayer.videoHeight ||
            !Number.isFinite(mediaTime) || !Number.isFinite(snapshot.fps) || snapshot.fps <= 0) return false;
    const frame = Math.round(mediaTime * snapshot.fps);
    const entry = snapshot.boxes.find(box => box[0] === frame);
    // Box evidence is exact-frame only. A gap must not fall back to image search.
    if (!entry) return true;
    const [, x1, y1, x2, y2] = entry;
    if (![x1, y1, x2, y2].every(Number.isFinite) ||
            x1 < 0 || y1 < 0 || x2 > snapshot.frame_width ||
            y2 > snapshot.frame_height || x2 <= x1 || y2 <= y1) return true;
    const scale = Math.min(width / snapshot.frame_width, height / snapshot.frame_height);
    const offsetX = (width - snapshot.frame_width * scale) / 2;
    const offsetY = (height - snapshot.frame_height * scale) / 2;
    context.strokeStyle = COLOR_SELECTED;
    context.lineWidth = Math.max(4, 8 * scale);
    context.strokeRect(offsetX + x1 * scale, offsetY + y1 * scale,
        (x2 - x1) * scale, (y2 - y1) * scale);
    return true;
}

function eventVehiclePosition(event, tracks, videoName, timestamp, width, height, frameWidth, frameHeight) {
    if (!event || event.video !== videoName || !Number.isFinite(timestamp) ||
            Math.min(width, height, frameWidth, frameHeight) <= 0) return null;
    const track = tracks.find(t => t.video === event.video && String(t.track_id) === String(event.track_id));
    if (!track) return null;
    const end = pointsThrough(track.points, timestamp);
    const candidates = [track.points[end - 1], track.points[end]].filter(Boolean);
    const point = candidates.sort((a, b) => Math.abs(a.t - timestamp) - Math.abs(b.t - timestamp))[0];
    // Do not carry the pointer across missing observations or a track exit.
    if (!point || Math.abs(point.t - timestamp) > 100 || point.cam_x == null || point.cam_y == null ||
            !Number.isFinite(Number(point.cam_x)) || !Number.isFinite(Number(point.cam_y)) ||
            point.cam_x < 0 || point.cam_x >= frameWidth || point.cam_y < 0 || point.cam_y >= frameHeight) return null;
    const scale = Math.min(width / frameWidth, height / frameHeight);
    return {sourceX: Number(point.cam_x), sourceY: Number(point.cam_y), x: (width - frameWidth * scale) / 2 + Number(point.cam_x) * scale,
            y: (height - frameHeight * scale) / 2 + Number(point.cam_y) * scale};
}

function annotatedVehicleBox(image, footX, footY) {
    const {width, height, data} = image;
    const outline = (x, y) => {
        if (x < 0 || y < 0 || x >= width || y >= height) return false;
        const i = (y * width + x) * 4, r = data[i], g = data[i + 1], b = data[i + 2];
        return (g > 110 && g > r * 1.35 && g > b * 1.35) ||
            (r > 130 && g > 130 && b < Math.min(r, g) * .65 && Math.abs(r - g) < 90);
    };
    const near = (x, y) => outline(x, y) || outline(x - 1, y) || outline(x + 1, y);
    const horizontal = (left, right, y) => {
        let count = 0;
        for (let x = left; x <= right; x++) if (outline(x,y) || outline(x,y-1) || outline(x,y+1)) count++;
        return count / (right - left + 1);
    };
    const matches = [];
    for (let bottom = Math.max(0, Math.round(footY) - 12); bottom <= Math.min(height - 1, Math.round(footY) + 12); bottom++) {
        const centre = Math.round(footX);
        if (!near(centre, bottom)) continue;
        let left = centre, right = centre, gap = 0;
        for (let x = centre; x >= 0; x--) {if (outline(x,bottom)) {left=x;gap=0;} else if (++gap > 3) break;}
        gap = 0;
        for (let x = centre; x < width; x++) {if (outline(x,bottom)) {right=x;gap=0;} else if (++gap > 3) break;}
        const boxWidth = right - left;
        if (boxWidth < 12 || boxWidth > width * .8 || Math.abs((left+right)/2 - footX) > Math.min(20, 3 + boxWidth * .2)) continue;
        let top = bottom, missing = 0;
        for (let y = bottom - 1; y >= 0; y--) {
            if (near(left+1,y) && near(right-1,y)) {top=y;missing=0;} else if (++missing > 3) break;
        }
        if (bottom - top < 10 || horizontal(left,right,top) < .65 || horizontal(left,right,bottom) < .8) continue;
        matches.push({left,right,top,bottom,score:Math.abs(bottom-footY)+Math.abs((left+right)/2-footX)});
    }
    matches.sort((a,b)=>a.score-b.score);
    const best = matches[0];
    if (!best || matches.some(b => Math.abs(b.left-best.left)>5 || Math.abs(b.right-best.right)>5 || Math.abs(b.top-best.top)>5)) return null;
    return best;
}

function drawSelectedVideoVehicle(mediaTime = videoPlayer?.currentTime) {
    if (!videoHighlightContext) return;
    const width = videoHighlight.clientWidth, height = videoHighlight.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    if (videoHighlight.width !== Math.round(width * dpr)) videoHighlight.width = Math.round(width * dpr);
    if (videoHighlight.height !== Math.round(height * dpr)) videoHighlight.height = Math.round(height * dpr);
    const context = videoHighlightContext;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
    const previous = lastVideoHighlight;
    lastVideoHighlight = null;
    const event = brakingEvents[selectedEventIndex];
    if (!event || videoPlayer.dataset.highlightEventKey !== `${event.video}::${event.track_id}` ||
            selectedTrackId !== `${event.video}::${event.track_id}` ||
            videoPlayer.readyState < 2 || videoPlayer.seeking || videoPlayer.style.display === "none") return;
    if (typeof selectedEventSnapshot !== "undefined" && selectedEventSnapshot)
        drawSavedEventPosition(context, selectedEventSnapshot, mediaTime, width, height);
    if (!videoPlayer.dataset.highlightStart) return;
    const start = Number(videoPlayer.dataset.highlightStart);
    if (!Number.isFinite(start) || mediaTime < start || mediaTime > Number(event.t_end) + 5) return;
    if (drawSavedEventBox(context, selectedEventSnapshot, mediaTime, width, height)) return;
    const option = document.getElementById("tvVideo").selectedOptions[0];
    const origin = option?.value === event.video ? option.dataset.recordingStartMs : null;
    if (origin == null || origin === "" || !Number.isFinite(Number(origin))) return;
    const position = eventVehiclePosition(event, tracksData, videoPlayer.dataset.videoName,
        Number(origin) + mediaTime * 1000, width, height, videoPlayer.videoWidth, videoPlayer.videoHeight);
    if (!position) return;
    // Match the painted tracking rectangle at the recorded footpoint. Hide an
    // ambiguous/missing match instead of inventing a vehicle-sized rectangle.
    const frameScale = Math.min(1, 960 / videoPlayer.videoWidth);
    const frameWidth = Math.round(videoPlayer.videoWidth * frameScale);
    const frameHeight = Math.round(videoPlayer.videoHeight * frameScale);
    if (videoBoxFrame.width !== frameWidth) videoBoxFrame.width = frameWidth;
    if (videoBoxFrame.height !== frameHeight) videoBoxFrame.height = frameHeight;
    let box;
    try {
        videoBoxFrameContext.drawImage(videoPlayer, 0, 0, frameWidth, frameHeight);
        box = annotatedVehicleBox(videoBoxFrameContext.getImageData(0, 0, frameWidth, frameHeight), position.sourceX * frameScale, position.sourceY * frameScale);
    } catch { return; }
    const key = `${event.video}::${event.track_id}::${event.t_start}::${event.t_end}`;
    if (box) {
        lastVideoHighlight = {key, box, mediaTime, x: position.sourceX * frameScale, y: position.sourceY * frameScale};
    } else if (previous?.key === key && mediaTime >= previous.mediaTime && mediaTime - previous.mediaTime <= 0.2) {
        const dx = position.sourceX * frameScale - previous.x;
        const dy = position.sourceY * frameScale - previous.y;
        // Bridge at most three 15fps frames using this same track's observed
        // motion. Never carry an old box across a jump, seek or missing track.
        if (Math.hypot(dx, dy) <= frameWidth * 0.05) {
            box = {...previous.box, left: previous.box.left + dx, right: previous.box.right + dx,
                top: previous.box.top + dy, bottom: previous.box.bottom + dy};
            lastVideoHighlight = previous;
        }
    }
    if (!box) return;
    const scale = Math.min(width / videoPlayer.videoWidth, height / videoPlayer.videoHeight) / frameScale;
    const offsetX = (width - videoPlayer.videoWidth * frameScale * scale) / 2;
    const offsetY = (height - videoPlayer.videoHeight * frameScale * scale) / 2;
    context.strokeStyle = COLOR_SELECTED;
    // The painted tracking border and its compression fringe span several
    // source pixels. Cover that band at the same scale as the matched box.
    context.lineWidth = Math.max(4, 8 * scale);
    context.strokeRect(offsetX + box.left * scale, offsetY + box.top * scale,
        (box.right - box.left) * scale, (box.bottom - box.top) * scale);
}


function formatVideoTime(seconds) {
    if (!Number.isFinite(seconds)) return "00:00";
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function updateVideoControls() {
    const ready = Number.isFinite(videoPlayer?.duration) && videoPlayer.duration > 0
        && videoPlayer.readyState >= 1 && !videoPlayer.error;
    videoTimeline.disabled = !ready;
    videoPlayButton.disabled = !ready || !videoPlayer.paused;
    videoPauseButton.disabled = !ready || videoPlayer.paused;
    if (ready) videoTimeline.value = String(Math.round((videoPlayer.currentTime / videoPlayer.duration) * 1000));
    document.getElementById("tvVideoTime").textContent = `${formatVideoTime(videoPlayer?.currentTime)} / ${formatVideoTime(videoPlayer?.duration)}`;
}

function openProcessedVideo(videoName, seekSeconds = null, autoplay = false, onPlaybackStarted = null, eventTrackKey = "", clockOrigin = null) {
    if (!videoName) return;
    const reuseVideo = videoPlayer.dataset.videoName === videoName
        && videoPlayer.getAttribute("src") && !videoPlayer.error;
    const preservePosition = eventTrackKey && reuseVideo && videoPlayer.readyState >= 1
        && (videoPlayer.dataset.userPaused === "true" || videoPlayer.dataset.userSeeked === "true");
    stopPlayback();
    videoPlayer.pause();
    activeVideoClockOrigin = clockOrigin;
    // The buffer and activation passes belong to one event selection. Preserve
    // an explicit pause between them; a new selection starts a fresh request.
    if (!eventTrackKey) {
        videoPlayer.dataset.userPaused = "false";
        videoPlayer.dataset.userSeeked = "false";
    }
    videoPlaceholder.style.display = "none";
    videoPlayer.style.display = "block";
    document.getElementById("tvVideoStatus").textContent = `Opening ${displayVideoName(videoName)}…`;
    videoPlayer.dataset.videoName = "";
    videoPlayer.dataset.highlightEventKey = eventTrackKey;
    drawSelectedVideoVehicle();
    videoPlayer.dataset.videoName = videoName;
    videoPlayer.dataset.highlightStart = seekSeconds == null ? "" : String(Math.max(0, seekSeconds));
    videoPlayer.onplaying = onPlaybackStarted ? () => {
        if (videoPlayer.paused || videoPlayer.dataset.userPaused === "true") return;
        videoPlayer.onplaying = null;
        onPlaybackStarted();
    } : null;
    videoPlayer.onloadedmetadata = () => {
        videoPlayer.onloadedmetadata = null;
        if (seekSeconds != null && !preservePosition && videoPlayer.dataset.userSeeked !== "true") {
            const target = Math.max(0, Math.min(seekSeconds, videoPlayer.duration || seekSeconds));
            if (Math.abs(videoPlayer.currentTime - target) > 0.001) videoPlayer.currentTime = target;
        }
        document.getElementById("tvVideoStatus").textContent = `${displayVideoName(videoName)} · ${formatVideoTime(videoPlayer.duration)}`;
        updateVideoControls();
        if (autoplay && videoPlayer.dataset.userPaused !== "true") videoPlayer.play().catch(() => updateVideoControls());
    };
    videoPlayer.onerror = () => {
        const code = videoPlayer.error?.code;
        // Switching events can cancel the previous load; that is not a missing file.
        if (!code || code === 1 || videoPlayer.dataset.videoName !== videoName) return;
        const reason = code === 2 ? "Video download was interrupted. Select the event again to retry."
            : code === 3 ? "The browser could not decode this video."
            : "The video could not be loaded. The source may be unavailable or unsupported by this browser.";
        document.getElementById("tvVideoStatus").textContent = `Video playback failed: ${displayVideoName(videoName)}`;
        videoPlaceholder.textContent = reason;
        videoPlaceholder.style.display = "block";
        videoPlayer.style.display = "none";
        drawSelectedVideoVehicle();
    };
    if (reuseVideo) {
        if (videoPlayer.readyState >= 1) videoPlayer.onloadedmetadata();
    } else {
        videoPlayer.src = `/api/tracksviewer/video/${encodeURIComponent(videoName)}?seekable=true`;
        videoPlayer.load();
    }
    updateVideoControls();
}

function eventTimestamp(event) {
    return recordingTimestamp(event.event_ts);
}

function eventStartTimestamp(event) {
    const option = document.getElementById("tvVideo").selectedOptions[0];
    const origin = option?.dataset.recordingStartMs;
    if (option?.value === event.video && origin !== "" && origin != null && Number.isFinite(Number(origin))) {
        return Number(origin) + Number(event.t_start) * 1000;
    }
    return eventTimestamp(event);
}

function eventMetric(value) {
    return value != null && Number.isFinite(Number(value)) ? Number(value).toFixed(2) : "—";
}

function eventSourceClass(event) {
    if (event.detection_source === "cotracker3") return "event-source-cotracker";
    if (event.detection_source === "box") return "event-source-box";
    return "";
}

function renderEvents() {
    const container = document.getElementById("tvEventsTable");
    const count = document.getElementById("tvEventCount");
    if (count) count.textContent = `${brakingEvents.length} braking event${brakingEvents.length === 1 ? "" : "s"} loaded.`;
    if (!brakingEvents.length) {
        container.innerHTML = '<p class="muted" style="padding:8px">No braking events loaded.</p>';
        return;
    }
    const rows = brakingEvents.map((event, index) => `<tr data-event-index="${index}" class="${index === selectedEventIndex ? "event-row-selected" : ""} ${eventSourceClass(event)}">
        <td><button class="event-open" data-open-event="${index}" title="Open event" aria-label="Open event">▶</button></td>
        <td>${escapeHtml(event.event_ts || "-")}</td><td>${escapeHtml(event.severity)}${event.needs_recalculation ? '<br><small title="Saved map/calibration/geometry changed or is unavailable, or analysis is incomplete. Recalculate braking from Upload.">Recalculate braking</small>' : ''}</td>
        <td>${escapeHtml(displayVideoName(event.video))}</td><td>${escapeHtml(event.track_id)}</td><td>${escapeHtml(event.class)}</td>
        <td>${eventMetric(event.dv)}</td><td>${eventMetric(event.avg_decel)}</td><td>${eventMetric(event.a_min)}</td>
        <td><button class="event-delete" data-delete-event="${index}" title="Delete event" aria-label="Delete event">⌫</button></td>
    </tr>`).join("");
    const heading = (key, label, title = "") => {
        const arrow = eventSortKey === key
            ? (eventSortDirection === "asc" ? "▲" : "▼")
            : "";
        return `<th class="event-sort" title="${title}" data-event-sort="${key}" aria-sort="${eventSortKey === key ? (eventSortDirection === "asc" ? "ascending" : "descending") : "none"}">${label}<span class="sort-arrow">${arrow}</span></th>`;
    };
    container.innerHTML = `<table><thead><tr><th></th>${heading("event_ts", "Event time")}${heading("severity", "Severity", "Uses average deceleration, configured thresholds and entry-speed requirements.")}${heading("video", "Video")}${heading("track_id", "Track")}${heading("class", "Class")}${heading("dv", "Speed loss (m/s)")}${heading("avg_decel", "Avg. decel (m/s²)", "Positive map-speed loss divided by reported braking duration; used for severity.")}${heading("a_min", "Radial decel (m/s²)", "Signed 5th-percentile radial acceleration in the reported braking interval; negative means slowing toward the stop bar. This is not the severity metric.")}<th></th></tr></thead><tbody>${rows}</tbody></table>`;
}

function sortEvents(key) {
    const selected = selectedEventIndex >= 0 ? brakingEvents[selectedEventIndex] : null;
    if (eventSortKey === key) eventSortDirection = eventSortDirection === "asc" ? "desc" : "asc";
    else { eventSortKey = key; eventSortDirection = "asc"; }
    const numericKeys = new Set(["track_id", "dv", "avg_decel", "a_min"]);
    brakingEvents.sort((left, right) => {
        let result;
        if (numericKeys.has(key)) {
            result = Number(left[key] ?? 0) - Number(right[key] ?? 0);
        } else {
            result = String(left[key] ?? "").localeCompare(String(right[key] ?? ""), undefined, {numeric: true, sensitivity: "base"});
        }
        return eventSortDirection === "asc" ? result : -result;
    });
    selectedEventIndex = selected ? brakingEvents.indexOf(selected) : -1;
    renderEvents();
}

async function loadEvents() {
    const version = ++eventsLoadVersion;
    const intersection = document.getElementById("tvIntersectionId").value;
    const approach = document.getElementById("tvApproachId").value;
    const video = document.getElementById("tvVideo").value;
    const message = document.getElementById("tvEventMessage");
    if (!intersection) {
        showMessage(message, "Select an intersection first.", "error"); return;
    }
    try {
        const params = new URLSearchParams({intersection_id: intersection});
        if (approach) params.set("approach_id", approach);
        if (video) params.set("video", video);
        const page = await fetchJson(`/api/tracksviewer/events?${params.toString()}`);
        if (version !== eventsLoadVersion) return;
        brakingEvents = page.events || [];
        selectedEventIndex = -1;
        renderEvents();
        document.getElementById("tvExportEventsButton").disabled = !brakingEvents.length;
        if (!brakingEvents.length && video) {
            const inventory = await fetchJson(`/api/tracksviewer/videos?intersection_id=${encodeURIComponent(intersection)}&approach_id=${encodeURIComponent(approach)}`);
            if (version !== eventsLoadVersion) return;
            const selected = inventory.find(item => item.video === video);
            if (selected && (!Number(selected.mapped_rows) || ["queued", "processing", "failed", "rejected", "cancelled"].includes(selected.status))) {
                showMessage(message, `Braking analysis is not complete for ${displayVideoName(video)}${selected.status ? ` (${selected.status})` : ""}. ${Number(selected.mapped_rows) ? "Mapped trajectories are available, but a completed braking result is not yet available." : "No mapped trajectories are stored yet."}`, "warning");
                return;
            }
        }
        showMessage(
            message,
            `Loaded ${brakingEvents.length} braking event(s)${video ? ` for ${displayVideoName(video)}` : " across all videos"}${page.has_more ? "; narrow the selection to view additional events" : ""}.`,
            page.has_more ? "warning" : "success"
        );
    } catch (error) { if (version === eventsLoadVersion) showMessage(message, error.message, "error"); }
}

async function openEvent(index) {
    const version = ++eventOpenVersion;
    selectedEventSnapshot = null;
    const event = brakingEvents[index];
    if (!event) return;
    selectedEventIndex = index;
    renderEvents();
    const intersectionSelect = document.getElementById("tvIntersectionId");
    const listed = intersectionSelect.value === String(event.intersection_id)
        && document.getElementById("tvApproachId").value === event.approach_id
        && [...document.getElementById("tvVideo").options].some(option => option.value === event.video && option.dataset.approachId === event.approach_id);
    if (intersectionSelect.value !== String(event.intersection_id)) {
        intersectionSelect.value = event.intersection_id;
        await loadApproachesForIntersection();
        if (version !== eventOpenVersion || brakingEvents[selectedEventIndex] !== event) return;
    }
    document.getElementById("tvApproachId").value = event.approach_id;
    if (!listed) await loadVideosForIntersection();
    if (version !== eventOpenVersion || brakingEvents[selectedEventIndex] !== event) return;
    document.getElementById("tvVideo").value = event.video;
    document.getElementById("tvVehicleClass").value = "";
    const origin = document.getElementById("tvVideo").selectedOptions[0]?.dataset.recordingStartMs;
    const startTimestamp = eventStartTimestamp(event);
    const timestamp = eventTimestamp(event) ?? startTimestamp;
    syncWindowEnd();
    const windowStart = recordingTimestamp(document.getElementById("tvStartDatetime").value);
    const windowEnd = recordingTimestamp(document.getElementById("tvEndDatetime").value);
    if (timestamp != null && (windowStart == null || windowEnd == null || timestamp < windowStart || timestamp >= windowEnd)) {
        // Bring the event into view without shrinking the chosen window length.
        document.getElementById("tvStartDatetime").value = toDatetimeInput(timestamp - 5000);
        syncWindowEnd();
    }
    // Buffer/seek the video while the orthophoto and trajectory request run.
    openProcessedVideo(event.video, Number(event.t_start) - 1.5);
    const loaded = await loadTracks();
    if (!loaded || version !== eventOpenVersion || brakingEvents[selectedEventIndex] !== event) return;
    const trajectoryParams = new URLSearchParams({intersection_id:event.intersection_id, approach_id:event.approach_id,
        video:event.video, track_id:String(event.track_id), t_start:String(event.t_start),
        t_end:String(event.t_end), created_at:event.created_at});
    let trajectoryUnavailable = false;
    try {
        const saved = await fetchJson(`/api/tracksviewer/events/trajectory?${trajectoryParams}`);
        if (version !== eventOpenVersion || brakingEvents[selectedEventIndex] !== event) return;
        selectedEventSnapshot = saved.trajectory;
        trajectoryUnavailable = !saved.available;
    } catch (error) {
        if (version !== eventOpenVersion || brakingEvents[selectedEventIndex] !== event) return;
        trajectoryUnavailable = true;
    }
    selectedTrackId = `${event.video}::${event.track_id}`;
    if (timestamp != null && allTimes.length) {
        const target = (startTimestamp ?? timestamp) - 1500;
        currentIdx = allTimes.reduce((best, value, idx) => Math.abs(value - target) < Math.abs(allTimes[best] - target) ? idx : best, 0);
    }
    drawTracks(); updateSelectedTrackPanel(); renderTrackTable();
    const clockOrigin = origin !== "" && origin != null && Number.isFinite(Number(origin)) ? Number(origin) : null;
    openProcessedVideo(event.video, Number(event.t_start) - 1.5, true, () => {
        activeVideoClockOrigin = clockOrigin;
        startPlayback();
    }, selectedTrackId, clockOrigin);
    showMessage(document.getElementById("tvEventMessage"),
        `${displayVideoName(event.video)} · track ${event.track_id} · ${event.severity}${event.needs_recalculation ? ' · Saved inputs changed or analysis pending: review setup and recalculate braking' : ''}${trajectoryUnavailable ? ' · Position history unavailable; recalculate braking to save it' : ' · Saved detection positions shown on video'}`,
        event.needs_recalculation || trajectoryUnavailable ? "warning" : "success");
}

async function deleteEvent(index) {
    const event = brakingEvents[index];
    if (!event || !window.confirm("Delete this braking event from ClickHouse?")) return;
    const events = brakingEvents, version = eventsLoadVersion;
    const params = new URLSearchParams({intersection_id:event.intersection_id, approach_id:event.approach_id, video:event.video,
        track_id:String(event.track_id), t_start:String(event.t_start), t_end:String(event.t_end), created_at:event.created_at});
    try {
        await fetchJson(`/api/tracksviewer/events?${params}`, {method:"DELETE"});
        if (version !== eventsLoadVersion || events !== brakingEvents) return;
        const currentIndex = events.indexOf(event);
        if (currentIndex < 0) return;
        const selected = events[selectedEventIndex];
        events.splice(currentIndex, 1);
        selectedEventIndex = selected === event
            ? Math.min(currentIndex, events.length - 1) : events.indexOf(selected);
        renderEvents();
        document.getElementById("tvExportEventsButton").disabled = !brakingEvents.length;
        showMessage(document.getElementById("tvEventMessage"), "Braking event deleted.", "success");
        if (selected === event && selectedEventIndex >= 0) await openEvent(selectedEventIndex);
    } catch (error) {
        if (version === eventsLoadVersion && events === brakingEvents)
            showMessage(document.getElementById("tvEventMessage"), error.message, "error");
    }
}


if (canvas) {
    canvas.addEventListener("click", (event) => {
        if (!tracksData.length || !allTimes.length) {
            return;
        }

        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;

        const clickX =
            (event.clientX - rect.left) * scaleX;

        const clickY =
            (event.clientY - rect.top) * scaleY;

        const currentT = playbackTimestamp();
        let closestTrack = null;
        let closestDist = Infinity;

        tracksData.forEach((track) => {
            const pointEnd = visiblePointEnd(track.points, currentT);
            if (!pointEnd) return;
            const latest = track.points[pointEnd - 1];

            const pos = trackPointToCanvas(latest);

            if (!pos) return;

            const dist = Math.hypot(
                pos.x - clickX,
                pos.y - clickY
            );

            if (dist < closestDist) {
                closestDist = dist;
                closestTrack = track;
            }
        });

        if (closestTrack && closestDist < 20) {
            selectTrack(closestTrack._key);
        }
    });
}


if (tvTimeline) {
    tvTimeline.addEventListener("input", () => {
        currentIdx = parseInt(tvTimeline.value, 10);
        if (activeVideoClockOrigin != null) {
            videoPlayer.dataset.userSeeked = "true";
            videoPlayer.currentTime = Math.max(0, (allTimes[currentIdx] - activeVideoClockOrigin) / 1000);
        }
        drawTracks();
        updateSelectedTrackPanel();
    });
}


if (tvLoadTracksButton) {
    tvLoadTracksButton.addEventListener(
        "click",
        () => { ++eventOpenVersion; loadTracks(); }
    );
}

if (tvClearButton) {
    tvClearButton.addEventListener(
        "click",
        clearTracks
    );
}

if (tvPlayButton) {
    tvPlayButton.addEventListener(
        "click",
        () => { videoPlayer.dataset.userPaused = "false"; startPlayback(); }
    );
}

if (tvPauseButton) {
    tvPauseButton.addEventListener(
        "click",
        () => { videoPlayer.dataset.userPaused = "true"; stopPlayback(); }
    );
}

if (tvResetButton) {
    tvResetButton.addEventListener(
        "click",
        resetPlayback
    );
}

if (tvExportAllButton) {
    tvExportAllButton.addEventListener(
        "click",
        exportAllTracks
    );
}

if (tvExportSelectedButton) {
    tvExportSelectedButton.addEventListener(
        "click",
        exportSelectedTrack
    );
}

document.getElementById("tvTrackTable")?.addEventListener("click", (event) => {
    const row = event.target.closest("tr[data-track-key]");
    if (row) selectTrack(row.dataset.trackKey);
});

document.getElementById("tvVideo")?.addEventListener("change", (event) => {
    ++eventOpenVersion; ++eventsLoadVersion; ++videosLoadVersion;
    selectedEventIndex = -1;
    clearTracks();
    renderEvents();
    if (event.target.value) {
        selectVideoApproach();
        selectVideoWindow();
        openProcessedVideo(event.target.value);
    } else if (videoPlayer) {
        stopPlayback();
        activeVideoClockOrigin = null;
        videoPlayer.pause();
        videoPlayer.dataset.videoName = "";
        videoPlayer.removeAttribute("src");
        videoPlayer.load();
        videoPlayer.style.display = "none";
        videoPlaceholder.style.display = "block";
        document.getElementById("tvVideoStatus").textContent = "All videos selected for events";
    }
});

videoPlayButton?.addEventListener("click", () => {
    videoPlayer.dataset.userPaused = "false";
    videoPlayer.play().catch(() => updateVideoControls());
});
videoPauseButton?.addEventListener("click", () => {
    videoPlayer.dataset.userPaused = "true";
    videoPlayer.pause();
});
videoTimeline?.addEventListener("input", () => {
    if (Number.isFinite(videoPlayer.duration) && videoPlayer.duration > 0) {
        videoPlayer.dataset.userSeeked = "true";
        videoPlayer.currentTime = (Number(videoTimeline.value) / 1000) * videoPlayer.duration;
    }
});
videoPlayer?.addEventListener("timeupdate", () => {updateVideoControls(); syncMapToVideo();});
for (const name of ["loadedmetadata", "durationchange", "emptied", "error", "ended"]) {
    videoPlayer?.addEventListener(name, () => {
        updateVideoControls();
        if ((name === "error" || name === "ended") && activeVideoClockOrigin != null) stopPlayback();
    });
}
for (const name of ["loadeddata", "seeked", "seeking", "emptied", "error", "pause"]) {
    videoPlayer?.addEventListener(name, () => drawSelectedVideoVehicle());
}
if (videoHighlight && typeof ResizeObserver !== "undefined") new ResizeObserver(() => drawSelectedVideoVehicle()).observe(videoHighlight.parentElement);
if (videoPlayer?.requestVideoFrameCallback) {
    const highlightFrame = (_, metadata) => {
        drawSelectedVideoVehicle(metadata.mediaTime);
        videoPlayer.requestVideoFrameCallback(highlightFrame);
    };
    videoPlayer.requestVideoFrameCallback(highlightFrame);
}

videoPlayer?.addEventListener("play", () => {
    updateVideoControls();
    if (activeVideoClockOrigin != null && !playing) {syncMapToVideo(); startPlayback();}
});
videoPlayer?.addEventListener("pause", () => {
    updateVideoControls();
    if (activeVideoClockOrigin != null && playing) stopPlayback();
});

document.getElementById("tvLoadEventsButton")?.addEventListener("click", loadEvents);
document.getElementById("tvExportEventsButton")?.addEventListener("click", () => {
    const intersection = document.getElementById("tvIntersectionId").value;
    const approach = document.getElementById("tvApproachId").value;
    const video = document.getElementById("tvVideo").value;
    const params = new URLSearchParams({intersection_id: intersection});
    if (approach) params.set("approach_id", approach);
    if (video) params.set("video", video);
    window.location.href = `/api/tracksviewer/events/export?${params.toString()}`;
});
document.getElementById("tvEventsTable")?.addEventListener("click", (event) => {
    const sortHeader = event.target.closest("th[data-event-sort]");
    if (sortHeader) { sortEvents(sortHeader.dataset.eventSort); return; }
    const button = event.target.closest("button[data-delete-event]");
    if (button) { event.stopPropagation(); deleteEvent(Number(button.dataset.deleteEvent)); }
    const openButton = event.target.closest("button[data-open-event]");
    if (openButton) { event.stopPropagation(); openEvent(Number(openButton.dataset.openEvent)); }
    const row = event.target.closest("tr[data-event-index]");
    if (row && !button && !openButton) { openEvent(Number(row.dataset.eventIndex)); }
});
document.addEventListener("keydown", (event) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (event.key === "ArrowLeft" && selectedEventIndex > 0) { event.preventDefault(); openEvent(selectedEventIndex - 1); }
    if (event.key === "ArrowRight" && selectedEventIndex < brakingEvents.length - 1) { event.preventDefault(); openEvent(selectedEventIndex + 1); }
    if (event.shiftKey && event.key.toLowerCase() === "d" && selectedEventIndex >= 0) { event.preventDefault(); deleteEvent(selectedEventIndex); }
});

document.getElementById("tvStartDatetime").value = "";


loadIntersections();
document.getElementById("tvShowGeometry").addEventListener("change", drawTracks);
function displayVideoName(video) {
    return String(video || "").replace(/^[0-9a-fA-F]{16}__/, "");
}


async function desktopAction(action) {
    const intersection = document.getElementById('tvIntersectionId').value;
    const approach = document.getElementById('tvApproachId').value;
    const video = document.getElementById('tvVideo').value;
    const message = document.getElementById('tvDesktopMessage');
    if (!intersection || !approach) return showMessage(message,'Select an intersection and approach.','error');
    const params = new URLSearchParams({intersection_id:intersection,approach_id:approach});
    if (video) params.set('video',video);
    try {
        if (action === 'geometry') {
            const result = await fetchJson(`/api/geometry/sync-desktop?${params}`,{method:'POST'});
            showMessage(message,`Saved geometry ${result.status === 'unchanged' ? 'already matches' : 'published in'} desktop format.`,'success');
        } else {
            if (action === 'video' && !video) return showMessage(message,'Select a video to download.','error');
            showMessage(message,action === 'video' ? 'Downloading the video with its desktop filename.' : 'Preparing the desktop data archive. Videos are downloaded separately.','info');
            const response = await fetch(`/api/desktop/${action === 'video' ? 'video' : 'export'}?${params}`);
            if (!response.ok) {const error = await response.json();throw new Error(error.detail || 'Download failed');}
            const blob = await response.blob(), url = URL.createObjectURL(blob), link = document.createElement('a');
            link.href = url;link.download = response.headers.get('Content-Disposition')?.match(/filename="([^"]+)"/)?.[1] || 'desktop-download';
            link.click();setTimeout(()=>URL.revokeObjectURL(url),60000);
            showMessage(message,action === 'video' ? 'Video downloaded with its desktop filename. Put it in the extracted videos folder.' : 'Download prepared. Extract the archive, then follow its README.','success');
        }
    } catch(error) {showMessage(message,error.message,'error');}
}
document.getElementById('tvDesktopExportButton')?.addEventListener('click',()=>desktopAction('export'));
document.getElementById('tvDesktopVideoButton')?.addEventListener('click',()=>desktopAction('video'));
document.getElementById('tvDesktopGeometryButton')?.addEventListener('click',()=>desktopAction('geometry'));
