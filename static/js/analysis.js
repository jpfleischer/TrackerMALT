/* static/js/analysis.js */

const uploadForm = document.getElementById("uploadForm");
const intersectionInput = document.getElementById("intersectionId");
const approachInput = document.getElementById("approachId");
const calibrationInput = document.getElementById("calibrationTag");
let readinessVersion = 0, profileLoadVersion = 0, jobsLoadVersion = 0;
let registeredViews = [];
const videoInput = document.getElementById("videoFile");
const uploadButton = document.getElementById("uploadButton");
const readinessContainer = document.getElementById("analysisReadiness");
let intersectionReady = false;
let jobsRefreshTimer = null;
let batch = [], uploading = false;

function updateSubmitState() {
    uploadButton.disabled = uploading || !intersectionReady || !batch.some(entry => !entry.done);
}

function readinessBadge(label, ready, optional = false) {
    const state = ready ? "ready" : (optional ? "" : "missing");
    const symbol = ready ? "✓" : (optional ? "Optional" : "Missing");
    return `<span class="readiness-item ${state}">${label}: ${symbol}</span>`;
}

async function checkIntersectionReadiness() {
    const version = ++readinessVersion;
    const intersectionId = intersectionInput.value.trim();
    intersectionReady = false;
    updateSubmitState();
    if (!intersectionId || !approachInput.value) {
        readinessContainer.innerHTML = "";
        readinessContainer.className = "analysis-status";
        return false;
    }
    readinessContainer.textContent = "Checking intersection setup...";
    readinessContainer.className = "analysis-status";
    try {
        const data = await fetchJson(
            `/api/analysis/readiness/${encodeURIComponent(intersectionId)}?approach_id=${encodeURIComponent(approachInput.value)}&calibration_tag=${encodeURIComponent(calibrationInput.value)}&video=${encodeURIComponent(videoInput.files?.[0]?.name || "")}`
        );
        if (version !== readinessVersion) return false;
        intersectionReady = Boolean(data.ready);
        readinessContainer.innerHTML = `<div class="readiness-row">
            ${readinessBadge("Registered", data.registered)}
            ${readinessBadge("Orthophoto", data.orthophoto)}
            ${readinessBadge("Calibration", data.calibration)}
            ${readinessBadge("Geometry", data.geometry, !data.geometry_required)}
        </div>`;
        if (!data.ready) {
            readinessContainer.innerHTML +=
                `<p class="muted">${escapeHtml(data.calibration_issue || data.geometry_issue || 'Complete the missing setup before submitting video.')}</p>`;
        }
    } catch (error) {
        if (version !== readinessVersion) return false;
        readinessContainer.textContent = error.message;
        readinessContainer.classList.add("error");
    }
    updateSubmitState();
    return intersectionReady;
}

async function loadCalibrationProfiles() {
    const version = ++profileLoadVersion;
    ++readinessVersion;
    intersectionReady = false;
    updateSubmitState();
    calibrationInput.innerHTML = '<option value="">Automatic for known recordings</option>';
    if (!intersectionInput.value || !approachInput.value) return checkIntersectionReadiness();
    const approach = approachInput.value;
    try {
        const data = await fetchJson(`/api/calibration/records/${encodeURIComponent(intersectionInput.value)}`);
        if (version !== profileLoadVersion) return;
        const profiles = [...new Set(data.records.filter(record => record.approach_id === approach).map(record => record.tag))];
        calibrationInput.innerHTML += profiles.map(tag => `<option value="${escapeHtml(tag)}">${escapeHtml(tag)}</option>`).join('');
        await checkIntersectionReadiness();
    } catch (error) {
        if (version !== profileLoadVersion) return;
        showMessage(readinessContainer, error.message, "error");
    }
}

async function loadIntersectionOptions() {
    try {
        const intersections = await fetchJson("/api/intersections");
        registeredViews = intersections;
        const namedIntersections = [...new Map(intersections.map(item => [String(item.intersection_id), item])).values()];
        intersectionInput.innerHTML = '<option value="">Select an intersection</option>' +
            namedIntersections.map((item) =>
                `<option value="${escapeHtml(item.intersection_id)}">Intersection ${escapeHtml(item.intersection_id)}${item.name ? ` · ${escapeHtml(item.name)}` : ""}</option>`
            ).join("");
        const requested = new URLSearchParams(window.location.search);
        if (namedIntersections.some(item => String(item.intersection_id) === requested.get("intersection_id"))) {
            intersectionInput.value = requested.get("intersection_id");
            const approach = requested.get("approach_id");
            updateApproaches(approach);
        }
    } catch (error) {
        showMessage(readinessContainer, error.message, "error");
    }
}

function updateApproaches(requested = null) {
    const previous = typeof requested === "string" ? requested : approachInput.value;
    const approaches = [...new Set(registeredViews.filter(item => String(item.intersection_id) === intersectionInput.value.trim()).map(item => item.approach_id))];
    approachInput.innerHTML = '<option value="">Select camera / approach</option>' + approaches.map(id => `<option value="${escapeHtml(id)}">${escapeHtml(id)}</option>`).join('');
    if (approaches.includes(previous)) approachInput.value = previous;
    else if (approaches.length === 1) approachInput.value = approaches[0];
    loadCalibrationProfiles();
}
intersectionInput.addEventListener("change", updateApproaches);
approachInput.addEventListener("change", loadCalibrationProfiles);
calibrationInput.addEventListener("change", checkIntersectionReadiness);
videoInput.addEventListener("change", checkIntersectionReadiness);
updateSubmitState();
loadIntersectionOptions();

async function sendVideoChunk(form, onProgress) {
    return new Promise((resolve, reject) => {
        const request = new XMLHttpRequest();
        request.open("POST", "/upload/chunk");
        request.timeout = 300000;
        request.upload.onprogress = e => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
        request.onload = () => {
            let data;
            try { data = JSON.parse(request.responseText); }
            catch { reject(new Error(`Upload returned HTTP ${request.status}. Refresh your sign-in and retry.`)); return; }
            if (request.status !== 200) { reject(new Error(data.detail || `Upload failed (HTTP ${request.status})`)); return; }
            resolve(data);
        };
        request.onerror = () => reject(new Error("Connection interrupted while uploading a video chunk."));
        request.ontimeout = () => reject(new Error("The upload request timed out."));
        request.send(form);
    });
}
// Reveal invalid thresholds before the browser focuses their input.
const brakingSettings = document.getElementById("brakingSettings");
brakingSettings.addEventListener("invalid", () => { brakingSettings.open = true; }, true);
let brakingDefaults = {accel_g: 0.225, speed_drop: 0.6};
function renderBrakingUnits() {
    const input = document.getElementById("brakingAccel");
    const accel = Number(input.value);
    document.getElementById("brakingAccelUnits").textContent = input.value && Number.isFinite(accel) && accel > 0
        ? `≈ ${(accel * 9.80665).toFixed(2)} m/s²` : "";
}
document.getElementById("brakingAccel").addEventListener("input", renderBrakingUnits);
renderBrakingUnits();
function selectedBrakingSettings() {
    const accel = document.getElementById("brakingAccel"), drop = document.getElementById("brakingDrop");
    if (!accel.reportValidity() || !drop.reportValidity()) throw new Error("Enter valid braking thresholds.");
    return {accel_g: Number(accel.value), speed_drop: Number(drop.value)};
}
function renderBatch() {
    document.getElementById("batchFiles").innerHTML = batch.map((entry, index) =>
        `<p><strong>${escapeHtml(entry.file.name)}</strong> · ${escapeHtml(entry.status)}
        ${!uploading && !entry.done ? `<button type="button" class="button-secondary button-small" data-remove-file="${index}">Remove</button>` : ""}</p>`).join("");
    uploadButton.disabled = uploading || !intersectionReady || !batch.some(entry => !entry.done);
}
videoInput.addEventListener("change", () => {
    batch = Array.from(videoInput.files, file => ({file, id: crypto.randomUUID(), status: "Ready", done: false}));
    renderBatch();
});
document.getElementById("batchFiles").addEventListener("click", event => {
    const button = event.target.closest("[data-remove-file]");
    if (button && !uploading) { batch.splice(Number(button.dataset.removeFile), 1); renderBatch(); }
});
document.getElementById("resetBrakingSettings").onclick = () => {
    document.getElementById("brakingAccel").value = brakingDefaults.accel_g;
    document.getElementById("brakingDrop").value = brakingDefaults.speed_drop;
    renderBrakingUnits();
};
fetchJson("/api/braking/settings").then(settings => {
    brakingDefaults = settings;
    document.getElementById("resetBrakingSettings").click();
}).catch(error => showMessage(document.getElementById("uploadMessage"), error.message, "error"));

if (uploadForm) uploadForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (uploading || !batch.some(entry => !entry.done) || !(await checkIntersectionReadiness())) return;
    const settings = selectedBrakingSettings();
    const intersection = intersectionInput.value.trim(), approach = approachInput.value, calibration = calibrationInput.value;
    const message = document.getElementById("uploadMessage");
    uploading = true;
    const inputs = [intersectionInput, approachInput, calibrationInput, videoInput, document.getElementById("brakingAccel"), document.getElementById("brakingDrop"), document.getElementById("resetBrakingSettings")];
    inputs.forEach(input => input.disabled = true);
    uploadButton.textContent = "Uploading…";
    renderBatch();
    try {
        for (const entry of batch.filter(item => !item.done)) {
            const file = entry.file, chunkSize = 8 * 1024 * 1024;
            // Retrying retains the upload identity and destination for idempotent finalization.
            if (!entry.selection) entry.selection = {intersection_id: intersection, approach_id: approach, calibration_tag: calibration, ...settings};
            let result;
            try {
                if (!file.size) throw new Error("File is empty");
                for (let offset = 0; offset < file.size; offset += chunkSize) {
                    const chunk = file.slice(offset, offset + chunkSize);
                    const form = new FormData();
                    form.append("file", chunk, file.name);
                    for (const [key, value] of Object.entries({upload_id:entry.id, offset, total:file.size, filename:file.name, ...entry.selection})) form.append(key, value);
                    for (let attempt = 0; ; attempt++) {
                        try {
                            result = await sendVideoChunk(form, fraction => {
                                entry.status = `Uploading ${Math.floor((offset + chunk.size * fraction) / file.size * 100)}% · Intersection ${entry.selection.intersection_id} / ${entry.selection.approach_id}`;
                                renderBatch();
                            });
                            break;
                        } catch (error) {
                            if (attempt >= 2) throw error;
                            entry.status = "Connection interrupted; retrying…"; renderBatch();
                            await new Promise(resolve => setTimeout(resolve, 1000 * (attempt + 1)));
                        }
                    }
                }
                if (!result || !result.complete) throw new Error("Upload not confirmed; check Processing Jobs.");
                entry.done = true;
                entry.status = `Queued · Intersection ${entry.selection.intersection_id} / ${entry.selection.approach_id}`;
                loadJobs();
            } catch (error) { entry.status = `Failed: ${error.message}`; }
            renderBatch();
        }
        const failures = batch.filter(entry => !entry.done).length;
        showMessage(message, failures ? `${failures} file(s) failed. Retry remaining files with their original intersection, approach, and settings; successful files will be skipped.` : "All selected videos queued.", failures ? "error" : "success");
    } finally {
        uploading = false;
        inputs.forEach(input => input.disabled = false);
        uploadButton.textContent = batch.some(entry => !entry.done) ? "Retry remaining files" : "Upload selected videos";
        renderBatch();
    }
});
function jobControls(jobId, job) {
    const encodedId = escapeHtml(jobId);
    const controls = [];
    if (job.status === "done") {
        controls.push(`<button class="button-secondary button-small" type="button" data-job-action="recalculate" data-job-id="${encodedId}">Recalculate braking</button>`);
        controls.push(`<button class="button-secondary button-small" type="button" data-job-action="retrack" data-job-id="${encodedId}">Reprocess tracking</button>`);
    }
    if (["queued", "processing"].includes(job.status)) {
        controls.push(`<button class="button-danger button-small" type="button"
            data-job-action="cancel" data-job-id="${encodedId}">Stop</button>`);
    }
    if (["failed", "rejected", "cancelled"].includes(job.status)) {
        controls.push(`<button class="button-secondary button-small" type="button"
            data-job-action="retry" data-job-id="${encodedId}">Retry</button>`);
    }
    if (["done", "failed", "rejected", "cancelled"].includes(job.status)) {
        controls.push(`<button class="button-danger button-small" type="button"
            data-job-action="remove" data-job-id="${encodedId}">Remove</button>`);
    }
    if (job.status === "cancelling") {
        controls.push('<span class="muted">Stopping safely…</span>');
    }
    return controls.join(" ");
}

function jobProgress(job) {
    if (!["processing", "cancelling"].includes(job.status)) return "";
    const progress = job.progress;
    if (progress?.stage === "tracking" && Number.isSafeInteger(progress.frames) && progress.frames >= 0) {
        const frames = progress.frames;
        const total = progress.total_frames;
        const prefix = progress.lower_bound ? "At least " : "";
        if (Number.isSafeInteger(total) && total > 0 && frames <= total) {
            const percent = (100 * frames / total).toFixed(1);
            return `<div class="job-progress"><progress aria-label="Tracking progress" value="${frames}" max="${total}"></progress>
                <small>${prefix}${frames.toLocaleString()} / ${progress.total_estimated ? "~" : ""}${total.toLocaleString()} frames · ${percent}%</small></div>`;
        }
        return `<div class="job-progress"><progress aria-label="Tracking progress"></progress><small>${prefix}${frames.toLocaleString()} frames processed</small></div>`;
    }
    const encodingLabel = progress?.stage === "encoding" && job.message === "Tracking vehicles" ? "<small>Encoding tracked video</small>" : "";
    return `<div class="job-progress"><progress aria-label="Current processing stage"></progress>${encodingLabel}</div>`;
}

async function loadJobs() {
    const version = ++jobsLoadVersion;
    const container = document.getElementById("jobsTable");
    if (!container) return;
    try {
        const jobs = await fetchJson("/jobs");
        if (version !== jobsLoadVersion) return;
        if (!jobs.length) {
            container.innerHTML = '<p class="muted">No videos have been submitted yet.</p>';
            return;
        }
        const groups = [
            {title: "Currently processing", jobs: []},
            {title: "In queue", jobs: []},
            {title: "Done", jobs: []},
            {title: "Other jobs", jobs: []}
        ];
        for (const entry of jobs) {
            const status = entry[1].status;
            const index = ["processing", "cancelling"].includes(status) ? 0 : status === "queued" ? 1 : status === "done" ? 2 : 3;
            groups[index].jobs.push(entry);
        }
        groups[2].jobs.sort((a, b) => {
            const left = Date.parse(a[1].completed_at);
            const right = Date.parse(b[1].completed_at);
            return (Number.isFinite(right) ? right : -Infinity) - (Number.isFinite(left) ? left : -Infinity);
        });
        container.innerHTML = groups.map((group, index) => {
            if (index === 3 && !group.jobs.length) return "";
            const heading = `<h3>${group.title} (${group.jobs.length})</h3>`;
            if (!group.jobs.length) return `<section class="job-section">${heading}<p class="muted">No videos.</p></section>`;
            const rows = group.jobs.map(([jobId, job]) => `<tr>
            <td class="job-id" title="${escapeHtml(jobId)}">${escapeHtml(jobId.slice(0, 8))}</td>
            <td>${escapeHtml(job.filename)}</td>
            <td>${job.reported_start_time ? escapeHtml(job.reported_start_time).replace(" ", "<br>") : "—"}</td>
            <td>${escapeHtml(job.intersection_id || "-")}</td>
            <td>${escapeHtml(job.approach_id || "Unassigned")}<br><small>${escapeHtml(job.calibration?.selected_tag || job.calibration?.tag || "Automatic calibration")}</small></td>
            <td>${statusBadge(job.status)}</td>
            <td>${escapeHtml(job.message || "")}${jobProgress(job)}<br><small>${job.braking_settings ? `${job.braking_settings.accel_g} g · ${job.braking_settings.speed_drop} m/s minimum drop` : "Legacy thresholds not recorded"}</small></td>
            <td class="job-controls">${jobControls(jobId, job)}</td>
        </tr>`).join("");
            return `<section class="job-section">${heading}<div class="table-wrapper"><table>
                <thead><tr><th>Job</th><th>Video</th><th title="Time printed on the first frame of the video">Video start</th><th>Intersection</th><th>Approach ID</th><th>Status</th><th>Message</th><th>Controls</th></tr></thead>
                <tbody>${rows}</tbody>
            </table></div></section>`;
        }).join("");
    } catch (error) {
        if (version !== jobsLoadVersion) return;
        container.innerHTML = `<p class="message error">${escapeHtml(error.message)}</p>`;
    }
}

document.getElementById("refreshJobsButton").addEventListener("click", loadJobs);

document.addEventListener("click", async (event) => {
    const button = event.target.closest("button[data-job-action]");
    if (!button) return;
    const action = button.dataset.jobAction;
    const jobId = button.dataset.jobId;
    const prompts = {
        recalculate: "Recalculate this video's braking events using the thresholds currently shown above? This replaces its existing events using saved observations and the current calibration and geometry, without running video tracking again.",
        retrack: "Reprocess this video using the current tracking models and braking thresholds? This replaces its stored trajectory observations and braking events.",
        cancel: "Stop this job? Active processing will stop safely between video frames.",
        retry: "Retry this job using the existing uploaded video?",
        remove: "Remove this job from history? The uploaded video will be kept."
    };
    if (!window.confirm(prompts[action])) return;
    button.disabled = true;
    const message = document.getElementById("jobActionMessage");
    try {
        const method = action === "remove" ? "DELETE" : "POST";
        const suffix = action === "remove" ? "" : action === "retrack" ? "/recalculate" : `/${action}`;
        let body;
        if (action === "recalculate" || action === "retrack") {
            body = new FormData();
            if (action === "retrack") body.append("full_tracking", "true");
            for (const [key, value] of Object.entries(selectedBrakingSettings())) body.append(key, value);
        }
        await fetchJson(`/jobs/${encodeURIComponent(jobId)}${suffix}`, {method, body});
        showMessage(message, `Job ${action} request completed.`, "success");
        await loadJobs();
    } catch (error) {
        showMessage(message, error.message, "error");
        button.disabled = false;
    }
});

loadJobs();
jobsRefreshTimer = window.setInterval(loadJobs, 5000);
