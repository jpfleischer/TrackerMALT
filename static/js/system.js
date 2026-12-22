/* System Monitor status, unavailable values and refresh recovery. */
const refreshSystemButton = document.getElementById("refreshSystemButton");

function setText(id, value) {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
}

function formatNumber(value) {
    return value != null && Number.isFinite(Number(value)) ? Number(value).toLocaleString() : "—";
}

function formatBytes(value) {
    if (value == null || !Number.isFinite(Number(value)) || Number(value) < 0) return "—";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let amount = Number(value), unit = 0;
    while (amount >= 1024 && unit < units.length - 1) { amount /= 1024; unit++; }
    return `${amount.toFixed(unit > 1 ? 1 : 0)} ${units[unit]}`;
}

function formatDuration(seconds) {
    if (seconds == null || !Number.isFinite(Number(seconds))) return "—";
    const value = Math.max(0, Number(seconds));
    const days = Math.floor(value / 86400), hours = Math.floor(value % 86400 / 3600), minutes = Math.floor(value % 3600 / 60);
    if (days) return `${days}d ${hours}h`;
    if (hours) return `${hours}h ${minutes}m`;
    return minutes ? `${minutes}m` : "<1m";
}

function statusLabel(status) {
    const good = status === "available" || status === "connected";
    return `<span class="status ${good ? "status-done" : "status-failed"}">${good ? "Available" : "Unavailable"}</span>`;
}

function renderStatus(data) {
    const services = data.services || {}, api = services.api || {}, rabbit = services.rabbitmq || {};
    const database = services.clickhouse || {}, worker = services.worker || {};
    const queues = data.queues || {}, input = queues.input || {}, logs = queues.logs || {};
    const storage = data.storage || {}, jobs = data.jobs || {}, setup = data.configuration || {};
    const databaseAvailable = database.status === "connected", queueAvailable = rabbit.status === "connected";
    const jobsAvailable = jobs.total != null;
    const activeJobs = Array.isArray(worker.active_jobs) ? worker.active_jobs : [];
    const serviceRows = [["api", "Website", api], ["rabbit", "Video queue", rabbit], ["clickhouse", "Tracking database", database], ["tracker", "Video workers", worker]];
    document.getElementById("monitorMain").classList.toggle("monitor-stale", false);
    serviceRows.forEach(([id, , service]) => { document.getElementById(`${id}Status`).innerHTML = statusLabel(service.status); });

    setText("queueSummary", queueAvailable ? `${formatNumber(input.messages)} waiting` : "—");
    setText("inputQueueMessages", queueAvailable ? formatNumber(input.messages) : "—");
    setText("workerConsumers", queueAvailable ? formatNumber(input.consumers) : "—");
    setText("storageFree", formatBytes(storage.free_bytes));

    setText("apiDetails", api.status === "available" ? "Responding" : "Status unavailable");
    setText("rabbitDetails", queueAvailable ? `${formatNumber(input.messages)} waiting` : "Connection unavailable");
    setText("clickhouseDetails", databaseAvailable ? `Responding · ${formatNumber(database.response_ms)} ms` : "Connection unavailable");
    setText("trackerDetails", worker.status === "connected" ? `${formatNumber(worker.consumers)} connected · ${formatNumber(activeJobs.length)} active jobs` + activeJobs.map(job => ` · ${job.worker_id || "Worker"}: ${job.filename || "Video"}${job.status === "cancelling" ? " (stopping)" : ""}`).join("") : "No workers connected");
    for (const [id, value] of [["trajectoryRows",database.trajectory_rows],["processedVideos",database.videos],["intersectionCount",database.intersections]]) {
        setText(id, databaseAvailable ? formatNumber(value) : "—");
    }
    setText("latestObservation", databaseAvailable ? database.latest_timestamp || "No observations yet" : "Unavailable");
    for (const [id,key] of [["registeredIntersections","registered_intersections"],["calibratedIntersections","calibrated_intersections"],["geometryIntersections","geometry_intersections"]]) {
        setText(id, setup.status === "unavailable" ? "—" : formatNumber(setup[key]));
    }
    setText("sessionJobs", jobsAvailable ? formatNumber(jobs.total) : "—");
    setText("sessionJobDetails", jobsAvailable
        ? `${formatNumber(jobs.queued || 0)} queued, ${formatNumber(jobs.processing || 0)} processing, ` +
          `${formatNumber(jobs.cancelling || 0)} stopping, ${formatNumber(jobs.done || 0)} done, ` +
          `${formatNumber(jobs.failed || 0)} failed, ${formatNumber(jobs.rejected || 0)} rejected, ` +
          `${formatNumber(jobs.cancelled || 0)} cancelled`
        : "Job counts unavailable");

    setText("inputQueueName", input.name || "Unavailable");
    setText("logQueueName", logs.name || "Unavailable");
    setText("clickhouseTarget", database.host ? `${database.host}:${database.port} / ${database.database}` : "Unavailable");
    setText("storageUsage", storage.total_bytes != null ? `${formatBytes(storage.used_bytes)} used of ${formatBytes(storage.total_bytes)} (${storage.used_percent ?? "—"}% used; ${formatBytes(storage.free_bytes)} free)` : "Unavailable");
    setText("apiUptime", formatDuration(data.api_uptime_seconds));
    setText("statusResponseTime", data.response_ms != null ? `${formatNumber(data.response_ms)} ms` : "—");
    for (const [id,key] of [["uploadedFiles","uploaded_files"],["resultFiles","result_files"],["orthophotoFiles","orthophoto_files"]]) setText(id,formatNumber(storage[key]));
    const checked = data.checked_at ? new Date(data.checked_at) : null;
    setText("lastChecked", checked && Number.isFinite(checked.getTime()) ? `Updated ${checked.toLocaleString()}` : "Updated just now");
}

async function checkSystem() {
    if (!refreshSystemButton || refreshSystemButton.disabled) return;
    refreshSystemButton.disabled = true;
    refreshSystemButton.textContent = "Refreshing…";
    try {
        renderStatus(await fetchJson("/api/system/status", {cache:"no-store"}));
    } catch (error) {
        document.getElementById("monitorMain").classList.toggle("monitor-stale", true);
    } finally {
        refreshSystemButton.disabled = false;
        refreshSystemButton.textContent = "Refresh";
    }
}

if (refreshSystemButton) refreshSystemButton.addEventListener("click", checkSystem);
checkSystem();
window.setInterval(() => { if (!document.hidden) checkSystem(); }, 30000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) checkSystem(); });
