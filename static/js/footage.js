const DAY_MS = 86400000;
let footageInventory = {videos: [], unplaced: []};
let selectedFootageDay = null;

function videoClockMs(value) {
    if (!value) return null;
    const text = String(value).replace(" ", "T");
    const parsed = Date.parse(/(?:Z|[+-]\d{2}:?\d{2})$/i.test(text) ? text : `${text}Z`);
    return Number.isFinite(parsed) ? parsed : null;
}

function splitVideoByDay(video) {
    const start = videoClockMs(video.start);
    const end = videoClockMs(video.end);
    if (start === null || end === null || end <= start) return [];
    const segments = [];
    for (let cursor = start; cursor < end;) {
        const dayStart = Math.floor(cursor / DAY_MS) * DAY_MS;
        const stop = Math.min(end, dayStart + DAY_MS);
        segments.push({day: new Date(dayStart).toISOString().slice(0, 10),
            start: cursor - dayStart, end: stop - dayStart, video});
        cursor = stop;
    }
    return segments;
}

function mergeCoverage(segments) {
    const merged = [];
    for (const segment of [...segments].sort((a, b) => a.start - b.start || a.end - b.end)) {
        const last = merged[merged.length - 1];
        if (last && segment.start <= last.end) last.end = Math.max(last.end, segment.end);
        else merged.push({start: segment.start, end: segment.end});
    }
    return merged;
}

function clockLabel(ms) {
    const hours = Math.floor(ms / 3600000) % 24;
    const minutes = Math.floor(ms / 60000) % 60;
    const hour12 = hours % 12 || 12;
    const period = hours < 12 ? "AM" : "PM";
    return `${hour12}:${String(minutes).padStart(2, "0")} ${period}${ms === DAY_MS ? " (next day)" : ""}`;
}

function durationLabel(seconds) {
    const minutes = Math.floor(seconds / 60);
    if (seconds > 0 && minutes === 0) return "<1 min";
    if (minutes < 60) return `${minutes} min`;
    return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")} min`;
}

function allDaySegments(videos) {
    const days = new Map();
    for (const video of videos) for (const segment of splitVideoByDay(video)) {
        if (!days.has(segment.day)) days.set(segment.day, []);
        days.get(segment.day).push(segment);
    }
    return days;
}

function renderDayDetails(day, segments) {
    document.getElementById("footageDetailsTitle").textContent = `Videos on ${day}`;
    const container = document.getElementById("footageDetails");
    if (!segments.length) {
        container.innerHTML = '<p class="footage-empty">No retained footage for this day.</p>';
        return;
    }
    const rows = [...segments].sort((a, b) => a.start - b.start || a.video.filename.localeCompare(b.video.filename))
        .map(segment => `<tr><td>${escapeHtml(clockLabel(segment.start))}–${escapeHtml(clockLabel(segment.end))}</td>
            <td title="Clock: ${escapeHtml(segment.video.clock_basis || "unknown")}">${escapeHtml(segment.video.filename)}</td>
            <td>${escapeHtml(segment.video.intersection_id || "—")}</td>
            <td>${escapeHtml(segment.video.approach_id || "—")}</td>
            <td title="${escapeHtml(segment.video.duration_basis || "")}">${escapeHtml(durationLabel(segment.video.duration_seconds))}</td>
            <td>${statusBadge(segment.video.status)}</td></tr>`).join("");
    container.innerHTML = `<table><thead><tr><th>On this day</th><th>Video</th><th>Intersection</th><th>Approach</th><th>File duration</th><th>Job</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function renderUnplaced(rows) {
    const section = document.getElementById("footageUnplacedSection");
    section.hidden = !rows.length;
    if (!rows.length) return;
    const body = rows.map(row => `<tr><td>${escapeHtml(row.filename)}</td><td>${escapeHtml(row.intersection_id || "—")}</td>
        <td>${statusBadge(row.status)}</td><td>${escapeHtml(row.reason)}</td></tr>`).join("");
    document.getElementById("footageUnplaced").innerHTML = `<table><thead><tr><th>Video</th><th>Intersection</th><th>Job</th><th>Reason</th></tr></thead><tbody>${body}</tbody></table>`;
}

function renderFootage() {
    const intersection = document.getElementById("footageIntersection").value;
    const videos = footageInventory.videos.filter(video => !intersection || video.intersection_id === intersection);
    const unplaced = footageInventory.unplaced.filter(video => !intersection || video.intersection_id === intersection);
    const days = allDaySegments(videos);
    const observedDays = [...days.keys()].sort();
    const chart = document.getElementById("footageChart");
    const totalCovered = observedDays.reduce((sum, day) => sum + mergeCoverage(days.get(day))
        .reduce((daySum, span) => daySum + (span.end - span.start), 0), 0);
    document.getElementById("footageVideoCount").textContent = String(videos.length);
    const archiveCount = videos.filter(video => video.status === "archive").length;
    document.getElementById("footageSourceSummary").textContent =
        `${archiveCount} archive-only clip${archiveCount === 1 ? "" : "s"} and ${videos.length - archiveCount} processing-job upload${videos.length - archiveCount === 1 ? "" : "s"} are shown.`;
    document.getElementById("footageDayCount").textContent = String(observedDays.length);
    document.getElementById("footageCoveredTime").textContent = durationLabel(totalCovered / 1000);
    document.getElementById("footageUnplacedCount").textContent = String(unplaced.length);
    renderUnplaced(unplaced);
    if (!observedDays.length) {
        selectedFootageDay = null;
        chart.innerHTML = '<p class="footage-empty">No dated footage is available for this selection.</p>';
        document.getElementById("footageDetailsTitle").textContent = "Videos for selected day";
        document.getElementById("footageDetails").innerHTML = '<p class="footage-empty">No day selected.</p>';
        return;
    }
    if (!selectedFootageDay || selectedFootageDay < observedDays[0] || selectedFootageDay > observedDays.at(-1))
        selectedFootageDay = observedDays.at(-1);
    const rows = [];
    const dayRow = stamp => {
        const day = new Date(stamp).toISOString().slice(0, 10);
        const segments = days.get(day) || [];
        const merged = mergeCoverage(segments);
        const covered = merged.reduce((sum, span) => sum + (span.end - span.start), 0);
        const fills = merged.map(span => `<span class="coverage-fill" style="left:${(span.start / DAY_MS * 100).toFixed(5)}%;width:${((span.end - span.start) / DAY_MS * 100).toFixed(5)}%" title="${clockLabel(span.start)}–${clockLabel(span.end)}"></span>`).join("");
        return `<button type="button" class="coverage-day" data-day="${day}" aria-pressed="${day === selectedFootageDay}">
            <span class="coverage-date">${day}</span><span class="coverage-track">
                <span class="coverage-gridline" style="left:25%"></span><span class="coverage-gridline" style="left:50%"></span><span class="coverage-gridline" style="left:75%"></span>${fills}</span>
            <span class="coverage-summary">${segments.length ? `${segments.length} video${segments.length === 1 ? "" : "s"} · ${durationLabel(covered / 1000)}` : "No footage"}</span></button>`;
    };
    for (let i = observedDays.length - 1; i >= 0; i--) {
        const stamp = Date.parse(`${observedDays[i]}T00:00:00Z`);
        rows.push(dayRow(stamp));
        if (i === 0) continue;
        const previous = Date.parse(`${observedDays[i - 1]}T00:00:00Z`);
        const missing = Math.round((stamp - previous) / DAY_MS) - 1;
        if (missing > 14) {
            const from = new Date(previous + DAY_MS).toISOString().slice(0, 10);
            const to = new Date(stamp - DAY_MS).toISOString().slice(0, 10);
            rows.push(`<div class="coverage-gap">${missing} days without footage (${from} to ${to})</div>`);
        } else {
            for (let empty = stamp - DAY_MS; empty > previous; empty -= DAY_MS) rows.push(dayRow(empty));
        }
    }
    chart.innerHTML = rows.join("");
    renderDayDetails(selectedFootageDay, days.get(selectedFootageDay) || []);
}

async function loadFootage() {
    const message = document.getElementById("footageMessage");
    try {
        const inventory = await fetchJson("/api/monitor/footage");
        footageInventory = {videos: inventory.videos || [], unplaced: inventory.unplaced || []};
        const select = document.getElementById("footageIntersection");
        const chosen = select.value;
        const intersections = [...new Set([...footageInventory.videos, ...footageInventory.unplaced]
            .map(video => video.intersection_id).filter(Boolean))].sort((a, b) => a.localeCompare(b, undefined, {numeric: true}));
        select.innerHTML = '<option value="">All intersections</option>' + intersections
            .map(id => `<option value="${escapeHtml(id)}">${escapeHtml(id)}</option>`).join("");
        if (intersections.includes(chosen)) select.value = chosen;
        renderFootage();
        showMessage(message, `Loaded ${footageInventory.videos.length} recording span(s).`, "success");
    } catch (error) {
        showMessage(message, error.message, "error");
    }
}

document.getElementById("refreshFootage").addEventListener("click", loadFootage);
document.getElementById("footageIntersection").addEventListener("change", () => { selectedFootageDay = null; renderFootage(); });
document.getElementById("footageChart").addEventListener("click", event => {
    const row = event.target.closest("button[data-day]");
    if (!row) return;
    selectedFootageDay = row.dataset.day;
    renderFootage();
});
loadFootage();
