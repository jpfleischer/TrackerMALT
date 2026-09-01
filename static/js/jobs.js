/* static/js/jobs.js */

const refreshJobsButton =
    document.getElementById("refreshJobsButton");

if (refreshJobsButton) {
    refreshJobsButton.addEventListener(
        "click",
        loadJobs
    );
}

async function loadJobs() {
    const container =
        document.getElementById("jobsTable");

    if (!container) {
        return;
    }

    container.textContent = "Loading jobs.";

    try {
        const jobs = await fetchJson("/jobs");

        if (!jobs.length) {
            container.innerHTML =
                '<p class="muted">No jobs available.</p>';
            return;
        }

        const rows = jobs.map(([jobId, job]) => `
            <tr>
                <td class="job-id">
                    ${escapeHtml(jobId.slice(0, 8))}...
                </td>
                <td>${escapeHtml(job.filename)}</td>
                <td>${escapeHtml(job.intersection_id || "-")}</td>
                <td>${escapeHtml(job.submitted_at)}</td>
                <td>${statusBadge(job.status)}</td>
                <td>
                    ${job.status === "done" ||
                job.status === "rejected"
                ? `
                                <a href="/download/csv/${encodeURIComponent(jobId)}">
                                    <button class="button-success button-small">
                                        Download CSV
                                    </button>
                                </a>
                              `
                : escapeHtml(job.message || "")
            }
                </td>
            </tr>
        `).join("");

        container.innerHTML = `
            <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>Job ID</th>
                            <th>Filename</th>
                            <th>Intersection</th>
                            <th>Submitted</th>
                            <th>Status</th>
                            <th>Action</th>
                        </tr>
                    </thead>
                    <tbody>${rows}</tbody>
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

loadJobs();
setInterval(loadJobs, 10000);