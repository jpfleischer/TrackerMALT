/* static/js/intersections.js */

const intersectionForm =
    document.getElementById("intersectionForm");

const loadIntersectionsButton =
    document.getElementById("loadIntersectionsButton");

if (intersectionForm) {
    intersectionForm.addEventListener(
        "submit",
        createIntersection
    );
}

if (loadIntersectionsButton) {
    loadIntersectionsButton.addEventListener(
        "click",
        loadIntersections
    );
}

async function createIntersection(event) {
    event.preventDefault();

    const message =
        document.getElementById("intersectionMessage");

    const orthoFile =
        document.getElementById("orthoFile").files[0];

    if (!orthoFile) {
        showMessage(
            message,
            "Select a GeoTIFF file.",
            "error"
        );
        return;
    }

    const formData = new FormData();

    formData.append(
        "intersection_id",
        document.getElementById("intersectionId")
            .value
            .trim()
    );

    formData.append(
        "name",
        document.getElementById("intersectionName")
            .value
            .trim()
    );

    formData.append(
        "approach_id",
        document.getElementById("approachId")
            .value
            .trim()
    );

    formData.append(
        "ortho_file",
        orthoFile
    );

    try {
        const data = await fetchJson(
            "/api/intersections",
            {
                method: "POST",
                body: formData
            }
        );

        showMessage(
            message,
            `Intersection ${data.intersection_id} created.`,
            "success"
        );

        intersectionForm.reset();
        loadIntersections();
    } catch (error) {
        showMessage(
            message,
            error.message,
            "error"
        );
    }
}

async function loadIntersections() {
    const container =
        document.getElementById("intersectionList");

    if (!container) {
        return;
    }

    container.textContent = "Loading intersections.";

    try {
        const intersections = await fetchJson(
            "/api/intersections"
        );

        if (!intersections.length) {
            container.textContent =
                "No intersections are registered.";
            return;
        }

        container.innerHTML = `
            <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>ID</th>
                            <th>Name</th>
                            <th>Approach</th>
                            <th>Orthophoto</th>
                            <th>Action</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${intersections.map((item) => `
                            <tr>
                                <td>${escapeHtml(item.intersection_id)}</td>
                                <td>${escapeHtml(item.name)}</td>
                                <td>${escapeHtml(item.approach_id)}</td>
                                <td>${escapeHtml(item.ortho_filename)}</td>
                                <td>
                                    <a href="/api/intersections/${encodeURIComponent(item.intersection_id)}/ortho">
                                        <button class="button-small">
                                            Download TIFF
                                        </button>
                                    </a>
                                </td>
                            </tr>
                        `).join("")}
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