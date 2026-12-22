const renameIntersectionSelect = document.getElementById("renameIntersectionId");
let intersections = [];

async function loadIntersections(selected = "") {
    intersections = await fetchJson("/api/overview/intersections");
    renameIntersectionSelect.innerHTML = '<option value="">Select an intersection</option>'
        + intersections.map(item => `<option value="${escapeHtml(item.intersection_id)}">Intersection ${escapeHtml(item.intersection_id)}${item.name ? ` · ${escapeHtml(item.name)}` : ""}</option>`).join("");
    renameIntersectionSelect.value = selected;
}

renameIntersectionSelect.addEventListener("change", () => {
    const item = intersections.find(option => String(option.intersection_id) === renameIntersectionSelect.value);
    document.getElementById("renameIntersectionName").value = item?.name || "";
});

document.getElementById("createApproachForm").addEventListener("submit", async event => {
    event.preventDefault();
    const form = new FormData();
    form.append("intersection_id", document.getElementById("newIntersectionId").value.trim());
    form.append("name", document.getElementById("newIntersectionName").value.trim());
    form.append("approach_id", document.getElementById("newApproachId").value.trim());
    form.append("ortho_file", document.getElementById("newOrthoFile").files[0]);
    const button = event.submitter;
    button.disabled = true;
    try {
        const response = await fetch("/api/intersections", {method: "POST", body: form});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Could not register intersection");
        showMessage(document.getElementById("createApproachMessage"), `Registered intersection ${data.intersection_id}, approach ${data.approach_id}.`, "success");
        await loadIntersections(data.intersection_id);
    } catch (error) {
        showMessage(document.getElementById("createApproachMessage"), error.message, "error");
    } finally { button.disabled = false; }
});

document.getElementById("renameIntersectionForm").addEventListener("submit", async event => {
    event.preventDefault();
    const intersectionId = renameIntersectionSelect.value;
    const name = document.getElementById("renameIntersectionName").value.trim();
    const form = new FormData(); form.append("name", name);
    const button = event.submitter;
    button.disabled = true;
    try {
        await fetchJson(`/api/intersections/${encodeURIComponent(intersectionId)}/name`, {method: "PUT", body: form});
        showMessage(document.getElementById("renameIntersectionMessage"), `Intersection ${intersectionId} renamed to ${name}.`, "success");
        await loadIntersections(intersectionId);
    } catch (error) {
        showMessage(document.getElementById("renameIntersectionMessage"), error.message, "error");
    } finally { button.disabled = false; }
});

loadIntersections().catch(error => showMessage(document.getElementById("renameIntersectionMessage"), error.message, "error"));
