function escapeHtml(value) {
    return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

function showMessage(element, text, type = "") {
    if (!element) {
        return;
    }

    element.textContent = text;
    element.className = `message ${type}`;
}

function statusBadge(status) {
    const safeStatus = escapeHtml(status || "unknown");

    return `
        <span class="status status-${safeStatus}">
            ${safeStatus}
        </span>
    `;
}

async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    const contentType =
        response.headers.get("content-type") || "";

    let data = {};

    if (contentType.includes("application/json")) {
        data = await response.json();
    } else {
        const text = await response.text();

        if (text) {
            data = {
                detail: text
            };
        }
    }

    if (!response.ok) {
        throw new Error(
            data.detail || "Request failed."
        );
    }

    return data;
}

function setActiveNavigation() {
    const currentPath = window.location.pathname;

    document.querySelectorAll("nav a").forEach((link) => {
        link.classList.toggle(
            "active",
            link.getAttribute("href") === currentPath
        );
    });
}

function parseJsonInput(value, fieldName) {
    try {
        return JSON.parse(value);
    } catch {
        throw new Error(
            `${fieldName} must contain valid JSON.`
        );
    }
}

function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) {
        return "0 B";
    }

    const units = [
        "B",
        "KB",
        "MB",
        "GB",
        "TB"
    ];

    const exponent = Math.min(
        Math.floor(Math.log(bytes) / Math.log(1024)),
        units.length - 1
    );

    const value = bytes / Math.pow(1024, exponent);

    return `${value.toFixed(2)} ${units[exponent]}`;
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", loadNav);
} else {
    loadNav();
}

async function loadNav() {
    try {
        const response = await fetch("/static/nav.html", {cache: "no-store"});
        const html = await response.text();
        const container = document.getElementById("nav-container");
        if (!container) return;
        container.innerHTML = html;
        const currentPath = window.location.pathname;
        container.querySelectorAll("nav a").forEach((link) => {
            if (link.getAttribute("href") === currentPath) {
                link.classList.add("active");
            }
        });
    } catch (error) {
        console.error("Could not load nav:", error);
    }
}
