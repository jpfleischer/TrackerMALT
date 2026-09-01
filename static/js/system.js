/* static/js/system.js */

const refreshSystemButton =
    document.getElementById("refreshSystemButton");

if (refreshSystemButton) {
    refreshSystemButton.addEventListener(
        "click",
        checkSystem
    );
}

async function checkSystem() {
    const message =
        document.getElementById("systemMessage");

    const apiStatus =
        document.getElementById("apiStatus");

    const rabbitStatus =
        document.getElementById("rabbitStatus");

    const clickhouseStatus =
        document.getElementById("clickhouseStatus");

    const trackerStatus =
        document.getElementById("trackerStatus");

    try {
        const data = await fetchJson("/health");

        apiStatus.textContent = "Available";
        rabbitStatus.textContent =
            data.rabbitmq === "connected"
                ? "Connected"
                : "Unavailable";

        clickhouseStatus.textContent =
            "Checked through API";

        trackerStatus.textContent =
            "Managed by worker container";

        showMessage(
            message,
            "The API and RabbitMQ health check completed.",
            "success"
        );
    } catch (error) {
        apiStatus.textContent = "Unavailable";
        rabbitStatus.textContent = "Unavailable";
        clickhouseStatus.textContent = "Unavailable";
        trackerStatus.textContent = "Unavailable";

        showMessage(
            message,
            error.message,
            "error"
        );
    }
}

checkSystem();