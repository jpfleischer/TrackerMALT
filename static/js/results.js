/* static/js/results.js */

const checkResultButton =
    document.getElementById("checkResultButton");

const downloadResultButton =
    document.getElementById("downloadResultButton");

if (checkResultButton) {
    checkResultButton.addEventListener(
        "click",
        checkResult
    );
}

if (downloadResultButton) {
    downloadResultButton.addEventListener(
        "click",
        downloadResult
    );
}

async function checkResult() {
    const filename =
        document.getElementById("resultVideoName")
            .value
            .trim();

    const message =
        document.getElementById("resultMessage");

    const downloadButton =
        document.getElementById("downloadResultButton");

    if (!filename) {
        showMessage(
            message,
            "Enter a video filename.",
            "error"
        );
        return;
    }

    downloadButton.disabled = true;

    try {
        const data = await fetchJson(
            `/check/${encodeURIComponent(filename)}`
        );

        if (!data.in_database) {
            showMessage(
                message,
                "No data was found for this video.",
                "info"
            );
            return;
        }

        downloadButton.disabled = false;
        downloadButton.dataset.filename = filename;

        showMessage(
            message,
            `Data found. ${data.rows} rows are available.`,
            "success"
        );
    } catch (error) {
        showMessage(
            message,
            error.message,
            "error"
        );
    }
}

function downloadResult() {
    const button =
        document.getElementById("downloadResultButton");

    const filename = button.dataset.filename;

    if (!filename) {
        return;
    }

    window.location.href =
        `/download/csv/by-name/${encodeURIComponent(filename)}`;
}