/* static/js/analysis.js */

const uploadForm = document.getElementById("uploadForm");

if (uploadForm) {
    uploadForm.addEventListener("submit", (event) => {
        event.preventDefault();

        const file = document.getElementById("videoFile").files[0];
        const intersectionId =
            document.getElementById("intersectionId").value.trim();

        const uploadButton = document.getElementById("uploadButton");
        const progressContainer =
            document.getElementById("progressContainer");
        const progressBar = document.getElementById("progressBar");
        const progressLabel = document.getElementById("progressLabel");
        const uploadMessage = document.getElementById("uploadMessage");

        if (!file) {
            showMessage(uploadMessage, "Select a video file.", "error");
            return;
        }

        const formData = new FormData();
        formData.append("file", file);

        if (intersectionId) {
            formData.append("intersection_id", intersectionId);
        }

        const request = new XMLHttpRequest();

        uploadButton.disabled = true;
        uploadButton.textContent = "Uploading";
        progressContainer.style.display = "block";
        progressBar.style.width = "0%";
        progressLabel.textContent = "Preparing upload";

        request.upload.addEventListener("progress", (event) => {
            if (!event.lengthComputable) {
                return;
            }

            const percentage = Math.round(
                (event.loaded / event.total) * 100
            );

            progressBar.style.width = `${percentage}%`;
            progressLabel.textContent = `Uploading: ${percentage}%`;
        });

        request.addEventListener("load", () => {
            uploadButton.disabled = false;
            uploadButton.textContent = "Submit Video";
            progressContainer.style.display = "none";

            let data;

            try {
                data = JSON.parse(request.responseText);
            } catch {
                showMessage(
                    uploadMessage,
                    "The server returned an invalid response.",
                    "error"
                );
                return;
            }

            if (request.status !== 200) {
                showMessage(
                    uploadMessage,
                    data.detail || "Video submission failed.",
                    "error"
                );
                return;
            }

            showMessage(
                uploadMessage,
                `Video submitted. ${data.message}`,
                "success"
            );
        });

        request.addEventListener("error", () => {
            uploadButton.disabled = false;
            uploadButton.textContent = "Submit Video";
            progressContainer.style.display = "none";

            showMessage(
                uploadMessage,
                "A network error occurred during upload.",
                "error"
            );
        });

        request.open("POST", "/upload");
        request.send(formData);
    });
}