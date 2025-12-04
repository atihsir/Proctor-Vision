// static/js/upload.js

const dropZone = document.getElementById("dropZone");
const videoInput = document.getElementById("videoInput");
const processBtn = document.getElementById("processBtn");
const progressContainer = document.getElementById("progressContainer");
const progressLabel = document.getElementById("progressLabel");
const uploadError = document.getElementById("uploadError");
const processedSection = document.getElementById("processedSection");
const dropText = document.getElementById("dropText");

let selectedFile = null;

function setFile(file) {
    selectedFile = file;
    if (file) {
        dropText.textContent = `Selected: ${file.name}`;
        processBtn.disabled = false;
        uploadError.textContent = "";
    } else {
        dropText.textContent = "Drag & drop video here or click to browse";
        processBtn.disabled = true;
    }
}

dropZone.addEventListener("click", () => {
    videoInput.click();
});

videoInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) setFile(file);
});

dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) setFile(file);
});

async function uploadAndProcess() {
    if (!selectedFile) {
        uploadError.textContent = "Please select a video file.";
        return;
    }

    uploadError.textContent = "";
    progressContainer.style.display = "flex";
    progressLabel.textContent = "Uploading & processing video...";

    const fd = new FormData();
    fd.append("video", selectedFile);  // MUST match backend

    try {
        const res = await fetch("/upload_video", {
            method: "POST",
            body: fd
        });

        if (!res.ok) {
            throw new Error("Server error occurred.");
        }

        const data = await res.json();

        if (!data.success) {
            throw new Error(data.error || "Processing failed.");
        }

        renderResults(data);

    } catch (err) {
        uploadError.textContent = "Error: " + err.message;
    } finally {
        progressContainer.style.display = "none";
    }
}

function renderResults(data) {
    const { processed_video, incidents, filename } = data;

    let html = `
        <h3>Processed Video: ${filename}</h3>
        <video controls width="100%">
            <source src="/processed/${processed_video}" type="video/mp4">
        </video>
        <h4>Detected Incidents</h4>
    `;

    if (incidents && incidents.length > 0) {
        html += `<ul>`;
        incidents.forEach(inc => {
            html += `
                <li>
                    Frame ${inc.frame} |
                    Student ${inc.student_id} |
                    ${inc.behavior} |
                    Pose: ${inc.pose} |
                    Risk: ${inc.risk.toFixed(2)}
                </li>`;
        });
        html += `</ul>`;
    } else {
        html += `<p>No high-risk incidents detected.</p>`;
    }

    processedSection.innerHTML = html;
}

processBtn.addEventListener("click", uploadAndProcess);
