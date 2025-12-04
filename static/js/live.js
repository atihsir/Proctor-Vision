let video = document.getElementById("video");
let canvas = document.getElementById("canvas");
let ctx = canvas.getContext("2d");
let intervalId = null;

async function setupCamera() {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    return new Promise(resolve => {
        video.onloadedmetadata = () => {
            video.play();
            resolve();
        };
    });
}

async function captureAndSend() {
    if (!video.videoWidth || !video.videoHeight) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(async (blob) => {
        const fd = new FormData();
        fd.append("frame", blob, "frame.jpg");

        const res = await fetch("/predict_live", {
            method: "POST",
            body: fd
        });

        const data = await res.json();
        drawOverlay(data.results || []);
    }, "image/jpeg", 0.8);
}

function drawOverlay(results) {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    let alertOn = false;

    results.forEach(r => {
        const [x1, y1, x2, y2] = r.bbox;
        const w = x2 - x1;
        const h = y2 - y1;

        let color = "rgba(56,189,248,1)";
        if (r.behavior === "phone" || r.risk >= 0.8) color = "rgba(248,113,113,1)";
        else if (r.risk >= 0.6) color = "rgba(251,191,36,1)";

        ctx.lineWidth = 3;
        ctx.strokeStyle = color;
        ctx.strokeRect(x1, y1, w, h);

        let label;
        if (r.behavior === "phone") {
            label = "PHONE DETECTED";
        } else {
            label = `ID ${r.id} | ${r.behavior} | ${r.pose} | ${(r.risk * 100).toFixed(0)}%`;
        }

        ctx.fillStyle = "rgba(15,23,42,0.9)";
        ctx.fillRect(x1, y1 - 22, ctx.measureText(label).width + 10, 20);
        ctx.fillStyle = "#e5e7ff";
        ctx.font = "12px 'Segoe UI'";
        ctx.fillText(label, x1 + 5, y1 - 7);

        if (r.behavior === "phone" || r.risk >= 0.6) {
            alertOn = true;
        }
    });

    document.getElementById("liveStatus").textContent = "Status: Running";
    document.getElementById("alertText").textContent =
        alertOn ? "⚠ Suspicious activity detected" : "";
}

async function startLive() {
    document.getElementById("liveStatus").textContent = "Status: Starting camera...";
    await setupCamera();
    document.getElementById("liveStatus").textContent = "Status: Running";
    intervalId = setInterval(captureAndSend, 400);
}

function stopLive() {
    clearInterval(intervalId);
    document.getElementById("liveStatus").textContent = "Status: Stopped";
    document.getElementById("alertText").textContent = "";
}

document.getElementById("startBtn").onclick = startLive;
document.getElementById("stopBtn").onclick = stopLive;
