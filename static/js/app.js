document.addEventListener("DOMContentLoaded", () => {
  startClock();
  initialiseDashboard();
  initialiseMonitor();
  initialiseUpload();
  initialiseSettings();
  initialiseEventActions();
  initialiseAlertActions();
});

function startClock() {
  const clock = document.getElementById("local-clock");
  if (!clock) return;
  const updateClock = () => {
    clock.textContent = new Intl.DateTimeFormat(undefined, {
      weekday: "short", hour: "2-digit", minute: "2-digit", second: "2-digit"
    }).format(new Date());
  };
  updateClock();
  window.setInterval(updateClock, 1000);
}

async function apiRequest(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({ ok: false, message: "The server returned an unexpected response." }));
  if (!response.ok || data.ok === false) {
    throw new Error(data.message || "Request failed.");
  }
  return data;
}

function showToast(message, isError = false) {
  const region = document.getElementById("toast-region");
  if (!region) return;
  const toast = document.createElement("div");
  toast.className = `toast${isError ? " error" : ""}`;
  toast.textContent = message;
  region.append(toast);
  window.setTimeout(() => toast.remove(), 4500);
}

function updateStatusDot(element, status) {
  if (!element) return;
  element.className = `status-dot ${status || "offline"}`;
}

function initialiseDashboard() {
  if (!document.querySelector("[data-dashboard-page]")) return;
  const updateDashboard = (status) => {
    const { camera, model, summary } = status;
    document.getElementById("status-camera").textContent = camera.status.toUpperCase();
    document.getElementById("camera-message").textContent = camera.message;
    document.getElementById("status-model").textContent = model.status.replaceAll("_", " ").toUpperCase();
    document.getElementById("model-message").textContent = model.message;
    document.getElementById("summary-detections").textContent = summary.total_detections;
    document.getElementById("summary-people").textContent = summary.people_events;
    document.getElementById("summary-objects").textContent = summary.object_events;
    document.getElementById("summary-alerts").textContent = summary.open_alerts;
    updateStatusDot(document.getElementById("dashboard-camera-dot"), camera.status);
    updateStatusDot(document.getElementById("dashboard-model-dot"), model.status);
  };
  const refresh = async () => {
    try { updateDashboard(await apiRequest("/api/status")); } catch (_) { /* Keep the rendered values. */ }
  };
  refresh();
  window.setInterval(refresh, 5000);
}

function initialiseMonitor() {
  const page = document.querySelector("[data-monitor-page]");
  if (!page) return;

  const stream = document.getElementById("live-stream");
  const placeholder = document.getElementById("stream-placeholder");
  const startButton = document.querySelector('[data-camera-action="start"]');
  const stopButton = document.querySelector('[data-camera-action="stop"]');
  const updateMonitor = (status) => {
    const camera = status.camera;
    document.getElementById("monitor-status").textContent = camera.status.toUpperCase();
    document.getElementById("monitor-message").textContent = camera.message;
    document.getElementById("fps-value").textContent = `${Number(camera.fps || 0).toFixed(1)} FPS`;
    document.getElementById("people-value").textContent = camera.people_count || 0;
    document.getElementById("objects-value").textContent = camera.object_count || 0;
    updateStatusDot(document.getElementById("monitor-dot"), camera.status);
    if (camera.active && !stream.getAttribute("src")) {
      stream.src = `${stream.dataset.streamUrl}?t=${Date.now()}`;
    }
    if (!camera.active && stream.getAttribute("src") && camera.status !== "starting") {
      stream.removeAttribute("src");
      stream.classList.remove("visible");
      placeholder.classList.remove("hidden");
    }
  };

  stream.addEventListener("load", () => {
    stream.classList.add("visible");
    placeholder.classList.add("hidden");
  });
  stream.addEventListener("error", () => {
    stream.classList.remove("visible");
    placeholder.classList.remove("hidden");
  });

  startButton.addEventListener("click", async () => {
    startButton.disabled = true;
    try {
      const data = await apiRequest("/api/camera/start", { method: "POST" });
      showToast(data.message);
      stream.src = `${stream.dataset.streamUrl}?t=${Date.now()}`;
    } catch (error) {
      showToast(error.message, true);
    } finally {
      startButton.disabled = false;
    }
  });
  stopButton.addEventListener("click", async () => {
    try {
      const data = await apiRequest("/api/camera/stop", { method: "POST" });
      stream.removeAttribute("src");
      stream.classList.remove("visible");
      placeholder.classList.remove("hidden");
      showToast(data.message);
    } catch (error) {
      showToast(error.message, true);
    }
  });

  const refresh = async () => {
    try { updateMonitor(await apiRequest("/api/status")); } catch (_) { /* Keep the last known UI state. */ }
  };
  refresh();
  window.setInterval(refresh, 1500);
}

function initialiseUpload() {
  const page = document.querySelector("[data-upload-page]");
  if (!page) return;
  const videoForm = document.getElementById("video-upload-form");
  const imageForm = document.getElementById("image-upload-form");
  const videoJob = document.getElementById("video-job");
  const startButton = document.getElementById("start-video-analysis");
  let activeJobId = null;
  let pollingTimer = null;

  const renderJob = (job) => {
    videoJob.classList.remove("hidden");
    document.getElementById("video-progress").style.width = `${job.progress || 0}%`;
    document.getElementById("video-job-message").textContent = job.message || "";
    document.getElementById("video-job-counts").textContent = `${job.people_count || 0} people · ${job.object_count || 0} other objects in latest analysed frame`;
    if (job.preview_url) {
      const preview = document.getElementById("video-preview");
      preview.src = `${job.preview_url}?t=${Date.now()}`;
      preview.classList.remove("hidden");
    }
    if (job.status === "uploaded") {
      startButton.classList.remove("hidden");
      startButton.disabled = false;
    } else {
      startButton.classList.add("hidden");
    }
    if (job.status === "complete" && job.output_url) {
      const result = document.getElementById("video-result");
      document.getElementById("processed-video").src = job.output_url;
      document.getElementById("download-video").href = job.download_url;
      result.classList.remove("hidden");
    }
    if (job.status === "error") showToast(job.message, true);
  };

  const pollJob = async () => {
    if (!activeJobId) return;
    try {
      const data = await apiRequest(`/api/video/${activeJobId}`);
      renderJob(data.job);
      if (["starting", "processing", "uploaded"].includes(data.job.status)) {
        pollingTimer = window.setTimeout(pollJob, 1250);
      }
    } catch (error) {
      showToast(error.message, true);
    }
  };

  videoForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = document.getElementById("video-input");
    if (!input.files.length) {
      showToast("Choose a video file first.", true);
      return;
    }
    const submitButton = videoForm.querySelector("button");
    submitButton.disabled = true;
    window.clearTimeout(pollingTimer);
    document.getElementById("video-result").classList.add("hidden");
    document.getElementById("processed-video").removeAttribute("src");
    document.getElementById("video-preview").classList.add("hidden");
    try {
      const data = await apiRequest("/api/video/upload", { method: "POST", body: new FormData(videoForm) });
      activeJobId = data.job.id;
      renderJob(data.job);
      showToast("Video uploaded. Start analysis when ready.");
    } catch (error) {
      showToast(error.message, true);
    } finally {
      submitButton.disabled = false;
    }
  });

  startButton.addEventListener("click", async () => {
    if (!activeJobId) return;
    startButton.disabled = true;
    try {
      const data = await apiRequest(`/api/video/${activeJobId}/start`, { method: "POST" });
      renderJob(data.job);
      pollingTimer = window.setTimeout(pollJob, 700);
      showToast(data.message);
    } catch (error) {
      showToast(error.message, true);
      startButton.disabled = false;
    }
  });

  imageForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = document.getElementById("image-input");
    if (!input.files.length) {
      showToast("Choose an image file first.", true);
      return;
    }
    const button = imageForm.querySelector("button");
    button.disabled = true;
    button.textContent = "Analysing…";
    try {
      const data = await apiRequest("/api/image", { method: "POST", body: new FormData(imageForm) });
      const result = document.getElementById("image-result");
      document.getElementById("result-image").src = data.image_url;
      document.getElementById("image-result-summary").textContent = `${data.people_count} people and ${data.object_count} other objects detected.`;
      const list = document.getElementById("image-detection-list");
      list.replaceChildren();
      data.detections.forEach((detection) => {
        const item = document.createElement("span");
        item.textContent = `${detection.class_name} ${(detection.confidence * 100).toFixed(0)}%${detection.track_id ? ` · ID ${detection.track_id}` : ""}`;
        list.append(item);
      });
      result.classList.remove("hidden");
      showToast("Image detection complete.");
    } catch (error) {
      showToast(error.message, true);
    } finally {
      button.disabled = false;
      button.textContent = "Run detection";
    }
  });

  window.addEventListener("beforeunload", () => window.clearTimeout(pollingTimer));
}

function initialiseSettings() {
  const form = document.querySelector("[data-settings-form]");
  if (!form) return;
  const threshold = document.getElementById("confidence-threshold");
  const output = document.getElementById("confidence-output");
  threshold.addEventListener("input", () => { output.textContent = `${Math.round(Number(threshold.value) * 100)}%`; });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const checkedValues = (name) => Array.from(form.querySelectorAll(`input[name="${name}"]:checked`)).map((input) => input.value);
    const monitoredClasses = checkedValues("monitored_classes");
    const alertClasses = checkedValues("alert_classes").filter((className) => monitoredClasses.includes(className));
    if (!monitoredClasses.length) {
      showToast("Select at least one class to monitor.", true);
      return;
    }
    const payload = {
      confidence_threshold: Number(threshold.value),
      monitored_classes: monitoredClasses,
      alert_classes: alertClasses,
      detection_interval: Number(document.getElementById("detection-interval").value),
      camera_index: Number(document.getElementById("camera-index").value),
      restricted_zone: {
        enabled: document.getElementById("zone-enabled").checked,
        x: Number(document.getElementById("zone-x").value),
        y: Number(document.getElementById("zone-y").value),
        width: Number(document.getElementById("zone-width").value),
        height: Number(document.getElementById("zone-height").value)
      }
    };
    const button = form.querySelector("button[type='submit']");
    button.disabled = true;
    try {
      const data = await apiRequest("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      document.getElementById("settings-status").textContent = data.message;
      showToast(data.message);
    } catch (error) {
      showToast(error.message, true);
    } finally {
      button.disabled = false;
    }
  });
}

function initialiseEventActions() {
  const dialog = document.getElementById("event-dialog");
  document.querySelectorAll("[data-event-detail]").forEach((button) => {
    button.addEventListener("click", async () => {
      try {
        const data = await apiRequest(`/api/events/${button.dataset.eventDetail}`);
        const event = data.event;
        const content = document.getElementById("event-dialog-content");
        content.replaceChildren();
        const details = document.createElement("div");
        details.className = "dialog-event";
        const title = document.createElement("h2");
        title.textContent = `${event.event_type.replaceAll("_", " ")} #${event.id}`;
        details.append(title);
        const fields = [
          ["Time", event.created_at.replace("T", " ")], ["Source", event.source], ["Object", event.object_class || "—"],
          ["Confidence", event.confidence == null ? "—" : `${Math.round(event.confidence * 100)}%`],
          ["Track", event.track_id ? `#${event.track_id}` : "—"], ["Message", event.alert_message || "No alert rule matched."]
        ];
        fields.forEach(([label, value]) => {
          const line = document.createElement("p");
          line.innerHTML = `<b>${escapeHtml(label)}:</b> ${escapeHtml(String(value))}`;
          details.append(line);
        });
        if (event.screenshot_url) {
          const image = document.createElement("img");
          image.src = event.screenshot_url;
          image.alt = "Event screenshot";
          details.append(image);
        }
        content.append(details);
        dialog.showModal();
      } catch (error) { showToast(error.message, true); }
    });
  });
  document.querySelectorAll("[data-delete-event]").forEach((button) => {
    button.addEventListener("click", async () => {
      if (!window.confirm("Delete this event record and its saved screenshot, if any?")) return;
      try {
        const data = await apiRequest(`/api/events/${button.dataset.deleteEvent}`, { method: "DELETE" });
        button.closest("tr").remove();
        showToast(data.message);
      } catch (error) { showToast(error.message, true); }
    });
  });
  document.querySelectorAll("[data-close-dialog]").forEach((button) => button.addEventListener("click", () => dialog.close()));
}

function initialiseAlertActions() {
  document.querySelectorAll("[data-ack-alert]").forEach((button) => {
    button.addEventListener("click", async () => {
      try {
        const data = await apiRequest(`/api/alerts/${button.dataset.ackAlert}/acknowledge`, { method: "POST" });
        const card = button.closest(".alert-card");
        card.classList.add("acknowledged");
        button.remove();
        showToast(data.message);
      } catch (error) { showToast(error.message, true); }
    });
  });
}

function escapeHtml(value) {
  return value.replace(/[&<>'"]/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#039;", '"': "&quot;" }[character]));
}
