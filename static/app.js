/* Plain vanilla JS - no build step, no framework. Talks to the FastAPI
 * backend under /api. Keeps a single `sessionId` for the lifetime of a
 * page visit (a fresh upload starts a fresh session). */

const API = "/api";
let sessionId = null;

const el = (id) => document.getElementById(id);

// ---------------------------------------------------------------- errors
function showError(title, message) {
  el("errorTitle").textContent = title + ":";
  el("errorMessage").textContent = message;
  el("errorBanner").hidden = false;
}
el("errorDismiss").addEventListener("click", () => { el("errorBanner").hidden = true; });

async function api(path, options = {}) {
  let res;
  try {
    res = await fetch(API + path, options);
  } catch (networkErr) {
    throw new Error("Could not reach the backend - is the server running?");
  }
  let body = null;
  try { body = await res.json(); } catch { /* no body */ }
  if (!res.ok) {
    const message = (body && body.message) || `Request failed (${res.status})`;
    throw new Error(message);
  }
  return body;
}

// ---------------------------------------------------------------- health
(async function checkHealth() {
  try {
    const data = await api("/health");
    el("deviceDot").classList.add("online");
    el("deviceLabel").textContent = `device: ${data.device}`;
  } catch (err) {
    el("deviceLabel").textContent = "backend unreachable";
  }
})();

// ---------------------------------------------------------------- step 01: preprocess
const dropzone = el("dropzone");
const fileInput = el("fileInput");
let selectedImageFile = null;

dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  if (e.dataTransfer.files.length) {
    selectedImageFile = e.dataTransfer.files[0];
    showOriginalPreview(selectedImageFile);
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) {
    selectedImageFile = fileInput.files[0];
    showOriginalPreview(selectedImageFile);
  }
});

function showOriginalPreview(file) {
  el("errorBanner").hidden = true;

  // Display the local preview of the uploaded image immediately
  const localUrl = URL.createObjectURL(file);
  el("originalImg").src = localUrl;

  // Show only original image figure, hide preprocessed for now
  el("originalFigure").hidden = false;
  el("preprocessedFigure").hidden = true;
  el("previewPair").hidden = false;

  // Show manual trigger button and reset state
  el("preprocessActionRow").style.display = "flex";
  el("removeBgBtn").disabled = false;
  el("removeBgBtn").textContent = "Remove Background";
  el("preprocessMethod").hidden = true;

  // Disable next steps / clean previous results
  el("step02").setAttribute("aria-disabled", "true");
  el("glbInput").disabled = true;
  el("step03").setAttribute("aria-disabled", "true");
  el("validateBtn").disabled = true;
  el("results").hidden = true;
  el("modelInfo").hidden = true;
}

el("removeBgBtn").addEventListener("click", async () => {
  if (!selectedImageFile) return;

  el("errorBanner").hidden = true;
  el("preprocessSpinner").hidden = false;
  el("removeBgBtn").disabled = true;
  el("removeBgBtn").textContent = "Removing Background...";
  el("preprocessMethod").hidden = true;

  const formData = new FormData();
  formData.append("file", selectedImageFile);

  try {
    const data = await api("/preprocess", { method: "POST", body: formData });
    sessionId = data.session_id;
    el("sessionIdLabel").textContent = sessionId;

    // Load actual backend URLs
    el("originalImg").src = data.original_url;
    el("preprocessedImg").src = data.preprocessed_url;

    // Show preprocessed image
    el("preprocessedFigure").hidden = false;

    el("preprocessMethod").textContent = `method: ${data.method_used}`;
    el("preprocessMethod").hidden = false;

    // Hide manual trigger row since background removal is complete
    el("preprocessActionRow").style.display = "none";

    enableStep("step02");
    el("glbInput").disabled = false;
  } catch (err) {
    el("removeBgBtn").disabled = false;
    el("removeBgBtn").textContent = "Remove Background";
    showError("Preprocessing failed", err.message);
  } finally {
    el("preprocessSpinner").hidden = true;
  }
});

// ---------------------------------------------------------------- step 02: upload glb
function enableStep(id) {
  el(id).setAttribute("aria-disabled", "false");
}

const glbDropzone = el("glbDropzone");
const glbInput = el("glbInput");

glbDropzone.addEventListener("dragover", (e) => {
  if (glbInput.disabled) return;
  e.preventDefault();
  glbDropzone.classList.add("drag");
});
glbDropzone.addEventListener("dragleave", () => glbDropzone.classList.remove("drag"));
glbDropzone.addEventListener("drop", (e) => {
  if (glbInput.disabled) return;
  e.preventDefault();
  glbDropzone.classList.remove("drag");
  if (e.dataTransfer.files.length) handleGlbUpload(e.dataTransfer.files[0]);
});
glbInput.addEventListener("change", () => {
  if (glbInput.files.length) handleGlbUpload(glbInput.files[0]);
});

async function handleGlbUpload(file) {
  if (!sessionId) return;
  el("errorBanner").hidden = true;
  el("generateSpinner").hidden = false;
  el("glbDropzoneText").textContent = `Uploading: ${file.name}...`;

  const formData = new FormData();
  formData.append("file", file);

  try {
    const data = await api(`/generate/upload?session_id=${encodeURIComponent(sessionId)}`, {
      method: "POST", body: formData,
    });
    el("glbDropzoneText").textContent = `Successfully uploaded: ${file.name}`;
    showModelInfo(data);
  } catch (err) {
    el("glbDropzoneText").textContent = "Click or drop a .glb model";
    showError("GLB upload failed", err.message);
  } finally {
    el("generateSpinner").hidden = true;
  }
}

function showModelInfo(data) {
  el("vertCount").textContent = data.vertex_count.toLocaleString();
  el("faceCount").textContent = data.face_count.toLocaleString();
  el("generateMethod").textContent = `method: ${data.method_used}`;

  if (data.glb_url) {
    el("glbPreview").src = data.glb_url;
  }

  el("modelInfo").hidden = false;

  enableStep("step03");
  el("validateBtn").disabled = false;
}

// ---------------------------------------------------------------- step 03: validate
el("validateBtn").addEventListener("click", async () => {
  if (!sessionId) return;
  el("errorBanner").hidden = true;
  el("validateSpinner").hidden = false;
  el("validateBtn").disabled = true;

  try {
    const data = await api(`/validate?session_id=${encodeURIComponent(sessionId)}`, { method: "POST" });
    renderResults(data);
  } catch (err) {
    showError("Validation failed", err.message);
  } finally {
    el("validateSpinner").hidden = true;
    el("validateBtn").disabled = false;
  }
});

function setScoreCard(prefix, block) {
  el(prefix + "Score").textContent = Math.round(block.score);
  el(prefix + "Reason").textContent = block.reason;
  requestAnimationFrame(() => { el(prefix + "Bar").style.width = block.score + "%"; });
}

function renderResults(data) {
  setScoreCard("sem", data.semantic);
  setScoreCard("geom", data.geometry);
  setScoreCard("tex", data.texture);
  setScoreCard("color", data.color);

  el("overallScore").textContent = Math.round(data.overall_score) + " / 100";
  el("overallReason").textContent = data.overall_reason;

  if (data.rendered_preview_url) {
    el("renderPreview").src = data.rendered_preview_url;
  }
  el("viewUsedBadge").textContent = data.view_used ? `view: ${data.view_used}` : "";

  // Inject thumbnail angles selector
  const grid = el("renderAnglesGrid");
  grid.innerHTML = "";
  if (data.all_renders) {
    Object.entries(data.all_renders).forEach(([name, url]) => {
      const thumb = document.createElement("div");
      thumb.className = "angle-thumb";
      if (name === data.view_used) {
        thumb.classList.add("active");
      }
      thumb.innerHTML = `
        <img src="${url}" alt="${name}">
        <span class="angle-thumb-label">${name}</span>
      `;
      thumb.addEventListener("click", () => {
        grid.querySelectorAll(".angle-thumb").forEach(t => t.classList.remove("active"));
        thumb.classList.add("active");
        el("renderPreview").src = url;
        el("viewUsedBadge").textContent = `view: ${name}`;
      });
      grid.appendChild(thumb);
    });
  }

  el("results").hidden = false;
}
