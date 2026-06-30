/* Medical Image Classifier — Frontend JS */

document.addEventListener("DOMContentLoaded", function () {
  initDropZone();
  initFormSubmit();
});

/* ── Drag-and-drop upload zone ──────────────────────────────────────────── */
function initDropZone() {
  const zone  = document.getElementById("dropZone");
  const input = document.getElementById("fileInput");
  if (!zone || !input) return;

  zone.addEventListener("click", function (e) {
    if (!e.target.closest("label") && e.target !== input) input.click();
  });

  zone.addEventListener("dragover",  function (e) {
    e.preventDefault(); zone.classList.add("drag-over");
  });
  zone.addEventListener("dragleave", function (e) {
    e.preventDefault(); zone.classList.remove("drag-over");
  });
  zone.addEventListener("drop", function (e) {
    e.preventDefault();
    zone.classList.remove("drag-over");
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      handleFile(e.dataTransfer.files[0]);
    }
  });

  input.addEventListener("change", function () {
    if (input.files.length) handleFile(input.files[0]);
  });
}

function handleFile(file) {
  const ALLOWED  = ["image/png", "image/jpeg", "image/jpg"];
  const MAX_BYTES = 16 * 1024 * 1024;

  if (!ALLOWED.includes(file.type)) {
    showAlert("Invalid file type. Please upload PNG, JPG or JPEG.", "danger");
    return;
  }
  if (file.size > MAX_BYTES) {
    showAlert("File too large — max 16 MB.", "danger");
    return;
  }

  const reader = new FileReader();
  reader.onload = function (e) {
    document.getElementById("uploadPlaceholder").classList.add("d-none");
    const preview = document.getElementById("imagePreview");
    preview.classList.remove("d-none");
    document.getElementById("previewImg").src = e.target.result;
    document.getElementById("fileName").textContent =
      file.name + "  (" + fmtSize(file.size) + ")";
  };
  reader.readAsDataURL(file);
}

function clearImage() {
  const input = document.getElementById("fileInput");
  if (input) input.value = "";
  document.getElementById("uploadPlaceholder")?.classList.remove("d-none");
  document.getElementById("imagePreview")?.classList.add("d-none");
}

/* ── Form submit — show loading overlay ─────────────────────────────────── */
function initFormSubmit() {
  const form    = document.getElementById("uploadForm");
  const overlay = document.getElementById("loadingOverlay");
  if (!form) return;

  form.addEventListener("submit", function (e) {
    const input = document.getElementById("fileInput");
    if (!input || !input.files.length) {
      e.preventDefault();
      showAlert("Please select an image first.", "danger");
      return;
    }
    if (overlay) {
      overlay.classList.remove("d-none");
      overlay.style.display = "flex";
    }
  });
}

/* ── Helpers ─────────────────────────────────────────────────────────────── */
function fmtSize(bytes) {
  if (bytes < 1024)           return bytes + " B";
  if (bytes < 1024 * 1024)    return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

function showAlert(msg, type) {
  const div = document.createElement("div");
  div.className =
    "alert alert-" + type + " alert-dismissible fade show";
  div.innerHTML =
    '<i class="fas fa-exclamation-triangle me-2"></i>' +
    msg +
    '<button type="button" class="btn-close" data-bs-dismiss="alert"></button>';
  const main = document.querySelector("main");
  if (main) main.insertBefore(div, main.firstChild);
  setTimeout(() => div.remove(), 5000);
}
