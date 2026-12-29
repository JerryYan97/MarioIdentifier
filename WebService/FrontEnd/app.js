"use strict";

const MAX_INPUT_BYTES = 10 * 1024 * 1024;
const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
const MAX_DIMENSION = 1600;
const POLL_INTERVAL_MS = 10000;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

const form = document.querySelector("#predict-form");
const input = document.querySelector("#image-input");
const dropZone = document.querySelector("#drop-zone");
const preview = document.querySelector("#preview");
const previewImage = document.querySelector("#preview-image");
const fileName = document.querySelector("#file-name");
const fileSize = document.querySelector("#file-size");
const removeButton = document.querySelector("#remove-image");
const submitButton = document.querySelector("#submit-button");
const submitLabel = document.querySelector("#submit-label");
const formMessage = document.querySelector("#form-message");
const relayStatus = document.querySelector("#relay-status");
const workerStatus = document.querySelector("#worker-status");
const statusNote = document.querySelector("#status-note");
const resultEmpty = document.querySelector("#result-empty");
const resultContent = document.querySelector("#result-content");
const resultLabel = document.querySelector("#result-label");
const resultScore = document.querySelector("#result-score");
const scoreFill = document.querySelector("#score-fill");

let selectedFile = null;
let previewUrl = null;
let workerReady = false;
let busy = false;
let statusRequest = null;

function updateControls() {
  submitButton.disabled = !selectedFile || !workerReady || busy;
  input.disabled = busy;
  removeButton.disabled = busy;
  submitLabel.textContent = busy ? "Checking image…" : "Identify image";
}

function setStatus(element, state, text) {
  element.dataset.state = state;
  element.lastChild.textContent = text;
}

async function fetchJsonWithTimeout(url, options = {}, timeout = 5000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(url, { ...options, signal: controller.signal });
    const data = response.ok ? await response.json() : null;
    return { response, data };
  } finally {
    clearTimeout(timer);
  }
}

function refreshStatus() {
  if (statusRequest) return statusRequest;
  statusRequest = (async () => {
    try {
      const { response, data } = await fetchJsonWithTimeout("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error("Status request failed");
      setStatus(relayStatus, "online", "Connected");
      if (!data || typeof data.worker_ready !== "boolean") {
        throw new Error("Invalid status response");
      }
      workerReady = data.worker_ready;
      setStatus(workerStatus, workerReady ? "online" : "offline", workerReady ? "Ready" : "Offline");
      statusNote.textContent = workerReady
        ? "Everything is ready for your image."
        : "The model host isn't ready yet. Please try again later.";
    } catch (error) {
      workerReady = false;
      if (error.message === "Invalid status response" || error instanceof SyntaxError) {
        setStatus(relayStatus, "online", "Connected");
        setStatus(workerStatus, "checking", "Unknown");
        statusNote.textContent = "The relay returned an invalid status response.";
      } else {
        setStatus(relayStatus, "offline", "Unavailable");
        setStatus(workerStatus, "checking", "Unknown");
        statusNote.textContent = "Can't reach the relay. We'll keep checking.";
      }
    } finally {
      updateControls();
      statusRequest = null;
    }
    return workerReady;
  })();
  return statusRequest;
}

function clearResult() {
  resultEmpty.hidden = false;
  resultContent.hidden = true;
}

function clearSelection() {
  selectedFile = null;
  input.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  previewImage.removeAttribute("src");
  preview.hidden = true;
  clearResult();
  updateControls();
}

function selectFile(file) {
  clearSelection();
  formMessage.textContent = "";
  if (!file) return;
  if (!ALLOWED_TYPES.has(file.type)) {
    formMessage.textContent = "Please choose a JPG, PNG, or WebP image.";
    return;
  }
  if (file.size > MAX_INPUT_BYTES) {
    formMessage.textContent = "Please choose an image no larger than 10 MB.";
    return;
  }
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  fileName.textContent = file.name;
  fileSize.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
  preview.hidden = false;
  updateControls();
}

async function prepareImage(file) {
  const image = new Image();
  const url = URL.createObjectURL(file);
  try {
    image.src = url;
    try {
      await image.decode();
    } catch {
      throw new Error("This image couldn't be decoded. Please choose another file.");
    }
    const scale = Math.min(1, MAX_DIMENSION / Math.max(image.naturalWidth, image.naturalHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Your browser couldn't prepare the image.");
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    const type = file.type === "image/jpeg" ? "image/jpeg" : "image/png";
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, type, 0.9));
    if (!blob) throw new Error("Your browser couldn't encode the image.");
    if (blob.size > MAX_UPLOAD_BYTES) {
      throw new Error("The prepared image is larger than 5 MB. Please choose a smaller image.");
    }
    return { blob, name: type === "image/jpeg" ? "image.jpg" : "image.png" };
  } finally {
    URL.revokeObjectURL(url);
  }
}

input.addEventListener("change", () => selectFile(input.files[0]));
removeButton.addEventListener("click", () => {
  clearSelection();
  formMessage.textContent = "";
});
for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    if (!busy) dropZone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
}
dropZone.addEventListener("drop", (event) => {
  if (!busy) selectFile(event.dataTransfer.files[0]);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedFile || !workerReady || busy) return;
  busy = true;
  formMessage.textContent = "";
  clearResult();
  updateControls();
  try {
    const image = await prepareImage(selectedFile);
    if (!await refreshStatus()) {
      throw new Error("The model host is unavailable. Your image was not sent.");
    }
    const body = new FormData();
    body.append("image", image.blob, image.name);
    const { response, data: result } = await fetchJsonWithTimeout("/api/predict", { method: "POST", body }, 45000);
    if (!response.ok) {
      const messages = {
        413: "The image is too large for the server.",
        415: "The server doesn't support this image.",
        429: "Too many requests. Please try again shortly.",
        503: "The model host is unavailable or busy. Please try again.",
        504: "The model took too long to respond. Please try again."
      };
      throw new Error(messages[response.status] || `The request failed (${response.status}). Please try again.`);
    }
    if (!result || !["Mario", "Not Mario"].includes(result.label) ||
        typeof result.mario_probability !== "number" ||
        !Number.isFinite(result.mario_probability) ||
        result.mario_probability < 0 || result.mario_probability > 1) {
      throw new Error("The server returned an invalid prediction.");
    }
    const percent = result.mario_probability * 100;
    resultLabel.textContent = result.label === "Mario" ? "It's Mario!" : "Not Mario.";
    resultScore.textContent = `${percent.toFixed(1)}%`;
    scoreFill.style.width = `${percent}%`;
    resultEmpty.hidden = true;
    resultContent.hidden = false;
  } catch (error) {
    if (error.name === "AbortError") {
      formMessage.textContent = "The request timed out. Please try again.";
    } else if (error instanceof SyntaxError) {
      formMessage.textContent = "The server returned an invalid prediction.";
    } else {
      formMessage.textContent = error.message || "Couldn't process the image. Please try another.";
    }
  } finally {
    busy = false;
    updateControls();
    refreshStatus();
  }
});

refreshStatus();
setInterval(refreshStatus, POLL_INTERVAL_MS);
