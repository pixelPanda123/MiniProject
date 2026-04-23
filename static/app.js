const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const analyzeButton = document.getElementById("analyze-button");
const clearButton = document.getElementById("clear-button");
const fileMeta = document.getElementById("file-meta");
const statusMessage = document.getElementById("status-message");
const previewImage = document.getElementById("preview-image");
const previewPlaceholder = document.getElementById("preview-placeholder");
const resultBadge = document.getElementById("result-badge");
const predictedLabel = document.getElementById("predicted-label");
const resultSummary = document.getElementById("result-summary");
const confidenceValue = document.getElementById("confidence-value");
const confidenceBar = document.getElementById("confidence-bar");
const topPredictions = document.getElementById("top-predictions");
const recommendationText = document.getElementById("recommendation-text");
const classList = document.getElementById("class-list");

let selectedFile = null;
let previewUrl = null;

function bytesToSize(bytes) {
  if (!bytes) {
    return "0 B";
  }

  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(
    Math.floor(Math.log(bytes) / Math.log(1024)),
    units.length - 1
  );
  const value = bytes / 1024 ** index;
  return `${value.toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

function setStatus(message, tone = "neutral") {
  statusMessage.textContent = message;
  statusMessage.classList.remove("error", "success");

  if (tone === "error") {
    statusMessage.classList.add("error");
  }

  if (tone === "success") {
    statusMessage.classList.add("success");
  }
}

function resetPreview() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }

  previewImage.src = "";
  previewImage.classList.add("hidden");
  previewPlaceholder.classList.remove("hidden");
}

function resetResults() {
  resultBadge.textContent = "No result yet";
  resultBadge.className = "result-badge";
  predictedLabel.textContent = "Upload an image to get started";
  resultSummary.textContent =
    "The classifier result, summary, and top prediction scores will appear here.";
  confidenceValue.textContent = "-";
  confidenceBar.style.width = "0%";
  recommendationText.textContent =
    "A short recommendation will appear after the model classifies the leaf.";
  topPredictions.innerHTML =
    '<li class="prediction-empty">No predictions available yet.</li>';
}

function clearSelection() {
  selectedFile = null;
  fileInput.value = "";
  fileMeta.textContent = "";
  fileMeta.classList.add("hidden");
  analyzeButton.disabled = true;
  clearButton.classList.add("hidden");
  setStatus(
    "Waiting for an image. Supported inputs include JPG, JPEG, PNG, and similar image files."
  );
  resetPreview();
  resetResults();
}

function renderPreview(file) {
  resetPreview();
  previewUrl = URL.createObjectURL(file);
  previewImage.src = previewUrl;
  previewImage.classList.remove("hidden");
  previewPlaceholder.classList.add("hidden");
}

function handleFile(file) {
  if (!file) {
    return;
  }

  if (!file.type.startsWith("image/")) {
    setStatus("Please choose a valid image file.", "error");
    return;
  }

  selectedFile = file;
  analyzeButton.disabled = false;
  clearButton.classList.remove("hidden");
  fileMeta.classList.remove("hidden");
  fileMeta.textContent = `${file.name} • ${bytesToSize(file.size)}`;
  setStatus("Image selected. Click Analyze leaf to run the model.");
  renderPreview(file);
  resetResults();
}

async function analyzeImage() {
  if (!selectedFile) {
    setStatus("Please choose an image before running prediction.", "error");
    return;
  }

  analyzeButton.disabled = true;
  analyzeButton.textContent = "Analyzing...";
  setStatus("Running the trained checkpoint on your image...");

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });

    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Prediction failed.");
    }

    renderPrediction(payload);
    setStatus("Prediction complete.", "success");
  } catch (error) {
    resetResults();
    setStatus(error.message || "Prediction failed.", "error");
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analyze leaf";
  }
}

function renderPrediction(result) {
  resultBadge.textContent =
    result.status === "healthy" ? "Healthy leaf" : "Disease detected";
  resultBadge.className = `result-badge ${result.status}`;
  predictedLabel.textContent = result.display_name;
  resultSummary.textContent = result.summary;
  confidenceValue.textContent = `${result.confidence_percent.toFixed(2)}%`;
  confidenceBar.style.width = `${Math.max(result.confidence_percent, 2)}%`;
  recommendationText.textContent = result.recommendation;

  topPredictions.innerHTML = "";
  result.top_predictions.forEach((item) => {
    const listItem = document.createElement("li");
    listItem.innerHTML = `
      <span class="prediction-label">${item.display_name}</span>
      <span class="prediction-value">${item.confidence_percent.toFixed(2)}%</span>
    `;
    topPredictions.appendChild(listItem);
  });
}

async function loadClasses() {
  try {
    const response = await fetch("/api/classes");
    const payload = await response.json();

    classList.innerHTML = "";
    payload.classes.forEach((item) => {
      const pill = document.createElement("span");
      pill.className = "class-pill";
      pill.textContent = item.display_name;
      classList.appendChild(pill);
    });
  } catch (error) {
    classList.innerHTML =
      '<span class="class-pill muted">Unable to load classes.</span>';
  }
}

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("active");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("active");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("active");
  const [file] = event.dataTransfer.files;
  handleFile(file);
});

fileInput.addEventListener("change", (event) => {
  const [file] = event.target.files;
  handleFile(file);
});

analyzeButton.addEventListener("click", analyzeImage);
clearButton.addEventListener("click", clearSelection);

window.addEventListener("beforeunload", resetPreview);

loadClasses();
resetResults();
