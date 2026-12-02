"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("upload");
const picker = byId("file");
const dropArea = byId("drop-area");
const preview = byId("preview");
const analyze = byId("analyze");
const errorMessage = byId("error");
const output = byId("output");
const verdict = byId("verdict");
let selectedFile = null;
let previewUrl = null;

function displayError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = !message;
}

function clearOutput(message) {
  verdict.textContent = message;
  delete output.dataset.tone;
  for (const id of ["score-panel", "details", "note"]) {
    byId(id).hidden = true;
  }
}

function chooseFile(file) {
  if (!file || analyze.dataset.busy) return;
  if (!/\.mp4$/i.test(file.name) || !file.size || file.size > 100 * 1024 * 1024) {
    displayError("Choose a non-empty MP4 video up to 100 MB.");
    return;
  }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  selectedFile = file;
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  preview.hidden = false;
  byId("selected").hidden = false;
  byId("filename").textContent = file.name;
  dropArea.classList.add("compact");
  analyze.disabled = false;
  displayError("");
  clearOutput("Ready to analyze");
}

picker.addEventListener("change", () => {
  chooseFile(picker.files[0]);
  picker.value = "";
});
form.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropArea.classList.add("dragging");
});
form.addEventListener("dragleave", () => dropArea.classList.remove("dragging"));
form.addEventListener("drop", (event) => {
  event.preventDefault();
  dropArea.classList.remove("dragging");
  chooseFile(event.dataTransfer.files[0]);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedFile || analyze.disabled) return;
  analyze.disabled = true;
  analyze.dataset.busy = "true";
  picker.disabled = true;
  analyze.textContent = "Analyzing…";
  clearOutput("Analyzing video…");
  displayError("");

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "video/mp4" },
      body: selectedFile,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The video could not be analyzed.");
    verdict.textContent = data.verdict;
    if (data.score !== null) {
      byId("score").textContent = data.score.toFixed(3);
      byId("meter").value = data.score;
      byId("score-panel").hidden = false;
    }
    if (data.verdict !== "Inconclusive") {
      output.dataset.tone = data.score > 0.5 ? "high" : "low";
    }
    byId("coverage").textContent = `${data.clips_scored} / ${data.clips_sampled}`;
    byId("elapsed").textContent = `${data.seconds.toFixed(2)} s`;
    byId("details").hidden = false;
    byId("note").textContent = data.note || "";
    byId("note").hidden = !data.note;
  } catch (error) {
    clearOutput("Analysis unavailable");
    displayError(error instanceof SyntaxError ? "The server returned an unexpected response." : error.message);
  } finally {
    picker.disabled = false;
    analyze.disabled = false;
    delete analyze.dataset.busy;
    analyze.textContent = "Analyze video";
  }
});
