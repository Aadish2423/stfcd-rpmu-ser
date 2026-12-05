"use strict";

// Every clip is decoded in the browser and sent to the server as 16 kHz mono WAV, so any
// format the browser can play (MP3, M4A, WebM recordings, ...) works without server codecs.
const TARGET_RATE = 16000;
const MAX_RECORD_SECONDS = 15;
const MAX_CLIP_SECONDS = 20;
const EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"];

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), statusText: document.querySelector("#status .status-text"),
  tabRecord: $("tab-record"), tabUpload: $("tab-upload"),
  panelRecord: $("panel-record"), panelUpload: $("panel-upload"),
  recordBtn: $("record-btn"), recordTime: $("record-time"), scope: $("scope"),
  dropzone: $("dropzone"), fileInput: $("file-input"),
  preview: $("preview"), clipName: $("clip-name"), clipMeta: $("clip-meta"), player: $("player"),
  clearBtn: $("clear-btn"), analyzeBtn: $("analyze-btn"), error: $("error"),
  empty: $("empty"), result: $("result"),
  chip: $("headline-chip"), label: $("headline-label"), sub: $("headline-sub"), conf: $("headline-conf"),
  bars: $("bars"), details: $("details-list"),
};

let clip = null;          // { wav: Blob, name: string, seconds: number }
let modelReady = false;
let recorder = null;

const emotionColor = (name) => `var(--emo-${name})`;
const pct = (p) => `${(p * 100).toFixed(1)}%`;

// ------------------------------------------------------------------ status
async function pollHealth() {
  try {
    const response = await fetch("/api/health");
    const body = await response.json();
    if (body.ready) {
      modelReady = true;
      setStatus("ready", "Model ready");
      updateAnalyzeButton();
      return;
    }
  } catch (_) { /* server still starting */ }
  setTimeout(pollHealth, 1500);
}

function setStatus(kind, text) {
  els.status.className = `status status-${kind}`;
  els.statusText.textContent = text;
}

// ------------------------------------------------------------------ tabs
function selectTab(which) {
  const record = which === "record";
  els.tabRecord.setAttribute("aria-selected", String(record));
  els.tabUpload.setAttribute("aria-selected", String(!record));
  els.panelRecord.hidden = !record;
  els.panelUpload.hidden = record;
}
els.tabRecord.addEventListener("click", () => selectTab("record"));
els.tabUpload.addEventListener("click", () => selectTab("upload"));

// ------------------------------------------------------------------ audio helpers
async function toWav16k(blob) {
  const bytes = await blob.arrayBuffer();
  const context = new (window.AudioContext || window.webkitAudioContext)();
  let decoded;
  try {
    decoded = await context.decodeAudioData(bytes);
  } catch (_) {
    throw new Error("This file could not be decoded. Try a WAV or MP3 file.");
  } finally {
    context.close();
  }
  if (decoded.duration > MAX_CLIP_SECONDS) {
    throw new Error(`Clip is ${decoded.duration.toFixed(0)} s long. Please use clips under ${MAX_CLIP_SECONDS} s.`);
  }
  const frames = Math.ceil(decoded.duration * TARGET_RATE);
  const offline = new OfflineAudioContext(1, frames, TARGET_RATE);
  const source = offline.createBufferSource();
  source.buffer = decoded;          // multi-channel input is down-mixed to the mono destination
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();
  return { wav: encodeWav(rendered.getChannelData(0), TARGET_RATE), seconds: decoded.duration };
}

function encodeWav(samples, rate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const write = (offset, text) => [...text].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  write(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); write(8, "WAVE");
  write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); write(36, "data"); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([view], { type: "audio/wav" });
}

async function setClip(blob, name) {
  hideError();
  try {
    const { wav, seconds } = await toWav16k(blob);
    clip = { wav, name, seconds };
    if (els.player.src) URL.revokeObjectURL(els.player.src);
    els.player.src = URL.createObjectURL(wav);
    els.clipName.textContent = name;
    els.clipMeta.textContent = `${seconds.toFixed(1)} s · ready to analyze`;
    els.preview.hidden = false;
  } catch (error) {
    clearClip();
    showError(error.message);
  }
  updateAnalyzeButton();
}

function clearClip() {
  clip = null;
  if (els.player.src) URL.revokeObjectURL(els.player.src);
  els.player.removeAttribute("src");
  els.preview.hidden = true;
  els.fileInput.value = "";
  updateAnalyzeButton();
}
els.clearBtn.addEventListener("click", clearClip);

// ------------------------------------------------------------------ recording
async function startRecording() {
  hideError();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false } });
  } catch (_) {
    showError("Microphone access was blocked. Allow it in your browser, or use Upload instead.");
    return;
  }
  const context = new (window.AudioContext || window.webkitAudioContext)();
  const analyser = context.createAnalyser();
  analyser.fftSize = 2048;
  context.createMediaStreamSource(stream).connect(analyser);
  const chunks = [];
  const media = new MediaRecorder(stream);
  media.ondataavailable = (event) => event.data.size && chunks.push(event.data);
  media.onstop = async () => {
    stream.getTracks().forEach((track) => track.stop());
    context.close();
    const stamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    await setClip(new Blob(chunks, { type: media.mimeType }), `Recording ${stamp}`);
  };
  const started = performance.now();
  recorder = { media, analyser, started, frame: 0 };
  media.start();
  els.recordBtn.classList.add("recording");
  els.recordBtn.setAttribute("aria-label", "Stop recording");
  drawScope();
}

function stopRecording() {
  if (!recorder) return;
  cancelAnimationFrame(recorder.frame);
  recorder.media.stop();
  recorder = null;
  els.recordBtn.classList.remove("recording");
  els.recordBtn.setAttribute("aria-label", "Start recording");
  clearScope();
}

function drawScope() {
  if (!recorder) return;
  const elapsed = (performance.now() - recorder.started) / 1000;
  els.recordTime.textContent = `${elapsed.toFixed(1)} s`;
  if (elapsed >= MAX_RECORD_SECONDS) { stopRecording(); return; }
  const canvas = els.scope;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  const ctx = canvas.getContext("2d");
  const data = new Uint8Array(recorder.analyser.fftSize);
  recorder.analyser.getByteTimeDomainData(data);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 2 * ratio;
  ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--danger").trim() || "#c23b3a";
  ctx.beginPath();
  for (let i = 0; i < data.length; i++) {
    const x = (i / (data.length - 1)) * canvas.width;
    const y = (data[i] / 255) * canvas.height;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }
  ctx.stroke();
  recorder.frame = requestAnimationFrame(drawScope);
}

function clearScope() {
  const ctx = els.scope.getContext("2d");
  ctx.clearRect(0, 0, els.scope.width, els.scope.height);
}

els.recordBtn.addEventListener("click", () => (recorder ? stopRecording() : startRecording()));
if (!navigator.mediaDevices || !window.MediaRecorder) {
  els.recordBtn.disabled = true;
  els.recordTime.textContent = "Recording is not supported in this browser";
}

// ------------------------------------------------------------------ upload
els.fileInput.addEventListener("change", () => {
  const file = els.fileInput.files[0];
  if (file) setClip(file, file.name);
});
["dragenter", "dragover"].forEach((type) => els.dropzone.addEventListener(type, (event) => {
  event.preventDefault();
  els.dropzone.classList.add("dragover");
}));
["dragleave", "drop"].forEach((type) => els.dropzone.addEventListener(type, () => els.dropzone.classList.remove("dragover")));
els.dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  const file = event.dataTransfer.files[0];
  if (file) setClip(file, file.name);
});

// ------------------------------------------------------------------ analyze
function updateAnalyzeButton() {
  els.analyzeBtn.disabled = !(clip && modelReady) || els.analyzeBtn.classList.contains("busy");
  els.analyzeBtn.querySelector(".btn-label").textContent = modelReady ? "Analyze emotion" : "Waiting for model…";
}

els.analyzeBtn.addEventListener("click", async () => {
  if (!clip) return;
  hideError();
  els.analyzeBtn.classList.add("busy");
  els.analyzeBtn.querySelector(".btn-label").textContent = "Analyzing…";
  updateAnalyzeButton();
  try {
    const form = new FormData();
    form.append("audio", clip.wav, "clip.wav");
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.detail || `Server error (${response.status}).`);
    renderResult(body);
  } catch (error) {
    showError(error.message || "Something went wrong.");
  } finally {
    els.analyzeBtn.classList.remove("busy");
    updateAnalyzeButton();
  }
});

function renderResult(r) {
  els.empty.hidden = true;
  els.result.hidden = false;
  els.chip.style.background = emotionColor(r.label);
  els.label.textContent = r.label;
  els.sub.textContent = `Next most likely: ${r.runner_up.label} (${pct(r.runner_up.probability)})`;
  els.conf.textContent = pct(r.confidence);

  const sorted = EMOTIONS.map((name) => [name, r.probabilities[name]]).sort((a, b) => b[1] - a[1]);
  els.bars.replaceChildren(...sorted.map(([name, p], index) => {
    const row = document.createElement("li");
    row.className = `bar-row${index === 0 ? " top" : ""}`;
    row.innerHTML = `
      <span class="bar-label"><i style="background:${emotionColor(name)}"></i>${name}</span>
      <span class="bar-track"><span class="bar-fill" style="background:${emotionColor(name)}"></span></span>
      <span class="bar-value">${pct(p)}</span>`;
    requestAnimationFrame(() => { row.querySelector(".bar-fill").style.width = `${Math.max(p * 100, 0.6)}%`; });
    return row;
  }));

  const g = r.members.global, s = r.members.segmental;
  const rows = [
    ["Clip length", `${r.signal.duration_seconds.toFixed(1)} s`],
    ["Voiced speech", pct(r.signal.voiced_coverage)],
    ["Global model", `${g.label} (${pct(g.probabilities[g.label])})`],
    ["Segmental model", `${s.label} (${pct(s.probabilities[s.label])})`],
    ["Models agree", r.members_agree ? "Yes" : "No, lower certainty"],
    ["Fan-chirp gate", `${g.gates.fan_chirp.toFixed(2)} global · ${s.gates.fan_chirp.toFixed(2)} segmental`],
    ["RQA gate", `${g.gates.rqa.toFixed(2)} global · ${s.gates.rqa.toFixed(2)} segmental`],
    ["Processing time", `${r.timing_seconds.total.toFixed(1)} s`],
  ];
  els.details.replaceChildren(...rows.flatMap(([term, value]) => {
    const dt = document.createElement("dt"); dt.textContent = term;
    const dd = document.createElement("dd"); dd.textContent = value;
    return [dt, dd];
  }));
}

// ------------------------------------------------------------------ errors
function showError(message) { els.error.textContent = message; els.error.hidden = false; }
function hideError() { els.error.hidden = true; }

pollHealth();
updateAnalyzeButton();
