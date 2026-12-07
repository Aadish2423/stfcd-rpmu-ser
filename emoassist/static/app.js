"use strict";

// Clips are decoded in the browser and sent as 16 kHz mono WAV, so any format the browser can
// play works without server-side codecs.
const TARGET_RATE = 16000;
const MAX_RECORD_SECONDS = 15;
const MAX_CLIP_SECONDS = 20;
const EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"];

const $ = (id) => document.getElementById(id);
const els = {
  status: $("status"), statusText: document.querySelector("#status .status-text"), provider: $("provider"),
  tabs: { record: $("tab-record"), upload: $("tab-upload"), samples: $("tab-samples") },
  panels: { record: $("panel-record"), upload: $("panel-upload"), samples: $("panel-samples") },
  recordBtn: $("record-btn"), recordTime: $("record-time"), scope: $("scope"),
  dropzone: $("dropzone"), fileInput: $("file-input"), samples: $("samples"),
  preview: $("preview"), clipName: $("clip-name"), clipMeta: $("clip-meta"), player: $("player"), clearBtn: $("clear-btn"),
  sendBtn: $("send-btn"), error: $("error"),
  heardEmpty: $("heard-empty"), heard: $("heard"), transcript: $("transcript"), timing: $("timing"),
  emoChip: $("emo-chip"), emoLabel: $("emo-label"), emoConf: $("emo-conf"), emoSub: $("emo-sub"),
  lowConf: $("low-conf"), bars: $("bars"),
  columns: $("columns"), threads: { standard: $("thread-standard"), emotion: $("thread-emotion") },
  playBoth: $("play-both"), resetBtn: $("reset-btn"),
};

const sessionId = sessionStorage.getItem("emoassist-session") || crypto.randomUUID();
sessionStorage.setItem("emoassist-session", sessionId);

let config = null;
let clip = null;       // { wav: Blob, name, seconds }
let recorder = null;
let busy = false;
let lastReplies = [];  // play-both queue: [{ mode, reply }]
const player = new Audio();
let playingBtn = null;

const color = (name) => `var(--emo-${name})`;
const pct = (p) => `${(p * 100).toFixed(0)}%`;
const signed = (n) => `${n > 0 ? "+" : n < 0 ? "−" : "±"}${Math.abs(n)}%`;
const currentMode = () => document.querySelector('input[name="mode"]:checked').value;

// ------------------------------------------------------------------ config / status
async function loadConfig() {
  try {
    const response = await fetch("/api/config");
    config = await response.json();
  } catch (_) {
    setStatus("loading", "Starting server…");
    return setTimeout(loadConfig, 1500);
  }
  if (config.error) return setStatus("error", "Model loading failed");
  renderProviders();
  renderSamples();
  if (!config.ready) {
    setStatus("loading", "Loading Whisper and SER models…");
    return setTimeout(loadConfig, 1500);
  }
  setStatus("ready", "Ready");
  updateSendButton();
}

function setStatus(kind, text) {
  els.status.className = `status status-${kind}`;
  els.statusText.textContent = text;
}

function renderProviders() {
  if (els.provider.options.length) return;
  for (const p of config.providers) {
    const option = new Option(p.available ? p.label : `${p.label} (not set up)`, p.id);
    option.disabled = !p.available;
    els.provider.add(option);
  }
  els.provider.value = config.default_provider;
}

function renderSamples() {
  if (els.samples.childElementCount || !config.samples.length) return;
  els.samples.replaceChildren(...config.samples.map((sample) => {
    const button = document.createElement("button");
    button.className = "sample";
    button.innerHTML = `<i style="background:${color(sample.emotion)}"></i>${sample.emotion}`;
    button.addEventListener("click", async () => {
      document.querySelectorAll(".sample").forEach((b) => b.classList.remove("active"));
      button.classList.add("active");
      const blob = await (await fetch(sample.url)).blob();
      await setClip(blob, `Sample · acted ${sample.emotion}`);
    });
    return button;
  }));
}

// ------------------------------------------------------------------ tabs
function selectTab(which) {
  for (const [name, tab] of Object.entries(els.tabs)) {
    tab.setAttribute("aria-selected", String(name === which));
    els.panels[name].hidden = name !== which;
  }
}
for (const [name, tab] of Object.entries(els.tabs)) tab.addEventListener("click", () => selectTab(name));

// ------------------------------------------------------------------ audio input
async function toWav16k(blob) {
  const context = new (window.AudioContext || window.webkitAudioContext)();
  let decoded;
  try {
    decoded = await context.decodeAudioData(await blob.arrayBuffer());
  } catch (_) {
    throw new Error("This file could not be decoded. Try a WAV or MP3 file.");
  } finally {
    context.close();
  }
  if (decoded.duration > MAX_CLIP_SECONDS) {
    throw new Error(`Clip is ${decoded.duration.toFixed(0)} s long. Please use clips under ${MAX_CLIP_SECONDS} s.`);
  }
  const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * TARGET_RATE), TARGET_RATE);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();
  return { wav: encodeWav(rendered.getChannelData(0), TARGET_RATE), seconds: decoded.duration };
}

function encodeWav(samples, rate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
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
    els.clipMeta.textContent = `${seconds.toFixed(1)} s`;
    els.preview.hidden = false;
  } catch (error) {
    clearClip();
    showError(error.message);
  }
  updateSendButton();
}

function clearClip() {
  clip = null;
  if (els.player.src) URL.revokeObjectURL(els.player.src);
  els.player.removeAttribute("src");
  els.preview.hidden = true;
  els.fileInput.value = "";
  document.querySelectorAll(".sample").forEach((b) => b.classList.remove("active"));
  updateSendButton();
}
els.clearBtn.addEventListener("click", clearClip);

async function startRecording() {
  hideError();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false } });
  } catch (_) {
    return showError("Microphone access was blocked. Allow it in your browser, or use Upload instead.");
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
  recorder = { media, analyser, started: performance.now(), frame: 0 };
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
  els.recordTime.textContent = "Tap to record again";
  els.scope.getContext("2d").clearRect(0, 0, els.scope.width, els.scope.height);
}

function drawScope() {
  if (!recorder) return;
  const elapsed = (performance.now() - recorder.started) / 1000;
  els.recordTime.textContent = `Recording… ${elapsed.toFixed(1)} s (tap to stop)`;
  if (elapsed >= MAX_RECORD_SECONDS) return stopRecording();
  const canvas = els.scope;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * ratio;
  canvas.height = canvas.clientHeight * ratio;
  const ctx = canvas.getContext("2d");
  const data = new Uint8Array(recorder.analyser.fftSize);
  recorder.analyser.getByteTimeDomainData(data);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 2 * ratio;
  ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--danger").trim();
  ctx.beginPath();
  data.forEach((v, i) => {
    const x = (i / (data.length - 1)) * canvas.width;
    const y = (v / 255) * canvas.height;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  recorder.frame = requestAnimationFrame(drawScope);
}

els.recordBtn.addEventListener("click", () => (recorder ? stopRecording() : startRecording()));
if (!navigator.mediaDevices || !window.MediaRecorder) {
  els.recordBtn.disabled = true;
  els.recordTime.textContent = "Recording is not supported in this browser";
}

els.fileInput.addEventListener("change", () => els.fileInput.files[0] && setClip(els.fileInput.files[0], els.fileInput.files[0].name));
["dragenter", "dragover"].forEach((t) => els.dropzone.addEventListener(t, (e) => { e.preventDefault(); els.dropzone.classList.add("dragover"); }));
["dragleave", "drop"].forEach((t) => els.dropzone.addEventListener(t, () => els.dropzone.classList.remove("dragover")));
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (file) setClip(file, file.name);
});

// ------------------------------------------------------------------ modes / layout
function modesFor(mode) { return mode === "compare" ? ["standard", "emotion"] : [mode]; }

function applyLayout() {
  const visible = modesFor(currentMode());
  els.columns.querySelectorAll(".column").forEach((col) => { col.hidden = !visible.includes(col.dataset.mode); });
  els.columns.classList.toggle("single", visible.length === 1);
}
document.querySelectorAll('input[name="mode"]').forEach((input) => input.addEventListener("change", applyLayout));

// ------------------------------------------------------------------ send a turn
function updateSendButton() {
  els.sendBtn.disabled = !(clip && config && config.ready) || busy;
  els.sendBtn.querySelector(".btn-label").textContent =
    busy ? "Listening and thinking…" : config && config.ready ? "Send to assistant" : "Waiting for models…";
}

els.sendBtn.addEventListener("click", async () => {
  if (!clip || busy) return;
  hideError();
  stopAudio();
  busy = true;
  els.sendBtn.classList.add("busy");
  updateSendButton();
  const mode = currentMode();
  const pending = modesFor(mode).map((m) => addPending(m));
  try {
    const form = new FormData();
    form.append("audio", clip.wav, "clip.wav");
    form.append("mode", mode);
    form.append("session_id", sessionId);
    form.append("provider", els.provider.value);
    const response = await fetch("/api/turn", { method: "POST", body: form });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.detail || `Server error (${response.status}).`);
    pending.forEach((p) => p.remove());
    renderHeard(body);
    lastReplies = [];
    for (const [m, reply] of Object.entries(body.responses)) {
      addTurn(m, body, reply);
      lastReplies.push({ mode: m, reply });
    }
    els.playBoth.hidden = lastReplies.length < 2;
    if (lastReplies.length === 1) speak(lastReplies[0].reply, findPlayButton(lastReplies[0].mode));
  } catch (error) {
    pending.forEach((p) => p.remove());
    showError(error.message || "Something went wrong.");
  } finally {
    busy = false;
    els.sendBtn.classList.remove("busy");
    updateSendButton();
  }
});

function clearEmpty(thread) { thread.querySelector(".empty")?.remove(); }

function addPending(mode) {
  const thread = els.threads[mode];
  clearEmpty(thread);
  const node = document.createElement("div");
  node.className = "msg bot";
  node.innerHTML = `<div class="bubble thinking" aria-label="Thinking"><span></span><span></span><span></span></div>`;
  thread.append(node);
  thread.scrollTop = thread.scrollHeight;
  return node;
}

function addTurn(mode, body, reply) {
  const thread = els.threads[mode];
  clearEmpty(thread);
  const e = body.emotion;

  const user = document.createElement("div");
  user.className = "msg user";
  user.innerHTML = `<div class="bubble"></div><div class="meta"></div>`;
  user.querySelector(".bubble").textContent = body.transcript;
  const userMeta = user.querySelector(".meta");
  if (mode === "emotion") {
    userMeta.innerHTML = e.low_confidence
      ? `<span class="tag warn">Tone uncertain (${e.label} ${pct(e.confidence)})</span>`
      : `<span class="tag"><i style="background:${color(e.label)}"></i>Sounded ${e.label} · ${pct(e.confidence)}</span>`;
  } else {
    userMeta.innerHTML = `<span class="muted">Emotion not used</span>`;
  }

  const d = reply.delivery;
  const bot = document.createElement("div");
  bot.className = "msg bot";
  bot.innerHTML = `
    <div class="bubble"></div>
    <div class="meta">
      <button class="play-btn" data-mode="${mode}"><svg viewBox="0 0 12 12"><path d="M2 1l9 5-9 5z"/></svg><span>Play</span></button>
      ${mode === "emotion" ? `<span class="tag style">${d.name}</span>` : `<span class="tag">neutral voice</span>`}
      <span class="tag">rate ${signed(d.rate)} · pitch ${signed(d.pitch)}</span>
      <span class="muted">${reply.timing_seconds.llm.toFixed(1)} s</span>
    </div>
    <details class="prompt"><summary>Prompt sent to the LLM</summary><pre></pre></details>`;
  bot.querySelector(".bubble").textContent = reply.text;
  bot.querySelector("pre").textContent =
    `SYSTEM\n${reply.prompt.system}\n\nUSER (after ${reply.prompt.history_turns} earlier turn${reply.prompt.history_turns === 1 ? "" : "s"})\n${reply.prompt.user}`;
  const button = bot.querySelector(".play-btn");
  button.addEventListener("click", () => (playingBtn === button ? stopAudio() : speak(reply, button)));

  thread.append(user, bot);
  thread.scrollTop = thread.scrollHeight;
}

function findPlayButton(mode) {
  const buttons = els.threads[mode].querySelectorAll(".play-btn");
  return buttons[buttons.length - 1];
}

// ------------------------------------------------------------------ speech output
function stopAudio() {
  player.pause();
  player.onended = null;
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  if (playingBtn) {
    playingBtn.classList.remove("playing");
    playingBtn.querySelector("span").textContent = "Play";
  }
  playingBtn = null;
}

function speak(reply, button, onDone) {
  stopAudio();
  playingBtn = button || null;
  if (button) {
    button.classList.add("playing");
    button.querySelector("span").textContent = "Stop";
  }
  const done = () => {
    if (button) { button.classList.remove("playing"); button.querySelector("span").textContent = "Play"; }
    playingBtn = null;
    if (onDone) onDone();
  };
  if (reply.audio_url) {
    player.src = reply.audio_url;
    player.onended = done;
    player.play().catch(done);
  } else if ("speechSynthesis" in window) {
    // Browser fallback when the server has no TTS engine: same emotional rate and pitch.
    const utterance = new SpeechSynthesisUtterance(reply.text);
    utterance.rate = 1 + reply.delivery.rate / 100;
    utterance.pitch = 1 + reply.delivery.pitch / 100;
    utterance.onend = done;
    speechSynthesis.speak(utterance);
  } else {
    done();
  }
}

els.playBoth.addEventListener("click", () => {
  const queue = [...lastReplies];
  const next = () => {
    const item = queue.shift();
    if (item) speak(item.reply, findPlayButton(item.mode), next);
  };
  next();
});

// ------------------------------------------------------------------ heard card
function renderHeard(body) {
  const e = body.emotion;
  els.heardEmpty.hidden = true;
  els.heard.hidden = false;
  els.transcript.textContent = `“${body.transcript}”`;
  els.emoChip.style.background = color(e.label);
  els.emoLabel.textContent = e.label;
  els.emoConf.textContent = pct(e.confidence);
  els.emoSub.textContent = `Runner-up: ${e.runner_up.label} (${pct(e.runner_up.probability)})` +
    (e.members_agree ? "" : " · ensemble members disagree");
  els.lowConf.hidden = !e.low_confidence;
  const t = body.timing_seconds;
  els.timing.textContent = `Whisper ${t.speech_to_text.toFixed(1)} s · SER ${t.emotion_recognition.toFixed(1)} s · total ${t.total.toFixed(1)} s`;

  const sorted = EMOTIONS.map((name) => [name, e.probabilities[name]]).sort((a, b) => b[1] - a[1]);
  els.bars.replaceChildren(...sorted.map(([name, p], index) => {
    const row = document.createElement("li");
    row.className = `bar-row${index === 0 ? " top" : ""}`;
    row.innerHTML = `<span class="bar-label"><i style="background:${color(name)}"></i>${name}</span>
      <span class="bar-track"><span class="bar-fill" style="background:${color(name)}"></span></span>
      <span class="bar-value">${(p * 100).toFixed(1)}%</span>`;
    requestAnimationFrame(() => { row.querySelector(".bar-fill").style.width = `${Math.max(p * 100, 0.6)}%`; });
    return row;
  }));
}

// ------------------------------------------------------------------ reset / errors
els.resetBtn.addEventListener("click", async () => {
  stopAudio();
  const form = new FormData();
  form.append("session_id", sessionId);
  await fetch("/api/reset", { method: "POST", body: form }).catch(() => {});
  for (const thread of Object.values(els.threads)) thread.innerHTML = `<p class="empty muted">No messages yet.</p>`;
  lastReplies = [];
  els.playBoth.hidden = true;
});

function showError(message) { els.error.textContent = message; els.error.hidden = false; }
function hideError() { els.error.hidden = true; }

applyLayout();
updateSendButton();
loadConfig();
