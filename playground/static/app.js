"use strict";

// All state lives in memory only (spec §5): nothing goes to disk or browser storage.

const DEFAULTS = Object.freeze({
  systemPrompt: "",
  temperature: 0.7,
  max_tokens: 512,
  top_p: 0.95,
  stream: true,
  seed: "",
  stop: "",
  frequency_penalty: 0.0,
  presence_penalty: 0.0,
});

const SLIDERS = [
  { key: "temperature", label: "Temperature", min: 0, max: 2, step: 0.05, group: "core-params" },
  { key: "max_tokens", label: "Max Tokens", min: 1, max: 4096, step: 1, integer: true, group: "core-params" },
  // top_p = 0 is rejected by vLLM ("must be in (0, 1]"), so the minimum is 0.05.
  { key: "top_p", label: "Top-P", min: 0.05, max: 1, step: 0.05, group: "core-params" },
  { key: "frequency_penalty", label: "Frequency Penalty", min: -2, max: 2, step: 0.1, group: "advanced-params" },
  { key: "presence_penalty", label: "Presence Penalty", min: -2, max: 2, step: 0.1, group: "advanced-params" },
];

const state = {
  mode: "chat", // "chat" | "complete"
  raw: false,
  model: null,
  params: { ...DEFAULTS },
  messages: [], // chat history: { role, content }
  complete: null, // { prompt, output, pending }
  controller: null, // AbortController of the in-flight request
  last: null, // { request, responseText, meta } for the Raw view
};

const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ helpers

class EngineError extends Error {
  constructor(status, message) {
    super(status ? `HTTP ${status}: ${message}` : message);
    this.name = "EngineError";
    this.status = status;
  }
}

function extractErrorMessage(text) {
  try {
    const data = JSON.parse(text);
    const err = data.error;
    if (err && typeof err === "object" && err.message) return err.message;
    if (typeof err === "string") return err;
    if (data.message) return data.message;
    if (data.detail) return typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
  } catch {
    // not JSON
  }
  return (text || "").trim().slice(0, 500) || "(empty response)";
}

// Split on unescaped commas; supports \n, \t, \, and \\ escapes.
function parseStop(text) {
  const segments = [];
  let cur = "";
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === "\\" && i + 1 < text.length) {
      cur += c + text[++i];
    } else if (c === ",") {
      segments.push(cur);
      cur = "";
    } else {
      cur += c;
    }
  }
  segments.push(cur);
  const unescape = (s) =>
    s.replace(/\\(.)/g, (_, ch) => (ch === "n" ? "\n" : ch === "t" ? "\t" : ch));
  return segments.map((s) => unescape(s.trim())).filter((s) => s !== "");
}

function fmtMs(ms) {
  return ms == null ? "—" : `${Math.round(ms)} ms`;
}

// --------------------------------------------------------------- rendering

let renderQueued = false;
function scheduleRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    render();
  });
}

function render() {
  renderMode();
  renderChat();
  renderComplete();
  renderRaw();
}

function renderMode() {
  const chat = state.mode === "chat";
  $("mode-chat").classList.toggle("active", chat);
  $("mode-complete").classList.toggle("active", !chat);
  $("chat-thread").hidden = !chat;
  $("complete-output").hidden = chat;
  $("polished-view").hidden = state.raw;
  $("raw-view").hidden = !state.raw;
  $("raw-toggle").setAttribute("aria-pressed", String(state.raw));
  $("system-prompt").disabled = !chat;
  $("system-prompt").closest(".field").classList.toggle("disabled", !chat);
  $("prompt").placeholder = chat
    ? "Type a message… (Enter to send, Shift+Enter for newline)"
    : "Enter a raw prompt to continue… (Enter to send, Shift+Enter for newline)";

  const busy = state.controller !== null;
  $("send-btn").disabled = busy || !state.model;
  $("stop-btn").disabled = !busy;
  $("clear-btn").disabled = busy;
  $("mode-chat").disabled = busy;
  $("mode-complete").disabled = busy;
}

function nearBottom(el) {
  return el.scrollHeight - el.scrollTop - el.clientHeight < 60;
}

function renderChat() {
  const thread = $("chat-thread");
  const view = $("polished-view");
  const stick = nearBottom(view);
  thread.replaceChildren();
  if (state.messages.length === 0) {
    const p = document.createElement("p");
    p.className = "placeholder";
    p.textContent = "Start a conversation below.";
    thread.append(p);
    return;
  }
  for (const m of state.messages) {
    const div = document.createElement("div");
    div.className = `msg ${m.role}${m.pending ? " pending" : ""}`;
    const role = document.createElement("span");
    role.className = "role";
    role.textContent = m.role;
    const body = document.createElement("span");
    body.className = "body";
    body.textContent = m.content;
    div.append(role, body);
    thread.append(div);
  }
  if (stick) view.scrollTop = view.scrollHeight;
}

function renderComplete() {
  const out = $("complete-output");
  const view = $("polished-view");
  const stick = nearBottom(view);
  out.replaceChildren();
  if (!state.complete) {
    const p = document.createElement("p");
    p.className = "placeholder";
    p.textContent = "Enter a prompt below; the model's continuation appears here.";
    out.append(p);
    return;
  }
  const echo = document.createElement("span");
  echo.className = "prompt-echo";
  echo.textContent = state.complete.prompt;
  const gen = document.createElement("span");
  gen.className = `gen${state.complete.pending ? " pending" : ""}`;
  gen.textContent = state.complete.output;
  out.append(echo, gen);
  if (stick) view.scrollTop = view.scrollHeight;
}

function renderRaw() {
  if (!state.raw) return;
  const last = state.last;
  $("raw-request").textContent = last ? JSON.stringify(last.request, null, 2) : "(no request yet)";
  $("raw-response").textContent = last ? last.responseText : "";
  $("raw-meta").textContent = last ? JSON.stringify(last.meta, null, 2) : "";
}

function renderTelemetry(t) {
  $("t-ttft").textContent = t ? fmtMs(t.ttft_ms) : "—";
  $("t-speed").textContent =
    t && t.tokens_per_s != null ? `${t.approx ? "~" : ""}${t.tokens_per_s.toFixed(1)} tok/s` : "—";
  const u = t && t.usage;
  $("t-tokens").textContent =
    u && (u.prompt_tokens != null || u.completion_tokens != null)
      ? `${u.prompt_tokens ?? "?"} / ${u.completion_tokens ?? "?"}`
      : "—";
}

function showError(msg) {
  const el = $("error-banner");
  el.textContent = msg;
  el.hidden = false;
}

function hideError() {
  $("error-banner").hidden = true;
}

function setStatus(kind, text) {
  $("status-dot").className = `dot ${kind}`;
  $("model-name").textContent = text;
}

// ---------------------------------------------------------------- sidebar

function buildSliders() {
  for (const s of SLIDERS) {
    const row = document.createElement("div");
    row.className = "param";

    const head = document.createElement("div");
    head.className = "param-head";
    const label = document.createElement("label");
    label.htmlFor = `num-${s.key}`;
    label.textContent = s.label;
    const num = document.createElement("input");
    num.type = "number";
    num.id = `num-${s.key}`;
    head.append(label, num);

    const range = document.createElement("input");
    range.type = "range";
    range.id = `range-${s.key}`;
    range.setAttribute("aria-label", s.label);

    for (const el of [num, range]) {
      el.min = String(s.min);
      el.max = String(s.max);
      el.step = String(s.step);
    }
    range.addEventListener("input", () => setParam(s, range.value));
    num.addEventListener("change", () => setParam(s, num.value));

    row.append(head, range);
    $(s.group).append(row);
  }
}

function setParam(s, raw) {
  let v = Number(raw);
  if (raw === "" || !Number.isFinite(v)) v = DEFAULTS[s.key];
  v = Math.min(s.max, Math.max(s.min, v));
  v = s.integer ? Math.round(v) : Number(v.toFixed(2));
  state.params[s.key] = v;
  $(`num-${s.key}`).value = String(v);
  $(`range-${s.key}`).value = String(v);
}

function syncSidebar() {
  for (const s of SLIDERS) setParam(s, state.params[s.key]);
  $("system-prompt").value = state.params.systemPrompt;
  $("stream").checked = state.params.stream;
  $("seed").value = state.params.seed;
  $("stop").value = state.params.stop;
}

// ----------------------------------------------------------------- engine

async function loadConfig() {
  try {
    const r = await fetch("/api/config");
    const d = await r.json();
    $("engine-url").textContent = d.engine_url;
  } catch {
    $("engine-url").textContent = "(unknown engine)";
  }
}

async function refreshModels() {
  setStatus("loading", "checking…");
  $("refresh-btn").disabled = true;
  try {
    const r = await fetch("/api/models");
    const text = await r.text();
    if (!r.ok) throw new EngineError(r.status, extractErrorMessage(text));
    const d = JSON.parse(text);
    const id = d && Array.isArray(d.data) && d.data[0] && d.data[0].id;
    if (!id) throw new EngineError(null, "Engine returned no models");
    state.model = id;
    setStatus("ok", id);
    hideError();
  } catch (err) {
    state.model = null;
    setStatus("error", "no model");
    showError(`Model discovery failed. ${err.message}`);
  } finally {
    $("refresh-btn").disabled = false;
    render();
  }
}

function buildPayload(promptText) {
  const p = state.params;
  const body = { model: state.model };
  if (state.mode === "chat") {
    const messages = [];
    if (p.systemPrompt.trim()) messages.push({ role: "system", content: p.systemPrompt });
    for (const m of state.messages) messages.push({ role: m.role, content: m.content });
    body.messages = messages;
  } else {
    body.prompt = promptText;
  }
  body.temperature = p.temperature;
  body.top_p = p.top_p;
  body.max_tokens = p.max_tokens;
  body.frequency_penalty = p.frequency_penalty;
  body.presence_penalty = p.presence_penalty;

  const seed = p.seed.trim();
  if (seed !== "") {
    if (!/^-?\d+$/.test(seed)) throw new Error("Seed must be an integer (or empty).");
    body.seed = Number.parseInt(seed, 10);
  }
  const stop = parseStop(p.stop);
  if (stop.length) body.stop = stop;

  body.stream = p.stream;
  // Engines only report usage in a stream when asked to.
  if (p.stream) body.stream_options = { include_usage: true };
  return body;
}

// Reads an SSE response; calls onRaw with every decoded text chunk and
// onData with every parsed `data:` JSON object. Stops at `data: [DONE]`.
async function readSSE(resp, onRaw, onData) {
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const text = decoder.decode(value, { stream: true });
    onRaw(text);
    buf += text;
    let idx;
    while ((idx = buf.indexOf("\n")) >= 0) {
      let line = buf.slice(0, idx);
      buf = buf.slice(idx + 1);
      if (line.endsWith("\r")) line = line.slice(0, -1);
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") return;
      if (!payload) continue;
      let data;
      try {
        data = JSON.parse(payload);
      } catch {
        continue;
      }
      onData(data);
    }
  }
}

function chunkError(data) {
  if (!data || !data.error) return null;
  const e = data.error;
  return new EngineError(null, typeof e === "string" ? e : e.message || JSON.stringify(e));
}

async function send() {
  if (state.controller) return;
  const promptEl = $("prompt");
  const text = promptEl.value;
  if (!text.trim()) return;
  if (!state.model) {
    showError("No model available. Is the engine running? Click Refresh.");
    return;
  }
  hideError();

  const chat = state.mode === "chat";
  let body;
  let assistant = null;
  try {
    if (chat) {
      state.messages.push({ role: "user", content: text });
      body = buildPayload(text);
      assistant = { role: "assistant", content: "", pending: true };
      state.messages.push(assistant);
      promptEl.value = "";
    } else {
      body = buildPayload(text);
      state.complete = { prompt: text, output: "", pending: true };
    }
  } catch (err) {
    if (chat) state.messages.pop();
    showError(err.message);
    return;
  }

  const endpoint = chat ? "/api/chat/completions" : "/api/completions";
  const rec = { request: body, responseText: "", meta: { endpoint, status: "pending" } };
  state.last = rec;
  state.controller = new AbortController();
  renderTelemetry(null);
  render();

  const t0 = performance.now();
  const startedAt = new Date().toISOString();
  let tFirst = null;
  let usage = null;
  let finishReason = null;
  let chunks = 0;
  let status = null;
  let output = "";
  let error = null;
  let aborted = false;

  const onDelta = (s) => {
    if (!s) return;
    if (tFirst === null) tFirst = performance.now();
    chunks += 1;
    output += s;
    if (chat) assistant.content = output;
    else state.complete.output = output;
    scheduleRender();
  };
  const onChoice = (choice) => {
    if (!choice) return;
    onDelta(chat ? (choice.delta && choice.delta.content) || (choice.message && choice.message.content) : choice.text);
    if (choice.finish_reason) finishReason = choice.finish_reason;
  };

  try {
    const resp = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: state.controller.signal,
    });
    status = resp.status;
    const ctype = resp.headers.get("Content-Type") || "";
    if (!resp.ok) {
      rec.responseText = await resp.text();
      throw new EngineError(status, extractErrorMessage(rec.responseText));
    }
    if (body.stream && ctype.includes("text/event-stream")) {
      await readSSE(
        resp,
        (raw) => {
          rec.responseText += raw;
          if (state.raw) scheduleRender();
        },
        (data) => {
          const e = chunkError(data);
          if (e) throw e;
          if (data.usage) usage = data.usage;
          if (Array.isArray(data.choices)) onChoice(data.choices[0]);
        },
      );
    } else {
      rec.responseText = await resp.text();
      let data;
      try {
        data = JSON.parse(rec.responseText);
      } catch {
        throw new EngineError(status, "Engine returned a non-JSON response");
      }
      const e = chunkError(data);
      if (e) throw e;
      usage = data.usage || null;
      if (Array.isArray(data.choices)) onChoice(data.choices[0]);
    }
  } catch (err) {
    if (err.name === "AbortError") aborted = true;
    else {
      error = err;
      state.controller.abort(); // drop any still-open stream
    }
  }

  const tEnd = performance.now();
  state.controller = null;

  // Telemetry. Streaming: TTFT = request start -> first non-empty token;
  // speed = (completion_tokens - 1) / (last token - first token).
  // Non-streaming: TTFT is not observable; speed = completion_tokens / total time.
  const completion = usage && usage.completion_tokens != null ? usage.completion_tokens : null;
  const approx = completion == null;
  const nTokens = approx ? chunks : completion;
  let ttft = null;
  let tps = null;
  if (body.stream && tFirst !== null) {
    ttft = tFirst - t0;
    const genMs = tEnd - tFirst;
    if (nTokens > 1 && genMs > 0) tps = (nTokens - 1) / (genMs / 1000);
  } else if (!body.stream && nTokens > 0) {
    tps = nTokens / ((tEnd - t0) / 1000);
  }
  const telemetry = { ttft_ms: ttft, tokens_per_s: tps, approx, usage };
  renderTelemetry(telemetry);

  rec.meta = {
    endpoint,
    status,
    stream: body.stream,
    started_at: startedAt,
    ttft_ms: ttft == null ? null : Math.round(ttft),
    total_ms: Math.round(tEnd - t0),
    tokens_per_s: tps == null ? null : Number(tps.toFixed(2)),
    tokens_per_s_is_estimate: approx,
    content_chunks: chunks,
    finish_reason: finishReason,
    usage,
    aborted,
    error: error ? error.message : null,
  };

  if (chat) {
    assistant.pending = false;
    if (error && !output) {
      // Drop the failed turn and give the prompt back so it can be retried.
      state.messages.splice(-2, 2);
      promptEl.value = text;
    }
  } else {
    state.complete.pending = false;
  }
  if (error) showError(error.message);
  render();
}

// ------------------------------------------------------------------ events

function setMode(mode) {
  if (state.controller || state.mode === mode) return;
  state.mode = mode;
  hideError();
  render();
}

function clearWorkspace() {
  if (state.controller) return;
  if (state.mode === "chat") state.messages = [];
  else {
    state.complete = null;
    $("prompt").value = "";
  }
  state.last = null;
  renderTelemetry(null);
  hideError();
  render();
}

function init() {
  buildSliders();
  syncSidebar();

  $("mode-chat").addEventListener("click", () => setMode("chat"));
  $("mode-complete").addEventListener("click", () => setMode("complete"));
  $("raw-toggle").addEventListener("click", () => {
    state.raw = !state.raw;
    render();
  });
  $("refresh-btn").addEventListener("click", refreshModels);
  $("clear-btn").addEventListener("click", clearWorkspace);
  $("stop-btn").addEventListener("click", () => state.controller && state.controller.abort());
  $("composer").addEventListener("submit", (e) => {
    e.preventDefault();
    send();
  });
  $("prompt").addEventListener("keydown", (e) => {
    // Ignore Enter while an IME (e.g. Korean/Japanese) composition is active.
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      send();
    }
  });

  $("system-prompt").addEventListener("input", (e) => (state.params.systemPrompt = e.target.value));
  $("stream").addEventListener("change", (e) => (state.params.stream = e.target.checked));
  $("seed").addEventListener("input", (e) => (state.params.seed = e.target.value));
  $("stop").addEventListener("input", (e) => (state.params.stop = e.target.value));
  $("reset-btn").addEventListener("click", () => {
    state.params = { ...DEFAULTS };
    syncSidebar();
  });

  render();
  loadConfig();
  refreshModels();
}

document.addEventListener("DOMContentLoaded", init);
