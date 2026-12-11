// Solvmate 3.0 — Zero-dependency interactive browser workbench (pure ES module, 0 npm).
// Main thread hosts solvmate-sketcher + solvent parser in WASM for 60 fps responsiveness;
// Web Worker hosts the f16 GNN model so ranking & T-curves never block sketching.

const WASM_URL = "./solvmate_web.wasm";
const MODEL_URL = "./solvmate3.sm3";

const PRESETS = {
  ESS: [
    "n-Heptane",
    "Cyclohexane",
    "Toluene",
    "THF",
    "Acetone",
    "Ethyl acetate",
    "Acetonitrile",
    "2-Propanol",
    "Ethanol",
    "EtOH / Water 1:1",
    "Methanol",
    "Water",
    "DCM",
    "DMSO",
    "DMF",
  ].join("\n"),
  ALL: [
    "n-Heptane",
    "n-Hexane",
    "Cyclohexane",
    "Toluene",
    "MTBE",
    "Diethyl ether",
    "1,4-Dioxane",
    "THF",
    "2-MeTHF",
    "DCM",
    "Chloroform",
    "Ethyl acetate",
    "Isopropyl acetate",
    "Acetone",
    "MEK",
    "MIBK",
    "Acetonitrile",
    "DMF",
    "DMAc",
    "NMP",
    "DMSO",
    "Methanol",
    "Ethanol",
    "1-Propanol",
    "2-Propanol",
    "1-Butanol",
    "Water",
    "Acetic acid",
    "EtOH / Water 1:1",
    "EtOH / Water 80:20",
    "MeOH / Water 1:1",
    "ACN / Water 1:1",
    "Acetone / Water 1:1",
    "THF / Water 1:1",
    "DMSO / Water 1:1",
  ].join("\n"),
};

const CPK_COLORS = {
  bond: "#1e293b",
  C: "#1e293b",
  N: "#2563eb",
  O: "#dc2626",
  S: "#b45309",
  P: "#ea580c",
  hal: "#15803d",
  other: "#7c3aed",
  hover: "rgba(14, 165, 233, 0.24)",
  sel: "rgba(15, 118, 110, 0.26)",
  ghost: "rgba(15, 118, 110, 0.50)",
};

const SERIES_PALETTE = [
  "#0f766e", "#0284c7", "#d97706", "#dc2626", "#7c3aed",
  "#16a34a", "#db2777", "#4f46e5", "#0891b2", "#ea580c",
  "#65a30d", "#9333ea", "#0d9488", "#2563eb", "#b91c1c",
];

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8");

// --- State ---
let wasm = null;
let worker = null;
let reqSeq = 1;
const pendingWorker = new Map();

let modelReady = false;
let sketcherState = null;
let lastRankResult = null;
let lastTCurveResult = null;
let activeTab = "ranking";
let activeUnit = "logs"; // "logs" | "mgml" | "gl"
let tcurveScale = "linear"; // "linear" | "log" (applies when viewing mg/mL or g/L)
let activeCustomSlot = 1;
const hiddenSeries = new Set();

// Viewport transform (world -> CSS pixels)
const view = {
  ox: 0,
  oy: 0,
  scale: 1.0,
  panning: false,
  panStartX: 0,
  panStartY: 0,
  panOrigOx: 0,
  panOrigOy: 0,
};

// --- DOM refs ---
const el = {
  statusPill: document.getElementById("status-pill"),
  footerModel: document.getElementById("footer-model-info"),
  modelFileInput: document.getElementById("model-file-input"),
  inputsRow: document.getElementById("inputs-row"),
  sketcherCard: document.getElementById("sketcher-card"),
  btnToggleSketcher: document.getElementById("btn-toggle-sketcher"),
  canvas: document.getElementById("sketcher-canvas"),
  zoomIndicator: document.getElementById("zoom-indicator"),
  smilesInput: document.getElementById("smiles-input"),
  btnLoadSmiles: document.getElementById("btn-load-smiles"),
  btnCopySmiles: document.getElementById("btn-copy-smiles"),
  btnUndo: document.getElementById("btn-undo"),
  btnRedo: document.getElementById("btn-redo"),
  btnFit: document.getElementById("btn-fit"),
  btnClear: document.getElementById("btn-clear"),
  btnMolfile: document.getElementById("btn-molfile"),
  propFormula: document.getElementById("prop-formula"),
  propMw: document.getElementById("prop-mw"),
  propAtoms: document.getElementById("prop-atoms"),
  propHb: document.getElementById("prop-hb"),
  solventsInput: document.getElementById("solvents-input"),
  solventBadges: document.getElementById("solvent-badges"),
  anchorsInput: document.getElementById("anchors-input"),
  btnSaveSlot: document.getElementById("btn-save-slot"),
  btnRank: document.getElementById("btn-rank"),
  btnTCurve: document.getElementById("btn-tcurve"),
  tcStart: document.getElementById("tc-start"),
  tcEnd: document.getElementById("tc-end"),
  tcStep: document.getElementById("tc-step"),
  tabRanking: document.getElementById("tab-ranking"),
  tabTCurve: document.getElementById("tab-tcurve"),
  panelRanking: document.getElementById("panel-ranking"),
  panelTCurve: document.getElementById("panel-tcurve"),
  resultsError: document.getElementById("results-error"),
  resultsMeta: document.getElementById("results-meta"),
  rankingEmpty: document.getElementById("ranking-empty"),
  rankingResultsGrid: document.getElementById("ranking-results-grid"),
  rankingChartWrap: document.getElementById("ranking-chart-wrap"),
  rankingSvgHost: document.getElementById("ranking-svg-host"),
  rankingTooltip: document.getElementById("ranking-tooltip"),
  rankingTableWrap: document.getElementById("ranking-table-wrap"),
  rankingTbody: document.getElementById("ranking-tbody"),
  tcurveEmpty: document.getElementById("tcurve-empty"),
  tcurveChartWrap: document.getElementById("tcurve-chart-wrap"),
  tcurveSvgHost: document.getElementById("tcurve-svg-host"),
  tcurveTooltip: document.getElementById("tcurve-tooltip"),
  tcurveLegend: document.getElementById("tcurve-legend"),
  btnExportCsv: document.getElementById("btn-export-csv"),
  btnExportSvg: document.getElementById("btn-export-svg"),
  scaleToggleGroup: document.getElementById("scale-toggle-group"),
  molfileModal: document.getElementById("molfile-modal"),
  molfileError: document.getElementById("molfile-error"),
  molfileText: document.getElementById("molfile-text"),
  btnModalClose: document.getElementById("btn-modal-close"),
  btnMolfileCopy: document.getElementById("btn-molfile-copy"),
  btnMolfileLoad: document.getElementById("btn-molfile-load"),
};

const ctx = el.canvas.getContext("2d");

// --- WASM helpers (main thread) ---
function readWasmOutput() {
  const ptr = wasm.solvmate_output_ptr() >>> 0;
  const len = wasm.solvmate_output_len() >>> 0;
  return decoder.decode(new Uint8Array(wasm.memory.buffer, ptr, len));
}

function callWithUtf8(str, fn) {
  const bytes = encoder.encode(str || "");
  const len = bytes.byteLength;
  const ptr = len > 0 ? wasm.solvmate_alloc(len) >>> 0 : 0;
  if (len > 0 && ptr === 0) {
    throw new Error(`WASM allocation failed (${len} bytes)`);
  }
  try {
    if (len > 0) {
      new Uint8Array(wasm.memory.buffer, ptr, len).set(bytes);
    }
    fn(ptr, len);
    return readWasmOutput();
  } finally {
    if (ptr !== 0 && len > 0) {
      wasm.solvmate_dealloc(ptr, len);
    }
  }
}

// --- Worker RPC ---
function callWorker(type, payload, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = reqSeq++;
    pendingWorker.set(id, { resolve, reject });
    worker.postMessage({ id, type, payload }, transfer);
  });
}

function setStatus(kind, text) {
  el.statusPill.className = `pill ${kind}`;
  el.statusPill.innerHTML = `<span class="dot"></span><span>${escapeHtml(text)}</span>`;
}

// --- Coordinate Transforms & Canvas Rendering ---
function resizeCanvas() {
  const rect = el.canvas.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  const pw = Math.max(1, Math.round(w * dpr));
  const ph = Math.max(1, Math.round(h * dpr));
  if (el.canvas.width !== pw || el.canvas.height !== ph) {
    el.canvas.width = pw;
    el.canvas.height = ph;
    if (view.ox === 0 && view.oy === 0) {
      view.ox = w / 2;
      view.oy = h / 2;
    }
  }
  drawSketcher();
}

function screenToWorld(clientX, clientY) {
  const rect = el.canvas.getBoundingClientRect();
  const sx = clientX - rect.left;
  const sy = clientY - rect.top;
  return {
    x: (sx - view.ox) / view.scale,
    y: (sy - view.oy) / view.scale,
  };
}

function fitViewToMolecule() {
  const rect = el.canvas.getBoundingClientRect();
  const w = rect.width || 500;
  const h = rect.height || 410;
  if (!sketcherState || !sketcherState.bounds) {
    view.ox = w / 2;
    view.oy = h / 2;
    view.scale = 1.0;
  } else {
    const [minX, minY, maxX, maxY] = sketcherState.bounds;
    const molW = Math.max(80, maxX - minX + 90);
    const molH = Math.max(80, maxY - minY + 90);
    const scale = Math.min(1.45, Math.max(0.45, Math.min(w / molW, h / molH)));
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    view.scale = scale;
    view.ox = w / 2 - cx * scale;
    view.oy = h / 2 - cy * scale;
  }
  el.zoomIndicator.textContent = `${Math.round(view.scale * 100)}%`;
  drawSketcher();
}

function drawSketcher() {
  if (!sketcherState) return;
  const dpr = window.devicePixelRatio || 1;
  const w = el.canvas.width / dpr;
  const h = el.canvas.height / dpr;

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  ctx.translate(view.ox, view.oy);
  ctx.scale(view.scale, view.scale);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  for (const cmd of sketcherState.cmds) {
    if (cmd.t === "line") {
      ctx.beginPath();
      ctx.moveTo(cmd.x1, cmd.y1);
      ctx.lineTo(cmd.x2, cmd.y2);
      ctx.strokeStyle = CPK_COLORS[cmd.c] || CPK_COLORS.bond;
      ctx.lineWidth = cmd.w;
      ctx.stroke();
    } else if (cmd.t === "wedge") {
      const dx = cmd.x2 - cmd.x1;
      const dy = cmd.y2 - cmd.y1;
      const len = Math.hypot(dx, dy) || 1;
      const nx = (-dy / len) * cmd.hw;
      const ny = (dx / len) * cmd.hw;
      ctx.beginPath();
      ctx.moveTo(cmd.x1, cmd.y1);
      ctx.lineTo(cmd.x2 + nx, cmd.y2 + ny);
      ctx.lineTo(cmd.x2 - nx, cmd.y2 - ny);
      ctx.closePath();
      ctx.fillStyle = CPK_COLORS[cmd.c] || CPK_COLORS.bond;
      ctx.fill();
    } else if (cmd.t === "hash") {
      const dx = cmd.x2 - cmd.x1;
      const dy = cmd.y2 - cmd.y1;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len;
      const ny = dx / len;
      const steps = Math.max(2, cmd.steps || 6);
      ctx.strokeStyle = CPK_COLORS[cmd.c] || CPK_COLORS.bond;
      ctx.lineWidth = 1.4;
      for (let i = 1; i <= steps; i++) {
        const t = i / steps;
        const cx = cmd.x1 + dx * t;
        const cy = cmd.y1 + dy * t;
        const hw = cmd.hw * t;
        ctx.beginPath();
        ctx.moveTo(cx - nx * hw, cy - ny * hw);
        ctx.lineTo(cx + nx * hw, cy + ny * hw);
        ctx.stroke();
      }
    } else if (cmd.t === "circle") {
      ctx.beginPath();
      ctx.arc(cmd.cx, cmd.cy, cmd.r, 0, Math.PI * 2);
      if (cmd.fill) {
        ctx.fillStyle = CPK_COLORS[cmd.fill] || CPK_COLORS.hover;
        ctx.fill();
      }
      if (cmd.stroke) {
        ctx.strokeStyle = CPK_COLORS[cmd.stroke] || CPK_COLORS.bond;
        ctx.lineWidth = cmd.w || 1.5;
        ctx.stroke();
      }
    } else if (cmd.t === "rect") {
      if (cmd.fill) {
        ctx.fillStyle = CPK_COLORS[cmd.fill] || CPK_COLORS.sel;
        ctx.fillRect(cmd.x, cmd.y, cmd.w, cmd.h);
      }
      if (cmd.stroke) {
        ctx.strokeStyle = CPK_COLORS[cmd.stroke] || CPK_COLORS.bond;
        ctx.lineWidth = cmd.lw || 1.2;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(cmd.x, cmd.y, cmd.w, cmd.h);
        ctx.setLineDash([]);
      }
    } else if (cmd.t === "text") {
      ctx.font = `600 ${cmd.size}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      ctx.textAlign = cmd.align || "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = CPK_COLORS[cmd.c] || CPK_COLORS.C;
      ctx.fillText(cmd.text, cmd.x, cmd.y);
    }
  }
  ctx.restore();
}

function applySketcherState(jsonStr, { syncSmiles = true, fit = false } = {}) {
  const next = JSON.parse(jsonStr);
  sketcherState = next;
  el.btnUndo.disabled = !next.can_undo;
  el.btnRedo.disabled = !next.can_redo;
  el.propFormula.textContent = next.formula || "—";
  el.propMw.textContent = next.mw > 0 ? `${next.mw.toFixed(2)} g/mol` : "—";
  el.propAtoms.textContent = String(next.heavy_atoms);
  el.propHb.textContent = `${next.hbd} / ${next.hba}`;
  // Preserve user-typed SMILES on load error so typos are not wiped.
  if (syncSmiles && !next.error && document.activeElement !== el.smilesInput) {
    el.smilesInput.value = next.smiles || "";
  }
  if (next.error) {
    showError(next.error);
  }
  if (fit && !next.error) {
    fitViewToMolecule();
  } else {
    drawSketcher();
  }
  return next;
}

// --- Solvent Parsing Badges & localStorage Presets ---
function updateSolventBadges() {
  if (!wasm) return;
  const parsed = JSON.parse(
    callWithUtf8(el.solventsInput.value, (p, l) => wasm.solvmate_parse_solvents(p, l))
  );
  if (parsed.length === 0) {
    el.solventBadges.innerHTML = `<span class="brand-sub">Enter one solvent per line…</span>`;
    return;
  }
  el.solventBadges.innerHTML = parsed
    .map((item) => {
      if (!item.ok) {
        return `<span class="s-badge bad" title="${escapeHtml(item.error)}">✕ ${escapeHtml(item.raw)}</span>`;
      }
      const cls = item.liquid_warning
        ? "warn"
        : item.is_mixture
        ? "mix"
        : "";
      const tempTag = Math.abs(item.temp_c - 25) > 0.2 ? ` · ${item.temp_c.toFixed(0)}°C` : "";
      const warnTag = item.liquid_warning ? " ⚠" : "";
      const compDesc = item.components
        .map((c) => `${c.name} (${(c.fraction * 100).toFixed(0)}%)`)
        .join(" + ");
      const title = [
        compDesc,
        `T = ${item.temp_c.toFixed(1)} °C`,
        item.mp_c != null ? `mp ${item.mp_c}°C` : null,
        item.bp_c != null ? `bp ${item.bp_c}°C` : null,
        item.liquid_warning || null,
      ]
        .filter(Boolean)
        .join(" · ");
      return `<span class="s-badge ${cls}" title="${escapeHtml(title)}">${escapeHtml(item.raw)}<span class="sub">${escapeHtml(tempTag)}${warnTag}</span></span>`;
    })
    .join("");
}

function slotKey(n) {
  return `solvmate3_solvent_slot_${n}`;
}

function loadCustomSlot(n) {
  activeCustomSlot = n;
  let saved = null;
  try {
    saved = localStorage.getItem(slotKey(n));
  } catch {
    saved = null;
  }
  el.solventsInput.value = saved && saved.trim() ? saved : PRESETS.ESS;
  updateSolventBadges();
  el.btnSaveSlot.textContent = `Save Slot ${n}`;
}

function saveCurrentSlot() {
  try {
    localStorage.setItem(slotKey(activeCustomSlot), el.solventsInput.value);
    el.btnSaveSlot.textContent = `Saved Slot ${activeCustomSlot} ✓`;
    setTimeout(() => {
      el.btnSaveSlot.textContent = `Save Slot ${activeCustomSlot}`;
    }, 1200);
  } catch {
    showError("Browser storage is unavailable in this session.");
  }
}

// --- Predictions (Worker) ---
function showError(msg) {
  if (!msg) {
    el.resultsError.style.display = "none";
    el.resultsError.textContent = "";
  } else {
    el.resultsError.style.display = "block";
    el.resultsError.textContent = msg;
  }
}

async function runRanking() {
  if (!modelReady) return;
  showError(null);
  const solute = (el.smilesInput.value || sketcherState?.smiles || "").trim();
  const solvents = el.solventsInput.value;
  const anchors = el.anchorsInput.value;
  el.btnRank.disabled = true;
  el.btnRank.textContent = "Predicting…";
  try {
    const res = await callWorker("rank", { solute, solvents, anchors });
    if (!res.ok) {
      showError(res.error);
      return;
    }
    lastRankResult = res;
    switchTab("ranking");
    renderRanking();
  } catch (err) {
    showError(err.message);
  } finally {
    el.btnRank.disabled = !modelReady;
    el.btnRank.textContent = "Predict Ranking";
  }
}

async function runTCurve() {
  if (!modelReady) return;
  showError(null);
  const solute = (el.smilesInput.value || sketcherState?.smiles || "").trim();
  const solvents = el.solventsInput.value;
  const anchors = el.anchorsInput.value;
  const tStart = parseInt(el.tcStart.value, 10);
  const tEnd = parseInt(el.tcEnd.value, 10);
  const tStep = parseInt(el.tcStep.value, 10);
  el.btnTCurve.disabled = true;
  el.btnTCurve.textContent = "Sweeping…";
  try {
    const res = await callWorker("tcurve", {
      solute,
      solvents,
      anchors,
      tStart: Number.isFinite(tStart) ? tStart : -10,
      tEnd: Number.isFinite(tEnd) ? tEnd : 70,
      tStep: Number.isFinite(tStep) ? tStep : 10,
    });
    if (!res.ok) {
      showError(res.error);
      return;
    }
    lastTCurveResult = res;
    hiddenSeries.clear();
    // Auto-hide beyond first 8 series if user ran ALL (35) so chart stays legible
    if (res.series.length > 8) {
      for (let i = 8; i < res.series.length; i++) {
        hiddenSeries.add(i);
      }
    }
    switchTab("tcurve");
    renderTCurve();
  } catch (err) {
    showError(err.message);
  } finally {
    el.btnTCurve.disabled = !modelReady;
    el.btnTCurve.textContent = "Temperature Curve";
  }
}

// --- Unit Helpers ---
function unitValue(row) {
  if (activeUnit === "logs") return row.log_s;
  // mg/mL == g/L numerically!
  return row.mg_ml;
}

function unitLabel() {
  if (activeUnit === "logs") return "log S (mol/L)";
  if (activeUnit === "mgml") return "Solubility (mg/mL)";
  return "Solubility (g/L)";
}

function fmtVal(val, unit = activeUnit) {
  if (!Number.isFinite(val)) return "—";
  if (unit === "logs") return val.toFixed(3);
  if (val === 0) return "0";
  if (val >= 100) return val.toFixed(1);
  if (val >= 1) return val.toFixed(2);
  if (val >= 0.01) return val.toFixed(3);
  return val.toExponential(2);
}

function syncResultsHeader() {
  if (activeTab === "ranking") {
    if (lastRankResult) {
      const { solute, results, anchors_used, errors, elapsed_ms } = lastRankResult;
      el.btnExportCsv.disabled = false;
      el.btnExportSvg.disabled = false;
      el.resultsMeta.style.display = "flex";
      el.resultsMeta.innerHTML = `
        <span><strong>${escapeHtml(solute.formula)}</strong> (MW ${solute.mw.toFixed(2)} g/mol) · ${results.length} solvents${anchors_used ? ` · ${anchors_used} anchor(s)` : ""}</span>
        <span>Prediction time: <strong>${elapsed_ms.toFixed(1)} ms</strong></span>
      `;
      if (errors && errors.length > 0) {
        showError(`Skipped ${errors.length} invalid entry(s): ${errors.map((e) => `${e.raw} (${e.error})`).join("; ")}`);
      } else {
        showError(null);
      }
    } else {
      el.btnExportCsv.disabled = true;
      el.btnExportSvg.disabled = true;
      el.resultsMeta.style.display = "none";
      showError(null);
    }
  } else if (lastTCurveResult) {
    const { solute, temps_c, series, errors, elapsed_ms } = lastTCurveResult;
    el.btnExportCsv.disabled = false;
    el.btnExportSvg.disabled = false;
    el.resultsMeta.style.display = "flex";
    const rangeLabel =
      temps_c.length === 1
        ? `${temps_c[0]}°C`
        : `${temps_c[0]}°C to ${temps_c[temps_c.length - 1]}°C`;
    el.resultsMeta.innerHTML = `
      <span><strong>${escapeHtml(solute.formula)}</strong> · ${series.length} solvent(s) across ${rangeLabel} (dashed = outside liquid range)</span>
      <span>Prediction time: <strong>${elapsed_ms.toFixed(1)} ms</strong></span>
    `;
    if (errors && errors.length > 0) {
      showError(`Skipped ${errors.length} invalid entry(s): ${errors.map((e) => `${e.raw} (${e.error})`).join("; ")}`);
    } else {
      showError(null);
    }
  } else {
    el.btnExportCsv.disabled = true;
    el.btnExportSvg.disabled = true;
    el.resultsMeta.style.display = "none";
    showError(null);
  }
}

function positionTooltip(tt, boxRect, clientX, clientY) {
  tt.style.display = "block";
  const ttW = tt.offsetWidth || 210;
  const ttH = tt.offsetHeight || 80;
  let left = clientX - boxRect.left + 14;
  if (left + ttW > boxRect.width - 8) {
    left = clientX - boxRect.left - ttW - 14;
  }
  left = Math.max(8, Math.min(boxRect.width - ttW - 8, left));
  let top = clientY - boxRect.top - 12;
  if (top + ttH > boxRect.height - 8) {
    top = boxRect.height - ttH - 8;
  }
  top = Math.max(8, top);
  tt.style.left = `${left}px`;
  tt.style.top = `${top}px`;
}

// --- Interactive SVG Ranking Chart ---
function renderRanking() {
  if (!lastRankResult) return;
  const { results } = lastRankResult;
  el.rankingEmpty.style.display = "none";
  el.rankingResultsGrid.style.display = "grid";
  if (activeTab === "ranking") {
    syncResultsHeader();
  }

  const values = results.map((r) => unitValue(r));
  const useLogAxis = activeUnit !== "logs";
  const plotVals = values.map((v) => {
    if (!Number.isFinite(v)) return useLogAxis ? -6 : -4;
    return useLogAxis ? Math.log10(Math.max(1e-6, v)) : v;
  });
  const minV = Math.min(...plotVals, useLogAxis ? -2 : -4);
  const maxV = Math.max(...plotVals, useLogAxis ? 2 : 0.5);
  const span = Math.max(0.5, maxV - minV);

  const rowH = 26;
  const padL = 148;
  const padR = 78;
  const padT = 26;
  const padB = 34;
  const width = 680;
  const height = padT + results.length * rowH + padB;
  const plotW = width - padL - padR;

  const xOf = (v) => padL + ((v - minV) / span) * plotW;

  // Compute clean grid ticks
  const tickCount = 5;
  const ticks = [];
  for (let i = 0; i <= tickCount; i++) {
    const tv = minV + (span * i) / tickCount;
    ticks.push(tv);
  }

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif">`;
  svg += `<rect width="${width}" height="${height}" fill="#ffffff"/>`;

  // Axis title
  svg += `<text x="${padL + plotW / 2}" y="15" text-anchor="middle" font-size="11.5" font-weight="600" fill="#475569">${escapeHtml(
    useLogAxis ? `${unitLabel()} (log10 scale)` : unitLabel()
  )}</text>`;

  // Grid lines & x-axis labels
  for (const tv of ticks) {
    const x = xOf(tv);
    svg += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${height - padB}" stroke="#e2e8f0" stroke-width="1"/>`;
    const lbl = useLogAxis ? fmtVal(Math.pow(10, tv), activeUnit) : tv.toFixed(1);
    svg += `<text x="${x.toFixed(1)}" y="${height - padB + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">${escapeHtml(lbl)}</text>`;
  }

  // Zero reference line for log S
  if (!useLogAxis && minV < 0 && maxV > 0) {
    const zx = xOf(0);
    svg += `<line x1="${zx.toFixed(1)}" y1="${padT}" x2="${zx.toFixed(1)}" y2="${height - padB}" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1"/>`;
  }

  // Bars
  results.forEach((r, idx) => {
    const y = padT + idx * rowH;
    const pv = plotVals[idx];
    const barEnd = xOf(pv);
    const barW = Math.max(3, barEnd - padL);
    const barColor = r.anchored
      ? "#15803d"
      : r.liquid_warning
      ? "#d97706"
      : r.is_mixture
      ? "#0284c7"
      : "#0f766e";
    const shortName = r.raw.length > 20 ? r.raw.slice(0, 19) + "…" : r.raw;
    const prefix = r.anchored ? "★ " : r.liquid_warning ? "⚠ " : "";

    svg += `<g class="rank-bar-row" data-idx="${idx}" style="cursor:pointer">`;
    svg += `<rect x="0" y="${y}" width="${width}" height="${rowH}" fill="transparent"/>`;
    svg += `<text x="${padL - 8}" y="${y + rowH / 2 + 4}" text-anchor="end" font-size="11.5" fill="#1e293b">${escapeHtml(prefix + shortName)}</text>`;
    svg += `<rect x="${padL}" y="${y + 4}" width="${barW.toFixed(1)}" height="${rowH - 8}" rx="3" fill="${barColor}" opacity="0.88"/>`;
    svg += `<text x="${(padL + barW + 6).toFixed(1)}" y="${y + rowH / 2 + 4}" font-size="11" font-family="ui-monospace,monospace" fill="#334155">${escapeHtml(fmtVal(values[idx]))}</text>`;
    svg += `</g>`;
  });

  svg += `</svg>`;
  el.rankingSvgHost.innerHTML = svg;

  // Bind hover tooltips
  el.rankingSvgHost.querySelectorAll(".rank-bar-row").forEach((g) => {
    g.addEventListener("mousemove", (ev) => {
      const idx = Number(g.dataset.idx);
      const r = results[idx];
      const boxRect = el.rankingChartWrap.getBoundingClientRect();
      const tt = el.rankingTooltip;
      const bpInfo =
        r.mp_c != null || r.bp_c != null
          ? `<br/>mp/bp: ${r.mp_c ?? "?"}°C / ${r.bp_c ?? "?"}°C`
          : "";
      const warnInfo = r.liquid_warning
        ? `<br/><span style="color:#fcd34d">⚠ ${escapeHtml(r.liquid_warning)}</span>`
        : "";
      const dhInfo =
        r.dh_sol_kj != null ? `<br/>ΔH<sub>sol</sub>: <b>${r.dh_sol_kj.toFixed(1)} kJ/mol</b>` : "";
      const ancInfo = r.anchored
        ? `<br/><span style="color:#86efac">★ Anchored experimental measurement</span>`
        : "";
      const molStr = Number.isFinite(r.mol_l) ? `${r.mol_l.toExponential(2)} mol/L` : "—";
      tt.innerHTML = `
        <strong>#${r.rank} ${escapeHtml(r.raw)}</strong> (${r.temp_c.toFixed(1)} °C)<br/>
        log S: <b>${Number.isFinite(r.log_s) ? r.log_s.toFixed(3) : "—"}</b> (raw abs ${Number.isFinite(r.abs_log_s) ? r.abs_log_s.toFixed(3) : "—"})<br/>
        Conc: <b>${fmtVal(r.mg_ml, "mgml")} mg/mL</b> (${molStr})${dhInfo}${bpInfo}${ancInfo}${warnInfo}
      `;
      positionTooltip(tt, boxRect, ev.clientX, ev.clientY);
    });
    g.addEventListener("mouseleave", () => {
      el.rankingTooltip.style.display = "none";
    });
  });

  // Table
  el.rankingTbody.innerHTML = results
    .map((r) => {
      const status = r.anchored
        ? `<span class="s-badge" style="background:#dcfce7;color:#15803d;border-color:#bbf7d0">★ Anchor</span>`
        : r.liquid_warning
        ? `<span class="s-badge warn">⚠ ${escapeHtml(r.liquid_warning)}</span>`
        : r.is_mixture
        ? `<span class="s-badge mix">Mixture</span>`
        : `<span class="brand-sub">Liquid</span>`;
      return `
        <tr class="${r.anchored ? "anchored-row" : ""}">
          <td>${r.rank}</td>
          <td><strong>${escapeHtml(r.raw)}</strong></td>
          <td class="num">${r.temp_c.toFixed(1)}</td>
          <td class="num">${r.log_s.toFixed(3)}</td>
          <td class="num">${fmtVal(r.mg_ml, "mgml")}</td>
          <td class="num">${r.dh_sol_kj != null ? r.dh_sol_kj.toFixed(1) : "—"}</td>
          <td class="num">${r.abs_log_s.toFixed(3)}</td>
          <td>${status}</td>
        </tr>
      `;
    })
    .join("");
}

// --- Interactive SVG Temperature Curve ---
function renderTCurve() {
  if (!lastTCurveResult) return;
  const { temps_c, series } = lastTCurveResult;
  el.tcurveEmpty.style.display = "none";
  el.tcurveChartWrap.style.display = "block";
  if (activeTab === "tcurve") {
    syncResultsHeader();
  }

  const visibleSeries = series
    .map((s, idx) => ({ s, idx, color: SERIES_PALETTE[idx % SERIES_PALETTE.length] }))
    .filter(({ idx }) => !hiddenSeries.has(idx));

  const isConc = activeUnit !== "logs";
  const useLogConc = isConc && tcurveScale === "log";
  const yVal = (pt) => {
    if (!isConc) return pt.log_s;
    return useLogConc ? Math.log10(Math.max(1e-6, pt.mg_ml)) : pt.mg_ml;
  };

  let minY = Infinity;
  let maxY = -Infinity;
  for (const { s } of visibleSeries) {
    for (const pt of s.points) {
      const v = yVal(pt);
      if (v < minY) minY = v;
      if (v > maxY) maxY = v;
    }
  }
  if (!Number.isFinite(minY)) {
    minY = isConc && !useLogConc ? 0 : -3;
    maxY = isConc && !useLogConc ? 10 : 0;
  }
  if (isConc && !useLogConc) {
    minY = 0;
    maxY = Math.max(1e-3, maxY * 1.08);
  } else {
    const padYVal = Math.max(0.25, (maxY - minY) * 0.12);
    minY -= padYVal;
    maxY += padYVal;
  }

  const minT = temps_c[0];
  const maxT = temps_c[temps_c.length - 1];
  const singleTemp = temps_c.length <= 1 || maxT === minT;

  const width = 920;
  const height = 350;
  const padL = 66;
  const padR = 24;
  const padT = 24;
  const padB = 42;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const xOf = (t) =>
    singleTemp ? padL + plotW / 2 : padL + ((t - minT) / (maxT - minT)) * plotW;
  const yOf = (v) => padT + ((maxY - v) / (maxY - minY)) * plotH;

  let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif">`;
  svg += `<rect width="${width}" height="${height}" fill="#ffffff"/>`;

  // Horizontal grid
  for (let i = 0; i <= 5; i++) {
    const v = minY + ((maxY - minY) * i) / 5;
    const y = yOf(v);
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    const lbl = !isConc
      ? v.toFixed(2)
      : useLogConc
      ? fmtVal(Math.pow(10, v), activeUnit)
      : fmtVal(v, activeUnit);
    svg += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#64748b">${escapeHtml(lbl)}</text>`;
  }

  // Vertical grid (thin labels to <= 12 ticks so dense sweeps stay legible)
  const labelStep = temps_c.length > 12 ? Math.ceil((temps_c.length - 1) / 11) : 1;
  temps_c.forEach((t, idx) => {
    const x = xOf(t);
    svg += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${height - padB}" stroke="#f1f5f9" stroke-width="1"/>`;
    if (idx % labelStep === 0 || idx === temps_c.length - 1) {
      svg += `<text x="${x.toFixed(1)}" y="${height - padB + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">${t}°C</text>`;
    }
  });

  // Axis labels
  const yAxisTitle = !isConc
    ? unitLabel()
    : useLogConc
    ? `${unitLabel()} (log10)`
    : `${unitLabel()} (linear)`;
  svg += `<text x="${padL + plotW / 2}" y="${height - 6}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#475569">Temperature (°C)</text>`;
  svg += `<text x="15" y="${padT + plotH / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#475569" transform="rotate(-90 15 ${padT + plotH / 2})">${escapeHtml(
    yAxisTitle
  )}</text>`;

  // Series segments (solid in liquid range, dashed outside)
  for (const { s, color } of visibleSeries) {
    for (let i = 0; i + 1 < s.points.length; i++) {
      const a = s.points[i];
      const b = s.points[i + 1];
      const dashed = !(a.in_liquid_range && b.in_liquid_range);
      svg += `<line x1="${xOf(a.temp_c).toFixed(1)}" y1="${yOf(yVal(a)).toFixed(1)}" x2="${xOf(b.temp_c).toFixed(1)}" y2="${yOf(yVal(b)).toFixed(1)}" stroke="${color}" stroke-width="2.2" ${dashed ? 'stroke-dasharray="5,4" opacity="0.55"' : ""}/>`;
    }
    const dhAttr = s.dh_sol_kj != null ? s.dh_sol_kj.toFixed(1) : "";
    for (const pt of s.points) {
      const cx = xOf(pt.temp_c).toFixed(1);
      const cy = yOf(yVal(pt)).toFixed(1);
      const fill = pt.in_liquid_range ? color : "#ffffff";
      svg += `<circle class="tc-pt" cx="${cx}" cy="${cy}" r="3.6" fill="${fill}" stroke="${color}" stroke-width="1.8" data-name="${escapeHtml(s.raw)}" data-t="${pt.temp_c}" data-logs="${pt.log_s}" data-mgml="${pt.mg_ml}" data-dh="${dhAttr}" data-liq="${pt.in_liquid_range}" style="cursor:pointer"/>`;
    }
  }

  svg += `</svg>`;
  el.tcurveSvgHost.innerHTML = svg;

  // Hover tooltips
  el.tcurveSvgHost.querySelectorAll(".tc-pt").forEach((dot) => {
    dot.addEventListener("mousemove", (ev) => {
      const boxRect = el.tcurveChartWrap.getBoundingClientRect();
      const tt = el.tcurveTooltip;
      const liq = dot.dataset.liq === "true";
      const dhLine = dot.dataset.dh
        ? `<br/>ΔH<sub>sol</sub>: <b>${escapeHtml(dot.dataset.dh)} kJ/mol</b>`
        : "";
      tt.innerHTML = `
        <strong>${escapeHtml(dot.dataset.name)}</strong> @ ${dot.dataset.t}°C<br/>
        log S: <b>${Number(dot.dataset.logs).toFixed(3)}</b><br/>
        Conc: <b>${fmtVal(Number(dot.dataset.mgml), "mgml")} mg/mL</b>${dhLine}
        ${liq ? "" : `<br/><span style="color:#fcd34d">⚠ Outside liquid range (mp/bp)</span>`}
      `;
      positionTooltip(tt, boxRect, ev.clientX, ev.clientY);
    });
    dot.addEventListener("mouseleave", () => {
      el.tcurveTooltip.style.display = "none";
    });
  });

  // Interactive Legend
  el.tcurveLegend.innerHTML = series
    .map((s, idx) => {
      const color = SERIES_PALETTE[idx % SERIES_PALETTE.length];
      const off = hiddenSeries.has(idx) ? "off" : "";
      return `<button class="legend-chip ${off}" data-series-idx="${idx}"><span class="legend-swatch" style="background:${color}"></span>${escapeHtml(s.raw)}</button>`;
    })
    .join("");

  el.tcurveLegend.querySelectorAll(".legend-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.seriesIdx);
      if (hiddenSeries.has(idx)) {
        hiddenSeries.delete(idx);
      } else {
        hiddenSeries.add(idx);
      }
      renderTCurve();
    });
  });
}

function updateScaleToggleVisibility() {
  const show = activeTab === "tcurve" && activeUnit !== "logs";
  el.scaleToggleGroup.style.display = show ? "inline-flex" : "none";
}

// --- Tabs & Exports ---
function switchTab(tab) {
  activeTab = tab;
  const isRank = tab === "ranking";
  el.tabRanking.classList.toggle("active", isRank);
  el.tabRanking.setAttribute("aria-selected", String(isRank));
  el.tabTCurve.classList.toggle("active", !isRank);
  el.tabTCurve.setAttribute("aria-selected", String(!isRank));
  el.panelRanking.style.display = isRank ? "block" : "none";
  el.panelTCurve.style.display = isRank ? "none" : "block";
  updateScaleToggleVisibility();
  syncResultsHeader();
}

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function csvNum(val, fixed = 4) {
  if (!Number.isFinite(val)) return "";
  if (val !== 0 && Math.abs(val) < 1e-4) return val.toExponential(4);
  return val.toFixed(fixed);
}

function exportCsv() {
  if (activeTab === "ranking" && lastRankResult) {
    const header = "rank,solvent,temp_c,log_s,abs_log_s,mg_ml,mol_l,dh_sol_kj_mol,anchored,liquid_warning\n";
    const rows = lastRankResult.results
      .map(
        (r) =>
          `${r.rank},"${r.raw.replace(/"/g, '""')}",${csvNum(r.temp_c, 1)},${csvNum(r.log_s, 4)},${csvNum(r.abs_log_s, 4)},${csvNum(r.mg_ml, 4)},${Number.isFinite(r.mol_l) ? r.mol_l.toExponential(4) : ""},${Number.isFinite(r.dh_sol_kj) ? r.dh_sol_kj.toFixed(2) : ""},${r.anchored},"${(r.liquid_warning || "").replace(/"/g, '""')}"`
      )
      .join("\n");
    downloadBlob("solvmate3_ranking.csv", header + rows + "\n", "text/csv;charset=utf-8");
  } else if (activeTab === "tcurve" && lastTCurveResult) {
    const header = "solvent,temp_c,log_s,mg_ml,dh_sol_kj_mol,in_liquid_range\n";
    const lines = [];
    for (const s of lastTCurveResult.series) {
      const dh = Number.isFinite(s.dh_sol_kj) ? s.dh_sol_kj.toFixed(2) : "";
      for (const pt of s.points) {
        lines.push(
          `"${s.raw.replace(/"/g, '""')}",${pt.temp_c},${csvNum(pt.log_s, 4)},${csvNum(pt.mg_ml, 4)},${dh},${pt.in_liquid_range}`
        );
      }
    }
    downloadBlob("solvmate3_tcurve.csv", header + lines.join("\n") + "\n", "text/csv;charset=utf-8");
  }
}

function exportSvg() {
  const host = activeTab === "ranking" ? el.rankingSvgHost : el.tcurveSvgHost;
  const svg = host.querySelector("svg");
  if (!svg) return;
  const filename = activeTab === "ranking" ? "solvmate3_ranking.svg" : "solvmate3_tcurve.svg";
  downloadBlob(filename, svg.outerHTML, "image/svg+xml;charset=utf-8");
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// --- Event Wiring ---
function wireEvents() {
  window.addEventListener("resize", resizeCanvas);

  // Tool selection buttons
  document.querySelectorAll("[data-tool]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!wasm) return;
      document.querySelectorAll("[data-tool]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const [kind, param] = btn.dataset.tool.split(":").map(Number);
      wasm.sketcher_set_tool(kind, param);
      applySketcherState(readWasmOutput(), { syncSmiles: false });
      el.canvas.focus();
    });
  });

  // Canvas pointer events
  el.canvas.addEventListener("pointerdown", (ev) => {
    if (!wasm) return;
    if (ev.button !== 0 && ev.button !== 1) return;
    el.canvas.focus();
    try {
      el.canvas.setPointerCapture(ev.pointerId);
    } catch {
      // Ignore synthetic events without an active pointer
    }
    if (ev.button === 1 || (ev.button === 0 && ev.altKey)) {
      view.panning = true;
      view.panStartX = ev.clientX;
      view.panStartY = ev.clientY;
      view.panOrigOx = view.ox;
      view.panOrigOy = view.oy;
      el.canvas.style.cursor = "grabbing";
      return;
    }
    const p = screenToWorld(ev.clientX, ev.clientY);
    wasm.sketcher_pointer_down(p.x, p.y, ev.shiftKey ? 1 : 0);
    applySketcherState(readWasmOutput());
  });

  el.canvas.addEventListener("pointermove", (ev) => {
    if (!wasm) return;
    if (view.panning) {
      view.ox = view.panOrigOx + (ev.clientX - view.panStartX);
      view.oy = view.panOrigOy + (ev.clientY - view.panStartY);
      drawSketcher();
      return;
    }
    const p = screenToWorld(ev.clientX, ev.clientY);
    wasm.sketcher_pointer_move(p.x, p.y);
    applySketcherState(readWasmOutput(), { syncSmiles: false });
  });

  const endPointerInteraction = (ev, { cancelled = false } = {}) => {
    if (!wasm) return;
    if (ev?.pointerId != null && el.canvas.hasPointerCapture?.(ev.pointerId)) {
      try {
        el.canvas.releasePointerCapture(ev.pointerId);
      } catch {
        // Ignore
      }
    }
    if (view.panning) {
      view.panning = false;
      el.canvas.style.cursor = "crosshair";
      return;
    }
    if (!cancelled && ev && ev.button !== 0) return;
    if (cancelled) {
      wasm.sketcher_key_down(3, 0, 0); // Escape cancels active drag/selection cleanly
      applySketcherState(readWasmOutput(), { syncSmiles: false });
      return;
    }
    const p = screenToWorld(ev.clientX, ev.clientY);
    wasm.sketcher_pointer_up(p.x, p.y);
    applySketcherState(readWasmOutput());
  };

  el.canvas.addEventListener("pointerup", (ev) => endPointerInteraction(ev));
  el.canvas.addEventListener("pointercancel", (ev) => endPointerInteraction(ev, { cancelled: true }));
  el.canvas.addEventListener("lostpointercapture", () => {
    if (view.panning) {
      view.panning = false;
      el.canvas.style.cursor = "crosshair";
    }
  });

  el.canvas.addEventListener("pointerleave", () => {
    if (!wasm || view.panning) return;
    wasm.sketcher_pointer_move(-1e6, -1e6);
    applySketcherState(readWasmOutput(), { syncSmiles: false });
  });

  el.canvas.addEventListener(
    "wheel",
    (ev) => {
      ev.preventDefault();
      const rect = el.canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      const factor = ev.deltaY < 0 ? 1.12 : 1 / 1.12;
      const nextScale = Math.min(3.0, Math.max(0.35, view.scale * factor));
      const ratio = nextScale / view.scale;
      view.ox = mx - (mx - view.ox) * ratio;
      view.oy = my - (my - view.oy) * ratio;
      view.scale = nextScale;
      el.zoomIndicator.textContent = `${Math.round(view.scale * 100)}%`;
      drawSketcher();
    },
    { passive: false }
  );

  // Keyboard shortcuts when canvas is focused
  el.canvas.addEventListener("keydown", (ev) => {
    if (!wasm || ev.altKey) return;
    const ctrl = ev.ctrlKey || ev.metaKey;
    if (ctrl) {
      // Only intercept Undo/Redo; let browser shortcuts (Cmd/Ctrl+R, L, F, C, V, W, T) pass through.
      const lower = ev.key.toLowerCase();
      if (lower !== "z" && lower !== "y") return;
    }
    let code = 0;
    if (ev.key === "Delete") code = 1;
    else if (ev.key === "Backspace") code = 2;
    else if (ev.key === "Escape") code = 3;
    else if (ev.key.length === 1) code = ev.key.codePointAt(0);
    if (code === 0) return;

    ev.preventDefault();
    wasm.sketcher_key_down(code, ctrl ? 1 : 0, ev.shiftKey ? 1 : 0);
    applySketcherState(readWasmOutput());
  });

  // Top sketcher buttons
  const setSketcherCollapsed = (collapsed) => {
    el.sketcherCard.classList.toggle("collapsed", collapsed);
    el.inputsRow.classList.toggle("sketcher-collapsed", collapsed);
    el.btnToggleSketcher.textContent = collapsed ? "Show Sketcher" : "Hide Sketcher";
    el.btnToggleSketcher.setAttribute("aria-expanded", String(!collapsed));
    try {
      localStorage.setItem("solvmate3_sketcher_collapsed", collapsed ? "1" : "0");
    } catch {
      // Ignore storage errors
    }
    if (!collapsed) {
      requestAnimationFrame(() => {
        resizeCanvas();
        fitViewToMolecule();
      });
    }
  };

  el.btnToggleSketcher.addEventListener("click", () => {
    const nextCollapsed = !el.sketcherCard.classList.contains("collapsed");
    setSketcherCollapsed(nextCollapsed);
  });

  try {
    if (localStorage.getItem("solvmate3_sketcher_collapsed") === "1") {
      setSketcherCollapsed(true);
    }
  } catch {
    // Ignore storage errors
  }

  el.btnUndo.addEventListener("click", () => {
    if (!wasm) return;
    wasm.sketcher_undo();
    applySketcherState(readWasmOutput());
  });
  el.btnRedo.addEventListener("click", () => {
    if (!wasm) return;
    wasm.sketcher_redo();
    applySketcherState(readWasmOutput());
  });
  el.btnClear.addEventListener("click", () => {
    if (!wasm) return;
    wasm.sketcher_clear();
    applySketcherState(readWasmOutput());
  });
  el.btnFit.addEventListener("click", fitViewToMolecule);

  // SMILES bar
  const loadSmilesFromInput = () => {
    if (!wasm) return;
    showError(null);
    const out = callWithUtf8(el.smilesInput.value, (p, l) => wasm.sketcher_load_smiles(p, l));
    applySketcherState(out, { syncSmiles: true, fit: true });
  };
  el.btnLoadSmiles.addEventListener("click", loadSmilesFromInput);
  el.smilesInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      loadSmilesFromInput();
    }
  });
  el.btnCopySmiles.addEventListener("click", () => {
    const smi = el.smilesInput.value;
    if (smi && navigator.clipboard) {
      navigator.clipboard.writeText(smi).catch(() => {});
      el.btnCopySmiles.textContent = "Copied";
      setTimeout(() => (el.btnCopySmiles.textContent = "Copy"), 1000);
    }
  });

  // Molfile V2000 modal
  const setMolfileError = (msg) => {
    if (!msg) {
      el.molfileError.style.display = "none";
      el.molfileError.textContent = "";
    } else {
      el.molfileError.style.display = "block";
      el.molfileError.textContent = msg;
    }
  };
  const closeMolfileModal = () => {
    el.molfileModal.classList.remove("open");
    setMolfileError(null);
  };
  el.btnMolfile.addEventListener("click", () => {
    if (!wasm) return;
    setMolfileError(null);
    wasm.sketcher_export_molfile();
    el.molfileText.value = readWasmOutput();
    el.molfileModal.classList.add("open");
    el.molfileText.focus();
  });
  el.btnModalClose.addEventListener("click", closeMolfileModal);
  el.molfileModal.addEventListener("click", (ev) => {
    if (ev.target === el.molfileModal) closeMolfileModal();
  });
  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && el.molfileModal.classList.contains("open")) {
      closeMolfileModal();
    }
  });
  el.btnMolfileCopy.addEventListener("click", () => {
    if (navigator.clipboard) {
      navigator.clipboard.writeText(el.molfileText.value).catch(() => {});
      el.btnMolfileCopy.textContent = "Copied ✓";
      setTimeout(() => (el.btnMolfileCopy.textContent = "Copy V2000"), 1000);
    }
  });
  el.btnMolfileLoad.addEventListener("click", () => {
    if (!wasm) return;
    setMolfileError(null);
    const out = callWithUtf8(el.molfileText.value, (p, l) => wasm.sketcher_load_molfile(p, l));
    const parsed = JSON.parse(out);
    if (parsed.error) {
      setMolfileError(parsed.error);
      return;
    }
    applySketcherState(out, { syncSmiles: true, fit: true });
    closeMolfileModal();
  });

  // Solvent presets & custom slots
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      el.solventsInput.value = PRESETS[btn.dataset.preset] || PRESETS.ESS;
      updateSolventBadges();
    });
  });
  document.querySelectorAll("[data-slot]").forEach((btn) => {
    btn.addEventListener("click", () => loadCustomSlot(Number(btn.dataset.slot)));
  });
  el.btnSaveSlot.addEventListener("click", saveCurrentSlot);

  let badgeTimer = null;
  el.solventsInput.addEventListener("input", () => {
    clearTimeout(badgeTimer);
    badgeTimer = setTimeout(updateSolventBadges, 120);
  });

  // Prediction buttons
  el.btnRank.addEventListener("click", runRanking);
  el.btnTCurve.addEventListener("click", runTCurve);

  // Tabs & units & export
  el.tabRanking.addEventListener("click", () => switchTab("ranking"));
  el.tabTCurve.addEventListener("click", () => switchTab("tcurve"));
  document.querySelectorAll("[data-unit]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeUnit = btn.dataset.unit;
      document.querySelectorAll("[data-unit]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      updateScaleToggleVisibility();
      if (lastRankResult) renderRanking();
      if (lastTCurveResult) renderTCurve();
    });
  });
  document.querySelectorAll("[data-scale]").forEach((btn) => {
    btn.addEventListener("click", () => {
      tcurveScale = btn.dataset.scale;
      document.querySelectorAll("[data-scale]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      if (lastTCurveResult) renderTCurve();
    });
  });
  el.btnExportCsv.addEventListener("click", exportCsv);
  el.btnExportSvg.addEventListener("click", exportSvg);

  // Custom local .sm3 model loader
  el.modelFileInput.addEventListener("change", async () => {
    const file = el.modelFileInput.files?.[0];
    if (!file || !worker) return;
    setStatus("warn", `Loading ${file.name}…`);
    try {
      const buf = await file.arrayBuffer();
      const res = await callWorker("loadModelBytes", { buffer: buf }, [buf]);
      if (res.ok) {
        modelReady = true;
        el.btnRank.disabled = false;
        el.btnTCurve.disabled = false;
        setStatus("ok", `Ready · ${file.name}`);
        el.footerModel.textContent = `Model: ${file.name} (${res.num_layers}×${res.hidden_dim}, ${res.temp_head || "mlp"}, ${res.params.toLocaleString()} params, ${(res.bytes / 1024).toFixed(1)} KiB)`;
      } else {
        setStatus("err", res.error);
      }
    } catch (err) {
      setStatus("err", err.message);
    } finally {
      // Allow re-selecting an updated checkpoint with the same filename
      el.modelFileInput.value = "";
    }
  });
}

// --- Boot ---
async function boot() {
  wireEvents();
  el.solventsInput.value = PRESETS.ESS;

  try {
    // 1. Load main-thread WASM for instant sketching & solvent validation
    const wasmHref = new URL(WASM_URL, import.meta.url).href;
    const modelHref = new URL(MODEL_URL, import.meta.url).href;
    const workerHref = new URL("./worker.js", import.meta.url);
    const resp = await fetch(wasmHref);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${WASM_URL}`);
    }
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    wasm = instance.exports;

    resizeCanvas();
    updateSolventBadges();

    wasm.sketcher_state();
    applySketcherState(readWasmOutput(), { syncSmiles: true, fit: true });

    // 2. Boot Web Worker for non-blocking neural inference + CacheStorage weight caching
    worker = new Worker(workerHref, { type: "module" });
    const failAllPending = (msg) => {
      for (const [, entry] of pendingWorker) {
        entry.reject(new Error(msg));
      }
      pendingWorker.clear();
      modelReady = false;
      el.btnRank.disabled = true;
      el.btnTCurve.disabled = true;
      setStatus("err", msg);
      showError(msg);
    };
    worker.onmessage = (ev) => {
      const { id, ok, data, error } = ev.data;
      const entry = pendingWorker.get(id);
      if (!entry) return;
      pendingWorker.delete(id);
      if (ok) entry.resolve(data);
      else entry.reject(new Error(error));
    };
    worker.onerror = (ev) => {
      failAllPending(`Worker error: ${ev.message || "unexpected crash"}`);
    };
    worker.onmessageerror = () => {
      failAllPending("Worker message deserialization failed");
    };

    const { version, modelInfo, modelError, superseded } = await callWorker("init", {
      wasmUrl: wasmHref,
      modelUrl: modelHref,
    });

    if (superseded) {
      // User already uploaded a custom .sm3 model during boot; keep it active.
    } else if (modelInfo) {
      modelReady = true;
      el.btnRank.disabled = false;
      el.btnTCurve.disabled = false;
      setStatus("ok", `v${version} · Model Ready`);
      el.footerModel.textContent = `Model: solvmate3.sm3 (${modelInfo.num_layers}×${modelInfo.hidden_dim} GINEConv, ${modelInfo.temp_head || "mlp"}, ${modelInfo.params.toLocaleString()} params, ${(modelInfo.bytes / 1024).toFixed(1)} KiB f16)`;
    } else {
      setStatus("warn", `v${version} · Sketcher Ready (no .sm3)`);
      el.footerModel.textContent = `Sketcher active · Load a .sm3 checkpoint (${modelError || "not found"})`;
    }
  } catch (err) {
    setStatus("err", `Boot failed: ${err.message}`);
    showError(err.message);
  }
}

boot();
