// Solvmate 3.0 Web Worker — runs zero-dependency WASM GNN inference off the UI thread.
// Caches model weights in browser CacheStorage when available.

const CACHE_NAME = "solvmate3-weights-v2";
const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8");

let exportsObj = null;

function readOutput() {
  const ptr = exportsObj.solvmate_output_ptr();
  const len = exportsObj.solvmate_output_len();
  const bytes = new Uint8Array(exportsObj.memory.buffer, ptr, len);
  return decoder.decode(bytes);
}

function withBytes(bytes, fn) {
  const len = bytes.byteLength;
  const ptr = len > 0 ? exportsObj.solvmate_alloc(len) : 0;
  try {
    if (len > 0) {
      new Uint8Array(exportsObj.memory.buffer, ptr, len).set(bytes);
    }
    return fn(ptr, len);
  } finally {
    if (ptr !== 0 && len > 0) {
      exportsObj.solvmate_dealloc(ptr, len);
    }
  }
}

function withUtf8(str, fn) {
  return withBytes(encoder.encode(str || ""), fn);
}

async function fetchWithCache(url) {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        return new Uint8Array(await hit.arrayBuffer());
      }
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} loading ${url}`);
      }
      cache.put(url, resp.clone()).catch(() => {});
      return new Uint8Array(await resp.arrayBuffer());
    } catch {
      // Fall through to plain fetch (e.g. opaque origin / private browsing).
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}

async function initWasm(wasmUrl, modelUrl) {
  const resp = await fetch(wasmUrl);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${wasmUrl}`);
  }
  const buf = await resp.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(buf, {});
  exportsObj = instance.exports;

  const vPtr = exportsObj.solvmate_version_ptr();
  const vLen = exportsObj.solvmate_version_len();
  const version = decoder.decode(new Uint8Array(exportsObj.memory.buffer, vPtr, vLen));

  let modelInfo = null;
  let modelError = null;
  if (modelUrl) {
    try {
      const weights = await fetchWithCache(modelUrl);
      const parsed = loadModelBytes(weights);
      if (parsed.ok) {
        modelInfo = parsed;
      } else {
        modelError = parsed.error;
      }
    } catch (err) {
      modelError = err.message;
    }
  }

  return { version, modelInfo, modelError };
}

function loadModelBytes(uint8) {
  return withBytes(uint8, (ptr, len) => {
    exportsObj.solvmate_load_model(ptr, len);
    return JSON.parse(readOutput());
  });
}

function runRank(solute, solvents, anchors) {
  const t0 = performance.now();
  const jsonStr = withUtf8(solute, (sp, sl) =>
    withUtf8(solvents, (vp, vl) =>
      withUtf8(anchors, (ap, al) => {
        exportsObj.solvmate_rank(sp, sl, vp, vl, ap, al);
        return readOutput();
      })
    )
  );
  const res = JSON.parse(jsonStr);
  res.elapsed_ms = performance.now() - t0;
  return res;
}

function runTCurve(solute, solvents, anchors, tStart, tEnd, tStep) {
  const t0 = performance.now();
  const jsonStr = withUtf8(solute, (sp, sl) =>
    withUtf8(solvents, (vp, vl) =>
      withUtf8(anchors, (ap, al) => {
        exportsObj.solvmate_t_curve(sp, sl, vp, vl, ap, al, tStart, tEnd, tStep);
        return readOutput();
      })
    )
  );
  const res = JSON.parse(jsonStr);
  res.elapsed_ms = performance.now() - t0;
  return res;
}

self.onmessage = async (ev) => {
  const { id, type, payload } = ev.data;
  try {
    if (type === "init") {
      const data = await initWasm(payload.wasmUrl, payload.modelUrl);
      self.postMessage({ id, ok: true, data });
    } else if (type === "loadModelBytes") {
      if (!exportsObj) throw new Error("WASM not initialized");
      const data = loadModelBytes(new Uint8Array(payload.buffer));
      self.postMessage({ id, ok: true, data });
    } else if (type === "rank") {
      if (!exportsObj) throw new Error("WASM not initialized");
      const data = runRank(payload.solute, payload.solvents, payload.anchors);
      self.postMessage({ id, ok: true, data });
    } else if (type === "tcurve") {
      if (!exportsObj) throw new Error("WASM not initialized");
      const data = runTCurve(
        payload.solute,
        payload.solvents,
        payload.anchors,
        payload.tStart,
        payload.tEnd,
        payload.tStep
      );
      self.postMessage({ id, ok: true, data });
    } else {
      throw new Error(`Unknown worker command: ${type}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || String(err) });
  }
};
