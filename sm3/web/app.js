// Minimal zero-dependency browser loader for solvmate-web (no wasm-bindgen, no npm).

const statusEl = document.getElementById("status");

function readUtf8(memory, ptr, len) {
  const bytes = new Uint8Array(memory.buffer, ptr, len);
  return new TextDecoder("utf-8").decode(bytes);
}

async function boot() {
  try {
    const response = await fetch("./solvmate_web.wasm");
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} — build with 'cargo wasm' and copy the .wasm into sm3/web/`);
    }
    const { instance } = await WebAssembly.instantiateStreaming(response, {});
    const { memory, solvmate_version_ptr, solvmate_version_len } = instance.exports;
    const version = readUtf8(memory, solvmate_version_ptr(), solvmate_version_len());
    statusEl.textContent = `Loaded Solvmate WASM v${version} (0 external crates, 0 backend)`;
  } catch (err) {
    statusEl.textContent = `WASM not loaded: ${err.message}`;
  }
}

boot();
