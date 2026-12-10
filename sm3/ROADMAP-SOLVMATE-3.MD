# Roadmap: Solvmate 3.0 (Pure Rust + WebAssembly)

## 1. Vision & Architectural Philosophy

**Solvmate 3.0** re-imagines Solvmate as a **self-contained, mostly dependency-free Rust codebase** covering the entire stack — cheminformatics, GNN training & inference, solvent/mixture parsing, 2D molecule sketching, interactive plotting, CLI, and a **zero-backend static web application** compiled to WebAssembly (WASM).

### Core Goals
* **Single-language consistency:** Training, inference, featurization, CLI, and browser frontend share the exact same Rust crates — eliminating train/serve skew by construction.
* **Zero-backend, zero-install web app:** Everything runs client-side in the browser (WASM + Web Worker) and can be hosted as static files (e.g., GitHub Pages) or opened offline/air-gapped. Proprietary pharmaceutical structures never leave the user's machine.
* **Eliminate fragile & risky dependencies:** No Docker, Conda, Python runtime, unmaintained `dgllife`/DGL, RDKit C++ bindings, Java/OpenJDK + OPSIN JAR, or 22 MB React/Ketcher bundles.
* **Compile-time safety & auditability:** Strong static typing, explicit error handling, no `eval()` or shell-out subprocesses, and minimal supply-chain surface.
* **Fast local training on MacBook (Apple Silicon):** Leverage macOS's built-in `Accelerate.framework` (`cblas_sgemm` on Apple AMX) via ~15 lines of `extern "C"` FFI — zero external Cargo crates — with a pure-Rust fallback for WASM, Linux, and Windows.

---

## 2. Lessons Learned & Must-Fix Issues from Solvmate 1.0 / 2.0

A review of the existing repository (`src/solvmate`, `sm2`, `cosmonaut`) identified concrete issues that 3.0 must eliminate by design:

### Correctness & Modeling Fixes
* **Temperature unit consistency:** `sm2/app.py` shifted Celsius (`c - 25`) differently from Kelvin (`k - 273.15`), creating a 25°C offset mismatch, while the GNN normalized with `(T - 30) / 15`. **3.0 rule:** Use one canonical unit everywhere (e.g., Kelvin internally, °C/K at I/O boundaries) with exhaustive unit tests.
* **Mixture normalization & parsing alignment:** `sm2/app.py` divided mixture ratios by component count instead of ratio sum, breaking the sum-to-1 invariant, and dropped unparseable solvents after building temperature/ratio arrays, causing index misalignment. **3.0 rule:** Parse each solvent entry into a typed `Result<SolventSpec, ParseError>` so failures are surfaced explicitly in the UI and never shift indices.
* **Enforce pairwise antisymmetry:** `sm2/model.py` used two untied solvent encoders (`gnn_solv_a`, `gnn_solv_b`), so $f(s, a, b) \neq -f(s, b, a)$ and $f(s, a, a) \neq 0$. **3.0 rule:** Use a single Siamese solvent encoder and an antisymmetric pairwise formulation.
* **Arbitrary $k$-component mixtures & OOV-safe featurization:** Remove the hardcoded `max_mix = 2` + `"CO"` dummy placeholder molecule in favor of masked weighted pooling over $1 \dots k$ components, and include explicit fallback/unknown buckets for unseen elements, charges, and valences instead of crashing.
* **Deduplicated $O(N)$ inference & training:** `sm2` re-featurized and re-encoded the same solute $N^2$ times (and reloaded `.pt` weights from disk on every HTTP request). **3.0 rule:** Encode each unique molecule *once* per batch/query; only the lightweight interaction head runs over pairs.

### Engineering, Security & Distribution Fixes
* Consolidate the three diverging codebases (V1, V2, `cosmonaut`) into one clean workspace.
* Remove undeclared dependencies (e.g., `smal`), unmaintained ML frameworks (`dgllife`/DGL), committed multi-MB binaries/JARs, unpinned CDN scripts (`unpkg.com`), `eval()`, and `shell=True` subprocess calls.
* Build automated testing (unit tests, finite-difference gradient checks, Ketcher-derived sketcher behavioral tests, CI) from day one.
* Provide structured outputs (JSON/CSV/API + CLI + interactive UI), not just static server-rendered Matplotlib SVGs.

---

## 3. Target Workspace Architecture (`sm3/`)

All Solvmate 3.0 development lives inside `sm3/` as a modular Cargo workspace:

```text
sm3/
├── ROADMAP-SOLVMATE-3.MD
├── Cargo.toml                  # Workspace manifest
├── public_domain_data/         # Verbatim BigSolDB 2.2 (Zenodo 22648301, CC-BY-4.0)
├── experiments/                # Reproducible benchmarks, ablations & reference results
├── crates/
│   ├── solvmate-chem/          # Pure-Rust chemistry core & solvent parser
│   ├── solvmate-nn/            # Tensor, arena autograd, GNN, Accelerate/AMX, least-squares
│   ├── solvmate-sketcher/      # Headless 2D small-molecule sketcher state machine & rules
│   ├── solvmate-cli/           # Training, evaluation, ablation, and CLI ranking
│   └── solvmate-web/           # WASM frontend, Web Worker inference, SVG/Canvas UI
└── web/                        # Thin static HTML/CSS/Worker shell (zero backend)
```

### Estimated Codebase Size (~7,500 – 10,500 LOC)

| Crate / Subsystem | Est. LOC | Scope |
| :--- | :---: | :--- |
| `solvmate-chem` | 2,000 – 3,000 | OpenSMILES parser/writer, sanitization, valence, Hückel aromaticity, ring & stereo perception, graph featurizer, Molfile V2000 I/O, embedded solvent/synonym/mixture/temperature parser |
| `solvmate-nn` | 1,800 – 2,500 | `Tensor`, tiled `matmul` + `Accelerate` `cblas_sgemm` FFI, arena reverse-mode autograd (`~15` ops), lean GNN (`GINEConv` / `D-MPNN` + gated attention readout), Siamese pairwise + absolute models, AdamW, `std::thread::scope` batching, least-squares solver, binary checkpoint I/O, finite-difference gradient tests |
| `solvmate-sketcher` | 3,000 – 4,500 *(+800–1,500 with SMILES→2D layout)* | Headless 2D editor state machine (`Event -> Vec<DrawCmd>`), hit-testing, angle snapping, ring fusion, stereo wedges → OpenSMILES, undo/redo, V2000 paste, Ketcher behavioral test suite |
| `solvmate-web` & `solvmate-cli` | 700 – 1,200 | WASM bindings, Web Worker runner, interactive SVG bar/T-curve charts, Canvas2D/SVG sketcher renderer, CLI subcommands |

---

## 4. Key Technical Decisions & Benchmarks

### A. Model Architecture & MacBook Training Strategy
* **Move from `NNConv` + 3-layer `Set2Set` to `GINEConv` or `D-MPNN` + Gated Attention Readout:**
  * `NNConv` projects every bond to a full $64 \times 64 = 4{,}096$-element matrix, dominating both LOC and CPU compute.
  * `GINEConv` / `D-MPNN` with $D = 64\text{–}128$ typically matches or exceeds molecular property accuracy while cutting backprop code roughly in half and running **5–10× faster** on both CPU and WASM.
* **Mini Arena Reverse-Mode Autograd (`Vec<Node>` + `TensorId` handles):**
  * Cleaner to iterate on architectures than hand-derived per-layer backward passes, avoids `Rc<RefCell<...>>` overhead, and only requires finite-difference gradient checks on ~15 primitive ops.
* **Apple Silicon Acceleration (Zero Cargo Crates):**
  * Link macOS's built-in `Accelerate.framework` (`#[cfg(target_os = "macos")] #[link(name = "Accelerate", kind = "framework")]`) for `cblas_sgemm` on Apple AMX (~1–4 TFLOPS `f32`).
  * Pack mini-batches into a single disjoint super-graph so GEMM dimensions saturate AMX.
  * Parallelize non-GEMM/batch work with `std::thread::scope` (setting `VECLIB_MAXIMUM_THREADS=1` when parallelizing outside GEMM to avoid P-core oversubscription) + `-C target-cpu=native` for ARM NEON SIMD.
  * Expected training time on an Apple Silicon MacBook (lean GNN + unique-molecule batching, ~200 epochs): **~2–8 minutes** (roughly ~1.5–4× slower than an entry cloud GPU like T4, and ~5–15× slower than an RTX 4090/A100, while ~10–50× faster than naive pure Rust).
* **Compact Model Weights for Browser Delivery:**
  * Current V2 checkpoints are 6.9 MB + 4.8 MB (`f32`). With a Siamese solvent encoder and `f16` storage, 3.0 weights drop to **~3–4 MB** total — served as static binary files cached in browser `CacheStorage`/`IndexedDB`, separate from the `.wasm` binary.

### B. Solvent Parsing Without Java/OPSIN
* Replace the 12 MB OPSIN JAR + OpenJDK runtime with an embedded Rust dictionary of ~500–2,000 common organic solvents, IUPAC names, English/German variants, and lab abbreviations (`THF`, `DMSO`, `EtOAc`, `ACN`, `MTBE`, etc., <50 KB compressed), plus a structured parser for mixtures (`EtOH / Water 1:1`), ratios, temperatures (`50C`, `323K`), and direct SMILES fallback.

### C. Spec-Driven 2D Molecule Sketcher (`solvmate-sketcher`)
Rather than rebuilding all of Ketcher (~150k+ LOC with reactions, polymers, R-groups), scope strictly to **single small-molecule drawing & editing** using a behavioral specification derived from Ketcher:
* **Architecture:** Pure headless state machine `EditorState::handle(InputEvent) -> Vec<DrawCmd>` decoupled from the thin Canvas2D/SVG browser shim so ~95% of interaction rules run as fast deterministic `cargo test`s.
* **Essential "feels-like-Ketcher" UX rules to encode in the spec:**
  1. Ghost previews on hover before clicking (bonds & ring templates).
  2. Smart sprout angles (120° on degree-1 atoms, outward reflex bisector on degree-2, widest angular gap on degree-3).
  3. Mouse-side ring fusion when hovering a ring template over an existing bond.
  4. Inward-offset, shortened double-bond strokes inside rings.
  5. Smart implicit-hydrogen label alignment (`HO` on the left vs. `OH` on the right; `H2N` vs. `NH2`).
  6. Hover-key element shortcuts (`c`, `n`, `o`, `f`, `s`, `p`, `b`, etc.), bond cycling, stereo wedges/hashes, `+`/`-` charge, select/move, pan/zoom, snapshot undo/redo, and Molfile V2000 copy/paste.
* **SMILES → 2D Coordinate Layout:** Handle chains, branches, and standard fused rings in-canvas, while always providing a direct SMILES text input so complex bridged/macrocyclic drug molecules never block ranking.

---

## 5. Phased Implementation Plan

### Phase 0 — Workspace & Tooling Scaffolding
- [ ] Initialize `sm3/Cargo.toml` workspace and crate skeletons (`solvmate-chem`, `solvmate-nn`, `solvmate-sketcher`, `solvmate-cli`, `solvmate-web`).
- [ ] Configure `wasm32-unknown-unknown` build target, formatting/linting (`rustfmt`, `clippy`), and automated CI test pipeline.

### Phase 1 — `solvmate-chem` (De-Risk Prototype #1)
- [ ] Implement core `Molecule`, `Atom`, `Bond` representation, OpenSMILES parser & canonical writer.
- [ ] Implement valence/implicit-H calculation, Kekulization, Hückel aromaticity perception, ring perception (sizes 3–8), basic stereochemistry (`@`/`@@`, `/`/`\`), and rule-based H-bond donor/acceptor perception.
- [x] Validate parse & featurization coverage against 100% of `sm3/public_domain_data/BigSolDBv2.2.csv` (Zenodo `22648301`, CC-BY-4.0 — 125,752 records, 1,835 unique molecular SMILES).
- [ ] Implement the embedded solvent/synonym dictionary + mixture/ratio/temperature parser with strict `Result`-based error reporting and unit tests.
- [ ] Implement Molfile V2000 parser/writer.

### Phase 2 — `solvmate-nn` Autograd & MacBook AMX Benchmark (De-Risk Prototype #2)
- [ ] Implement dense `Tensor` + pure-Rust fallback `matmul` + `#[cfg(target_os = "macos")]` Apple `Accelerate` `cblas_sgemm` FFI.
- [ ] Implement arena-based reverse-mode autograd (`add`, `sub`, `mul`, `matmul`, `reshape`, `concat`, `relu`/`silu`, `sigmoid`, `tanh`, `scatter_add`, `segment_softmax`, `sum`/`mean`, `layer_norm`).
- [ ] Write finite-difference numerical gradient checks (`f64`) verifying every primitive op and composite layer.
- [ ] Implement `GINEConv` / `D-MPNN` + gated attention readout + `AdamW` + packed super-graph batching + `std::thread::scope` multi-threading.
- [ ] Benchmark epoch runtime on MacBook and confirm target training speed (minutes per full run).

### Phase 3 — Solubility Models, Training Pipeline & Evaluation
- [ ] Implement **Siamese antisymmetric pairwise predictor** + **absolute solubility predictor** supporting arbitrary $k$-component mixtures and canonical temperature scaling.
- [ ] Implement deterministic, reproducible dataset splitting (scaffold / Butina clustering) and training CLI (`solvmate-cli train`, `solvmate-cli eval`).
- [ ] Address known V2 limitations:
  * Investigate ranking losses (ListNet / margin ranking) and per-solute weighting to reduce DMSO/DMF prior bias.
  * Integrate additional public solubility datasets (e.g., BigSolDB, AqSolDB, ionizable/salt data where available).
  * Train a lightweight deep ensemble (e.g., 5 seeds) for calibrated uncertainty intervals + Tanimoto applicability-domain (OOD) scoring.
- [ ] Implement least-squares ranker supporting **optional user-provided experimental anchor points** (e.g., 1–2 known measured solubilities to calibrate absolute $\log S$).
- [ ] Export compact `f16` binary checkpoints and verify numerical parity between native Rust and `wasm32`.

### Phase 4 — `solvmate-sketcher` (Spec-Driven 2D Editor)
- [ ] Audit Ketcher in the browser and document the complete set of small-molecule editing behavioral rules (clicks, drags, hovers, templates, fusion, shortcuts, undo/redo, copy/paste).
- [ ] Implement headless `EditorState` + geometry/snapping/ring-fusion engine + 2D stereo → OpenSMILES export.
- [ ] Encode all behavioral rules as automated headless `cargo test`s.
- [ ] Implement thin Canvas2D/SVG renderer in `solvmate-web` and verify visual/pointer parity in browser smoke tests.
- [ ] Add SMILES → 2D coordinate layout for chains, branches, and fused ring systems.

### Phase 5 — `solvmate-web` & `solvmate-cli` (3.0 Release)
- [ ] Run WASM model inference inside a **Web Worker** with cached static weight fetching (`CacheStorage`/`IndexedDB`) so the UI never blocks.
- [ ] Build interactive SVG/Canvas **ranking bar charts** and **temperature solubility curves** with:
  * Hover tooltips (solvent structure/name, exact $\log S$, uncertainty bar)
  * Unit switcher (`log S [mol/L]`, `mg/mL`, `g/L`)
  * Live solvent-parsing preview (showing canonical name, SMILES, ratio, temperature, and inline error badges for typos)
  * Direct SMILES / Molfile paste alongside the built-in sketcher
  * CSV and SVG export
- [ ] Polish `solvmate-cli` (`rank`, `t-curve`, `batch`, `train`, `finetune`) as a single zero-dependency static binary.

---

## 6. Nice-to-Have & Post-3.0 Enhancements

* **Experimental anchor UI:** Allow chemists to enter 1–2 known experimental solubilities (or melting point $T_m$) in the web UI to anchor the least-squares solver and sharpen absolute predictions.
* **Physical & green-chemistry overlays:** Annotate solvents with boiling/melting points (shading out T-curve regions outside the liquid range), ICH Q3C residual solvent class, and CHEM21/GSK green solvent scores.
* **Crystallization advisor:** Automatically highlight top **cooling crystallization** candidates (steep $\Delta S / \Delta T$ within liquid range) and **solvent / anti-solvent** pairs (high-solubility solvent + low-solubility miscible anti-solvent).
* **Batch screening in the browser:** Drag-and-drop a CSV/SDF of multiple solutes and export a solute × solvent solubility matrix entirely client-side.
* **Local fine-tuning (`solvmate-cli finetune`):** Let pharma/academic labs adapt 3.0 weights to proprietary in-house screens locally on a laptop.
* **Optional Python wheel (`solvmate-py` via PyO3):** Expose the zero-dependency Rust inference engine as `pip install solvmate` for scripting in Jupyter/RDKit workflows without PyTorch, DGL, or Java.
