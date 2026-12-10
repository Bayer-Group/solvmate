# Roadmap: Solvmate 3.0 (Pure Rust + WebAssembly)

## 1. Vision & Architectural Philosophy

**Solvmate 3.0** re-imagines Solvmate as a **self-contained, mostly dependency-free Rust codebase** covering the entire stack — cheminformatics, GNN training & inference, solvent/mixture parsing, 2D molecule sketching, interactive plotting, CLI, and a **zero-backend static web application** compiled to WebAssembly (WASM).

### Core Goals
* **Single-language consistency:** Training, inference, featurization, CLI, and browser frontend share the exact same Rust crates — eliminating train/serve skew by construction.
* **Zero-backend, zero-install web app:** Everything runs client-side in the browser (WASM + Web Worker) and can be hosted as static files (e.g., GitHub Pages) or opened offline/air-gapped. Proprietary pharmaceutical structures never leave the user's machine.
* **Eliminate fragile & risky dependencies:** No Docker, Conda, Python runtime, unmaintained `dgllife`/DGL, RDKit C++ bindings, Java/OpenJDK + OPSIN JAR, or multi-MB third-party JS/React editor bundles.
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
* Build automated testing (unit tests, finite-difference gradient checks, sketcher behavioral tests, CI) from day one.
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

### Shipped Codebase Size (`~17,000 LOC`, 0 external Cargo crates, 0 npm packages)

| Crate / Subsystem | Shipped Scope |
| :--- | :--- |
| `solvmate-chem` | OpenSMILES parser & permutation-invariant canonical writer (`@`/`@@`, `/`/`\`), backtracking Kekulizer, valence/radicals, Hückel aromaticity, ring (3–8) & HBD/HBA perception, OOV-safe graph featurizer, Molfile V2000 I/O, embedded solvent/synonym/mp/bp dictionary & mixture/temperature parser |
| `solvmate-nn` | Arena reverse-mode autograd, tiled pure-Rust GEMM + macOS `Accelerate` `cblas_sgemm` AMX FFI, `GINEConv` + gated attention readout, Siamese antisymmetric model with configurable temperature heads (`Mlp`, `VantHoff`, `Apelblat`), `AdamW`, parent-grouped BigSolDB 2.2 loader/evaluator, weighted least-squares ranker with multi-T anchor calibration, `SM3W` `f16`/`f32` checkpoints, finite-difference gradient tests |
| `solvmate-sketcher` | Headless 2D editor state machine (`Event -> Vec<DrawCmd>`), hit-testing, smart sprouting, mouse-side ring fusion, stereo wedges → canonical OpenSMILES, SMILES → 2D coordinate layout, undo/redo, V2000 I/O, automated `R1`–`R27` behavioral test suite |
| `solvmate-web` & `solvmate-cli` | Raw C-ABI WASM bridge (`~484 KiB`), Web Worker inference with `CacheStorage`, collapsible Canvas2D sketcher, interactive SVG bar & T-curve charts (linear/log scale, liquid-range shading, CSV/SVG export), and standalone CLI (`train`, `eval`, `ablation`, `ablation-temp`, `rank`, `t-curve`) |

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
  * **Measured on Apple Silicon MacBook:** `351.4 GFLOPS` via Accelerate AMX (`6.5×` over pure-Rust NEON), **~0.50 s/epoch** (`~31 s` for a full 60-epoch training run on `122,249` BigSolDB v2.2 observations; see `sm3/experiments/README.md`).
* **Physics-Informed Thermodynamic Heads (`VantHoff` & Orthogonalized `Apelblat`):**
  * Instead of feeding raw temperature features into an unconstrained MLP, the model predicts solvent-specific thermodynamic parameters $(A, B)$ (`VantHoff`) or $(A, B, C)$ (`Apelblat` / Clarke–Glew centered at $T_0 = 298.15\text{ K}$), exposing apparent enthalpy of solution $\Delta H_\text{sol}(u, v) = 19.145\,B(u, v)\text{ kJ/mol}$ directly and enabling **~10–30× faster analytical T-curve inference**.
  * Within-solvent temperature pairs cancel $\Delta A(a \to a) \equiv 0$ identically, supervising solvent-specific $B$ and $C$ without crystal-lattice offset noise.
* **Compact Model Weights for Browser Delivery:**
  * Shipped `f16` binary checkpoint (`SM3W`, `198,726` parameters): **`388.2 KiB`** (~30× smaller than Solvmate 2.0's `11.7 MB` checkpoints), paired with a **`~484 KiB`** zero-dependency `.wasm` binary cached in browser `CacheStorage`.

### B. Solvent Parsing Without Java/OPSIN
* Replace the 12 MB OPSIN JAR + OpenJDK runtime with an embedded Rust dictionary of ~500–2,000 common organic solvents, IUPAC names, English/German variants, and lab abbreviations (`THF`, `DMSO`, `EtOAc`, `ACN`, `MTBE`, etc., <50 KB compressed), plus a structured parser for mixtures (`EtOH / Water 1:1`), ratios, temperatures (`50C`, `323K`), and direct SMILES fallback.

### C. Spec-Driven 2D Molecule Sketcher (`solvmate-sketcher`)
Scope strictly to **single small-molecule drawing & editing** using an explicit behavioral specification (`SKETCHER_SPEC.md`, rules `R1`–`R27`):
* **Architecture:** Pure headless state machine `EditorState::handle(InputEvent) -> Vec<DrawCmd>` decoupled from the thin Canvas2D/SVG browser shim so ~95% of interaction rules run as fast deterministic `cargo test`s.
* **Core 2D small-molecule UX rules encoded in the spec:**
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
- [x] Initialize `sm3/Cargo.toml` workspace and crate skeletons (`solvmate-chem`, `solvmate-nn`, `solvmate-sketcher`, `solvmate-cli`, `solvmate-web`).
- [x] Configure `wasm32-unknown-unknown` build target, strict formatting/linting (`rustfmt`, `clippy -D warnings`), and reproducible offline builds (`--offline`, 0 external crates).

### Phase 1 — `solvmate-chem` (De-Risk Prototype #1)
- [x] Implement core `Molecule`, `Atom`, `Bond` representation, OpenSMILES parser & permutation-invariant canonical writer (`@`/`@@`, `/`/`\`, radicals).
- [x] Implement valence/implicit-H calculation, backtracking Kekulization, Hückel aromaticity perception, ring perception (sizes 3–8), stereochemistry (`@`/`@@`, `/`/`\`), hybridization, and rule-based H-bond donor/acceptor perception.
- [x] Validate parse & featurization coverage against 100% of `sm3/public_domain_data/BigSolDBv2.2.csv` (Zenodo `22648301`, CC-BY-4.0 — 125,752 records, 1,835 unique molecular SMILES).
- [x] Implement the embedded solvent/synonym/mp/bp dictionary + order-independent mixture/ratio/temperature parser with strict `Result`-based error reporting and unit tests.
- [x] Implement UTF-8-safe Molfile V2000 parser/writer with Kekulized aromatic bond export.

### Phase 2 — `solvmate-nn` Autograd & MacBook AMX Benchmark (De-Risk Prototype #2)
- [x] Implement dense tensor ops + tiled pure-Rust fallback `matmul` + `#[cfg(target_os = "macos")]` Apple `Accelerate` `cblas_sgemm` FFI.
- [x] Implement arena-based reverse-mode autograd (`add`, `sub`, `mul`, `scale`, `matmul`, `concat_cols`, `gather`, `scatter_add`, `segment_softmax`, `segment_sum`, `relu`, `silu`, `sigmoid`, `tanh`, `layer_norm`, `mse_loss`, `huber_loss`).
- [x] Write finite-difference numerical gradient checks verifying every primitive op, `MolEncoder`, and `SolvmateModel::forward_training_batch` across all 3 temperature heads (`Mlp`, `VantHoff`, `Apelblat`).
- [x] Implement `GINEConv` + gated attention readout + `AdamW` (weight decay on all weight matrices + global grad-norm clipping) + packed super-graph batching.
- [x] Benchmark epoch runtime on Apple Silicon (`351.4 GFLOPS`, `6.5×` AMX speedup, `~0.50 s/epoch`).

### Phase 3 — Solubility Models, Training Pipeline & Evaluation
- [x] Implement **Siamese antisymmetric pairwise predictor** + **absolute / physics-informed thermodynamic heads** (`Mlp`, `VantHoff`, `Apelblat`) supporting arbitrary $k$-component mixtures and canonical Kelvin temperature scaling.
- [x] Implement deterministic, reproducible **parent-grouped solute-disjoint** dataset splitting (preventing hydrate/salt/enantiomer/tautomer leakage) and training/ablation CLI (`solvmate-cli train`, `eval`, `ablation`, `ablation-temp`).
- [x] Run reproducible 3-way framing and temperature-law ablations documented in `sm3/experiments/README.md` (Joint multi-task improves cross-solvent Spearman $\rho$ by `+0.113` over pure absolute regression; physics-informed thermodynamic heads improve $\Delta H_\text{sol}$ accuracy and within-solute slope ranking).
- [x] Implement weighted least-squares ranker supporting **optional user-provided experimental anchor points** (including multi-temperature ridge calibration of $\Delta H_\text{sol}$).
- [x] Export compact `f16` binary checkpoints (`SM3W`, `388.2 KiB`) with header/dimension/finiteness validation and native/`wasm32` parity.
- [ ] *Post-3.0 modeling enhancements:* multi-seed ensembles for uncertainty intervals, Tanimoto applicability-domain (OOD) scoring, and additional public datasets (AqSolDB, ionizable/salt screens).

### Phase 4 — `solvmate-sketcher` (Spec-Driven 2D Editor)
- [x] Document the complete small-molecule editing behavioral rules (`SKETCHER_SPEC.md`, `R1`–`R27`).
- [x] Implement headless `EditorState` + geometry/snapping/ring-fusion engine + 2D stereo wedge/hash → canonical OpenSMILES export.
- [x] Encode all behavioral rules (`R1`–`R27`) plus roundtrip & fusion regressions as automated headless `cargo test`s.
- [x] Implement thin Canvas2D renderer in `sm3/web/` and verify visual/pointer parity in browser smoke tests.
- [x] Add SMILES → 2D coordinate layout for chains, branches, and fused ring systems.

### Phase 5 — `solvmate-web` & `solvmate-cli` (3.0 Release)
- [x] Run WASM model inference inside a **Web Worker** with cached static weight fetching (`CacheStorage`) and local `.sm3` upload support so the UI never blocks.
- [x] Build interactive SVG **ranking bar charts** and **temperature solubility curves** with:
  * Hover tooltips (solvent name, exact $\log S$, concentration, $\Delta H_\text{sol}$, mp/bp & liquid-range warnings)
  * Unit switcher (`log S [mol/L]`, `mg/mL`, `g/L`) + Linear/Log concentration axis toggle on T-curves
  * Live solvent-parsing preview badges (mixtures, temperatures, mp/bp liquid-range warnings, inline parse errors)
  * Collapsible built-in 2D sketcher alongside direct SMILES and Molfile V2000 import/export
  * Experimental anchor calibration UI + custom solvent preset slots (`localStorage`)
  * CSV and SVG export
- [x] Ship `solvmate-cli` (`train`, `eval`, `ablation`, `ablation-temp`, `rank`, `t-curve`) as a single zero-dependency static binary.

---

## 6. Nice-to-Have & Post-3.0 Enhancements

* **Uncertainty & applicability domain:** 5-seed ensemble predictions with calibrated error bars and Tanimoto nearest-neighbor OOD flags.
* **Green-chemistry overlays:** Annotate solvents with ICH Q3C residual solvent class and CHEM21/GSK green solvent scores alongside the shipped mp/bp liquid-range checks.
* **Crystallization advisor:** Automatically highlight top **cooling crystallization** candidates (steep $\Delta S / \Delta T$ within liquid range) and **solvent / anti-solvent** pairs (high-solubility solvent + low-solubility miscible anti-solvent).
* **Batch screening in the browser & CLI (`solvmate-cli batch`):** Drag-and-drop a CSV/SDF of multiple solutes and export a solute × solvent solubility matrix entirely client-side.
* **Local fine-tuning (`solvmate-cli finetune`):** Let pharma/academic labs adapt 3.0 weights to proprietary in-house screens locally on a laptop.
* **Optional Python wheel (`solvmate-py` via PyO3):** Expose the zero-dependency Rust inference engine as `pip install solvmate` for scripting in Jupyter/RDKit workflows without PyTorch, DGL, or Java.
