# Solvmate 3.0

## About

A practical application for recommending organic solvents and predicting temperature-dependent solubility, described in:

> **Solvmate 3.0–Physics-informed pairwise graph networks for temperature-dependent solvent recommendation in the browser**  
> Jan Wollschläger · *ChemRxiv* (20 December 2026) · [DOI](https://doi.org/10.26434/chemrxiv.15014508/v1)
>
> To reproduce the results of the preprint, see release [`v3.0-preprint-arxiv`](https://github.com/jmwoll/solvmate/releases/tag/v3.0-preprint-arxiv).

> [!TIP]
> Try it out here: https://bayer-group.github.io/solvmate/

Given a solute structure (drawn in the built-in 2D sketcher or entered as SMILES / MDL Molfile V2000) and a list of candidate solvents or mixtures (names, abbreviations, ratios, temperatures, or SMILES), Solvmate 3.0 ranks solvents by predicted solubility, estimates temperature-dependent solubility curves with apparent enthalpy of solution ($\Delta H_\text{sol}$), and supports optional calibration against known experimental measurements.

## Screenshots
Predict Ranking:
<img width="1012" height="848" alt="image" src="https://github.com/user-attachments/assets/3ddf2a83-f035-46aa-b4a4-d146448d912c" />

Predict Temperature Curve:
<img width="1008" height="855" alt="image" src="https://github.com/user-attachments/assets/907de313-bf0c-42f1-b7dc-1ca6808f35f8" />

## Dataset & Reproducible Benchmarks (v3.0)

Solvmate 3.0 is trained on the verbatim public **BigSolDB v2.2** dataset stored in [`sm3/public_domain_data/`](sm3/public_domain_data/README.md) (Zenodo `22648301`, CC-BY-4.0 — `122,249` valid `LogS(mol/L)` measurements across `1,624` unique organic solutes and `72` solvents).

Full reproduction commands and leak-free parent-grouped ablation tables (3-way Absolute vs. Relative vs. Joint framing ablation and MLP vs. van 't Hoff vs. Apelblat temperature-law ablation) are documented in [`sm3/experiments/README.md`](sm3/experiments/README.md) (for the exact preprint snapshot, see release [`v3.0-preprint-arxiv`](https://github.com/jmwoll/solvmate/releases/tag/v3.0-preprint-arxiv)).

## Citation

**Solvmate 3.0 (current version):**

Jan Wollschläger.
*Solvmate 3.0–Physics-informed pairwise graph networks for temperature-dependent solvent recommendation in the browser.*
*ChemRxiv*. 20 December 2026.
DOI: https://doi.org/10.26434/chemrxiv.15014508/v1

**Solvmate 1.0 (v1.0 — original publication):**

> **Solvmate – A hybrid physical/ML approach to solvent recommendation leveraging a rank-based problem framework**  
> Wollschläger, J. & Montanari, F. · *Digital Discovery* (2024), 3(9), 1749–1760 · [DOI](https://doi.org/10.1039/D4DD00138A) · [Preprint](https://chemrxiv.org/engage/chemrxiv/article-details/662f451f418a5379b0012795)

---

## Roadmap

```text
roadmap/
├── v1.0/
│   └── Initial solubility recommender based on a physics/ML hybrid,
│       as described in the publication.
├── v2.0/
│   └── Port to a differential GNN / message-passing neural network
│       architecture, plus usability improvements.
├── v3.0/
│   └── Rewrite in Rust, including many UI enhancements and a hardened
│       security model (complete sandbox, no dependencies).
├── * v3.1 (current version)/
│   └── More physically accurate temperature following using the
│       Apelblat model.
└── v3.2 (planned)/
    └── Incorporate additional public data sources and UI refinements.
```

 
### Limitations
Limitations that are currently known:
- Both v1.0 and v2.0 models tend to be biased towards the usually good solvents, e.g. DMSO and
  and DMF often occupy the top rank, even for highly unpolar compounds.
- Very similar solvents are hard to differentiate (e.g. 2-propanol vs. 1-propanol vs. 1-butanol)
- Salts / charged groups are heavily underrepresented in the training data, and typically very large
  errors are observed here.[^A]
- Only works well for drug-like compounds.

> In case any other limitations/bugs are found, please file an issue in the github repository here:
> https://github.com/Bayer-Group/solvmate/issues
> or contact us by email otherwise (see publications for contact information). 

[^A]: This is really mostly a limitation coming from the limited available data. We would be very happy to hear from (publically available) organic solubility datasets with charged solutes, and
would readily integrate them into training of the models.



---

Technical Information

---


## Architecture Overview (`sm3/`)

Solvmate 3.0 is a self-contained workspace in [`sm3/`](sm3/) with **zero external Cargo crates** and **zero npm/CDN dependencies**:

- [`sm3/crates/solvmate-chem`](sm3/crates/solvmate-chem): OpenSMILES parser & permutation-invariant canonical writer, backtracking Kekulizer, Hückel aromaticity & stereo perception, OOV-safe graph featurizer, Molfile V2000 I/O, and an embedded solvent/mixture/temperature parser with melting/boiling-point metadata.
- [`sm3/crates/solvmate-nn`](sm3/crates/solvmate-nn): Arena reverse-mode autograd, pure-Rust GEMM + macOS Apple `Accelerate` (`cblas_sgemm` AMX) FFI, `GINEConv` molecular encoders, Siamese antisymmetric pairwise + physics-informed thermodynamic heads (`van 't Hoff` & orthogonalized `Apelblat`), weighted least-squares ranker with experimental anchor calibration, and compact `f16` (`SM3W`) checkpoints.
- [`sm3/crates/solvmate-sketcher`](sm3/crates/solvmate-sketcher): Headless 2D small-molecule sketcher state machine (`R1`–`R27`) with SMILES-to-2D layout and Molfile V2000 import/export.
- [`sm3/crates/solvmate-cli`](sm3/crates/solvmate-cli): Standalone CLI for training, evaluation, reproducible ablations, solvent ranking, and temperature curves.
- [`sm3/crates/solvmate-web`](sm3/crates/solvmate-web) & [`sm3/web`](sm3/web): WebAssembly + Web Worker browser workbench with collapsible 2D sketcher, interactive SVG ranking & temperature-curve plots, unit switching (`log S`, `mg/mL`, `g/L`), and CSV/SVG export.

## Getting Started (v3.0)

### Prerequisites

Install Rust (`rustup`) and the `wasm32-unknown-unknown` target (or run `./sm3/dev_setup_macos.sh` on macOS):

```bash
rustup target add wasm32-unknown-unknown
```

### Build, Test, and Train a Checkpoint

From the repository root:

```bash
cd sm3

# Run all offline workspace unit & integration tests
cargo test-all

# Build the optimized WebAssembly module for the browser workbench
cargo wasm
cp target/wasm32-unknown-unknown/wasm-release/solvmate_web.wasm web/

# Train a compact (~388 KiB f16) Apelblat model on public BigSolDB v2.2 (~30s on Apple Silicon)
RUSTFLAGS="-C target-cpu=native" cargo run --offline --release -p solvmate-cli -- \
  train \
  --data public_domain_data/BigSolDBv2.2.csv \
  --out web/solvmate3.sm3 \
  --epochs 60 \
  --hidden 96 \
  --layers 3 \
  --temp-head apelblat \
  --seed 42
```

### Run the Browser Workbench

Serve `sm3/web/` with any static HTTP server (no backend server or container required):

```bash
python3 -m http.server 8080 --directory sm3/web
```

Then open `http://127.0.0.1:8080/` in your browser.

### CLI Usage

```bash
cd sm3

# Rank candidate solvents for Aspirin (with an optional experimental anchor)
cargo run --offline --release -p solvmate-cli -- \
  rank \
  --model web/solvmate3.sm3 \
  --solute "CC(=O)Oc1ccccc1C(=O)O" \
  --solvents "n-Heptane,Toluene,THF,Acetone,Ethyl acetate,Ethanol,EtOH / Water 1:1,Water,DMSO,DMF" \
  --anchor "ethanol=-0.35"

# Sweep temperature-dependent solubility curves (-10 °C to 70 °C)
cargo run --offline --release -p solvmate-cli -- \
  t-curve \
  --model web/solvmate3.sm3 \
  --solute "CC(=O)Oc1ccccc1C(=O)O" \
  --solvents "ethanol,acetone,water" \
  --start -10 --end 70 --step 10
```

