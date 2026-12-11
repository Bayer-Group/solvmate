# Solvmate 3.0

<img src="logo.png" alt="Solvmate Logo" width="260"/>

A practical application for the recommendation of organic solvents and temperature-dependent solubility prediction, based on the paper
*Solvmate - A hybrid physical/ML approach to solvent recommendation leveraging a rank-based problem framework*
(Digital Discovery **2024**, https://doi.org/10.1039/D4DD00138A;
preprint: https://chemrxiv.org/engage/chemrxiv/article-details/662f451f418a5379b0012795).

Given a solute structure (drawn in the built-in 2D sketcher or entered as SMILES / MDL Molfile V2000) and a list of candidate solvents or mixtures (names, abbreviations, ratios, temperatures, or SMILES), Solvmate 3.0 ranks solvents by predicted solubility, estimates temperature-dependent solubility curves with apparent enthalpy of solution ($\Delta H_\text{sol}$), and supports optional calibration against known experimental measurements.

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

## Dataset & Reproducible Benchmarks (v3.0)

Solvmate 3.0 is trained on the verbatim public **BigSolDB v2.2** dataset stored in [`sm3/public_domain_data/`](sm3/public_domain_data/README.md) (Zenodo `22648301`, CC-BY-4.0 — `122,249` valid `LogS(mol/L)` measurements across `1,624` unique organic solutes and `72` solvents).

Full reproduction commands and leak-free parent-grouped ablation tables (3-way Absolute vs. Relative vs. Joint framing ablation and MLP vs. van 't Hoff vs. Apelblat temperature-law ablation) are documented in [`sm3/experiments/README.md`](sm3/experiments/README.md).

---

# Solvmate 2.0
<img src="https://github.com/Bayer-Group/solvmate/blob/main/sm2/js/hydro_banner.svg" alt="Solvmate 2.0 Logo" width="600"/>

A practical web application for the recommendation of organic solvents
based on the paper 
*Solvmate - A hybrid physical/ML approach to solvent recommendation leveraging a rank-based problem framework* 
(Digital Discovery **2024**, https://doi.org/10.1039/D4DD00138A)
(preprint: https://chemrxiv.org/engage/chemrxiv/article-details/662f451f418a5379b0012795).

<img src="/figures/figure_webapp_2.svg" width="300" height="300">

Given a compound as SMILES, and set of solvents as IUPAC names,
the solvents are recommended in increasing solubility.

For the original version described in the publication, see v0.1 release under releases.

# Getting Started
## Installation
After cloning the repository,
```
git clone https://github.com/Bayer-Group/solvmate.git
```
change into the main repository where there is a Makefile containing a listing
of all commonly used operations.

### Running with docker
We recommend using docker, because it simplifies installation/running the web app.
Build the container with the command
```
make docker_build
```
from the main repository directory.

The server can then be run with
```
make docker_run
```
which will start a server at the port 8890.
In case another port is desired, adjust the docker command, e.g.
```
docker run --name solvmate-server -p 80:8890 solvmate:latest
```
would run the server on port 80, instead.

### Accessing the web app
Visit the web app at
```
http://127.0.0.1:8890/main
```

### Usage
After visiting the main url, we are presented with the frontend:
<img src="https://github.com/Bayer-Group/solvmate/blob/main/sm2/doc/usage_1.png" alt="screenshot" width="600"/>

First we click on "draw API" and are presented with an empty molecule editor canvas:

<img src="https://github.com/Bayer-Group/solvmate/blob/main/sm2/doc/usage_2.png" alt="screenshot" width="600"/>

We draw lenacapavir as an example molecule:

<img src="https://github.com/Bayer-Group/solvmate/blob/main/sm2/doc/usage_3.png" alt="screenshot" width="600"/>

After accepting the dialog a sketch of the molecule appears on the header of the main app:

<img src="https://github.com/Bayer-Group/solvmate/blob/main/sm2/doc/usage_5.png" alt="screenshot" width="600"/>

Next, we can select one of five solvent sets, from the solvents option:

<img src="https://github.com/Bayer-Group/solvmate/blob/main/sm2/doc/usage_6.png" alt="screenshot" width="600"/>

Solvents can be freely edited by the user in both IUPAC and SMILES formats. Commonly used abbreviations are also supported,
but we advise using IUPAC names that are convenient, while avoiding possible ambiguities caused from abbreviations.
Note that arbitrary solvents are supported.

<img src="https://github.com/Bayer-Group/solvmate/blob/main/sm2/doc/usage_7.png" alt="screenshot" width="600"/>

Finally, we click on rank to obtain a ranking of the different solvents.

<img src="https://github.com/Bayer-Group/solvmate/blob/main/sm2/doc/usage_8.png" alt="screenshot" width="600"/>

In the above picture, different solvents are ranked according to their solubility. on the vertical axis, more
suitable solvents are shown on the top, less suitable solvents (low predicted solubility) are shown on the bottom.
The horizontal axis gives a prediction of the absolute solubility log S of the compound in units of mol / L.
Absolute solubility calculations have to be seen critical, as they are largely influenced by the crystal lattice energy,
which is difficult to estimate.

### Limitations
Limitations that are currently known:
- Both v1.0 and v2.0 models tend to be biased towards the usually good solvents, e.g. DMSO and
  and DMF often occupy the top rank, even for highly unpolar compounds.
- Very similar solvents are hard to differentiate (e.g. 2-propanol vs. 1-propanol vs. 1-butanol)
- Salts / charged groups are heavily underrepresented in the training data, and typically very large
  errors are observed here.[^A]
- Only works well for drug-like compounds.
Have a look at the underlying datasets to see on what chemical space these models are trained on:
Open Notebook Science Solublity Challenge[^1] 
and *Towards the Prediction of Drug Solubility in Binary Solvent Mixtures at Various Temperatures Using Machine Learning*
by Bao et al.[^2]

> In case any other limitations/bugs are found, please file an issue in the github repository here:
> https://github.com/Bayer-Group/solvmate/issues
> or contact us by email otherwise (see publications for contact information). 

[^1]: https://figshare.com/articles/dataset/Open_Notebook_Science_Challenge_Solubility_Dataset/1514952?file=2217769
[^2]: https://www.researchsquare.com/article/rs-4170106/v1
[^A]: This is really mostly a limitation coming from the limited available data. We would be very happy to hear from (publically available) organic solubility datasets with charged solutes, and
would readily integrate them into training of the models.


