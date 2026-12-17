# Chemprop v2 (`MulticomponentMPNN`) vs. Solvmate 3.0 — 3-Seed Baseline Comparison

**Branch:** `compare-chemprop`  
**Chemprop Baseline:** `chemprop 2.3.1` (`MulticomponentMPNN`: two separate 2D `BondMessagePassing` D-MPNN encoders, `d_h = 300`, `depth = 3`, `shared = False`, `MeanAggregation`, `BatchNorm`, `RegressionFFN`, temperature extra descriptors `x_d = [t_lin, t_vh]`, `637,801` parameters, `30` epochs, `batch_size = 512`, `NoamLR`, best-`val_loss` `ModelCheckpoint`)  
**Solvmate 3.0:** Siamese `GINEConv` (`hidden = 96`, `layers = 3`, `temp_head = apelblat`, joint `abs = 0.4 / pair = 1.0`, `198,726` parameters, `60` epochs, `388.2 KiB` `f16` checkpoint)  
**Shared Training Protocol:** Exact identical parent-grouped, solute-disjoint `BigSolDB v2.2` splits (`80% / 10% / 10%` across `1,624` solutes / `122,249` observations) for **`3` seeds (`42, 43, 44`)**, exported via `solvmate export-splits`.

---

## Executive Summary

Across identical 3-seed parent-grouped `BigSolDB v2.2` splits (`seeds = 42, 43, 44`) and strictly BigSolDB-disjoint external benchmarks (**SolProp**, **MixtureSolDB**, **ONSC**, and **Novartis OOD**):

1. **Solvmate 3.0 consistently outperforms Chemprop v2 on cross-solvent ranking — the primary practical metric — on every benchmark:**
   - **BigSolDB v2.2 TEST (in-domain):** Cross-Solvent $\rho = \mathbf{0.697 \pm 0.051}$ vs. `0.638 ± 0.033` (**`+0.060`**); All-Cond $\rho = \mathbf{0.807 \pm 0.029}$ vs. `0.713 ± 0.026` (**`+0.093`**).
   - **Pooled All External (Pure Only, `n = 165` paired CS25 solutes):** Cross-Solvent $\rho = \mathbf{0.666 \pm 0.022}$ vs. `0.606 ± 0.034` (**paired $\Delta\rho = +0.072$**, `95% CI [+0.035, +0.108]`, Wilcoxon $p = 6.28 \times 10^{-5}$, **`101` wins vs. `44` losses**).
   - **MixtureSolDB Pure Endpoints (`n = 21` CS25):** Cross-Solvent $\rho = \mathbf{0.845 \pm 0.025}$ vs. `0.597 ± 0.091` (**paired $\Delta\rho = +0.248$**, $p = 4.47 \times 10^{-3}$, `13` wins vs. `2` losses).
   - **ONSC Solid Ambient Pure (`n = 139` paired CS25):** Cross-Solvent $\rho = \mathbf{0.667 \pm 0.020}$ vs. `0.601 ± 0.042` (**paired $\Delta\rho = +0.080$**, $p = 1.70 \times 10^{-4}$, `86` wins vs. `38` losses).
   - **Novartis OOD (3-Way SM1 vs. Chemprop vs. SM3, `n = 294`):** SM3 $\rho = \mathbf{0.497 \pm 0.004}$ ($\tau_b = \mathbf{0.416 \pm 0.005}$) vs. Chemprop `0.481 ± 0.065` ($\tau_b = 0.400 \pm 0.057$) vs. SM1 xTB `0.460 ± 0.005` (**paired SM3 vs. Chemprop $\Delta\rho = +0.016$**, $p = 4.01 \times 10^{-3}$, `178` wins vs. `116` losses; **16× lower cross-seed std** for SM3).
2. **Solvmate 3.0's physics-informed Apelblat + pairwise temperature supervision cuts temperature-slope and enthalpy errors roughly in half:**
   - **BigSolDB v2.2 TEST:** Within-Solvent $\Delta T$ MAE = **`0.122 ± 0.002`** vs. `0.254 ± 0.013` (**`2.1×` lower**); $\Delta H_\text{sol}$ MAE = **`10.0 ± 0.2` kJ/mol** vs. `21.5 ± 1.0` kJ/mol (**`2.2×` lower**).
   - **Pooled All External (Pure Only):** $\Delta T$ MAE = **`0.278 ± 0.027`** vs. `0.494 ± 0.010` (**`1.8×` lower**); $\Delta H_\text{sol}$ MAE = **`17.0 ± 1.8` kJ/mol** vs. `27.6 ± 0.6` kJ/mol (**`1.6×` lower**).
3. **Balanced trade-off on absolute $\log_{10} S$ and extreme-temperature extrapolation:**
   - On in-domain **BigSolDB TEST**, **SolProp `CombiSolu-Exp`**, **MixtureSolDB Pure**, and **ONSC**, both models achieve comparable observation-weighted absolute $\log_{10} S$ MAE (SM3 slightly better on all four: e.g., `0.674` vs. `0.716` on BigSolDB TEST, `0.654` vs. `0.676` on `CombiSolu-Exp`).
   - On **`SolProp CombiSolu-Exp-HighT`** (`273–593 K`, up to `+167 K` above BigSolDB's maximum temperature), Chemprop's unconstrained regression head achieves lower absolute $\log S$ MAE (`1.202 ± 0.062` vs. `1.660 ± 0.204`) and higher all-condition $\rho$ (`0.972` vs. `0.926`, $p = 5.16 \times 10^{-3}$) — which also nudges Pooled Pure obs-weighted MAE slightly in Chemprop's favor (`0.996` vs. `1.015`) — whereas SM3 still maintains substantially better local temperature-slope physics ($\Delta T$ MAE `0.541` vs. `0.897`; $\Delta H_\text{sol}$ MAE `36.4` vs. `46.7` kJ/mol).
4. **Solvmate 3.0 achieves these gains at a tiny fraction of Chemprop's size and compute cost — and supports zero-shot binary mixtures:**
   - **`3.2×` fewer parameters** (`198,726` vs. `637,801`), **`~19×` smaller checkpoint** (`388.2 KiB` vs. `7.33 MB`), **`~25–77×` faster training** (`31.2 s` vs. `2,419.7 s` mean wall-clock on Apple M5 CPU), zero runtime dependencies / browser WASM deployment, and native zero-shot binary-mixture support (`MixtureSolDB BinaryMixtures` = **`n/a`** for standard 2-component Chemprop v2).

---

## 1. Main 3-Seed Benchmark Comparison (`mean ± std` over seeds `42, 43, 44`)

All external datasets strictly exclude every solute appearing anywhere in `BigSolDB v2.2` (canonical SMILES, stereo/salt/hydrate-stripped parent connectivity key, `PubChem_CID`, or `CAS`). Metrics follow the exact Experiment 5 definitions.

| Benchmark | Model | Unseen Solutes *(CS25)* | Obs | All-Cond $\rho$ | Cross-Solvent $\rho$ *(~25 °C)* | Cross-Solvent $\tau_b$ | Abs $\log S$ MAE | $\Delta T$ MAE | $\Delta H_\text{sol}$ MAE (kJ/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BigSolDB v2.2 TEST** *(in-domain)* | **SM3** | `163` *(~133)* | `11,320–11,801` | **`0.807 ± 0.029`** | **`0.697 ± 0.051`** | `0.715 ± 0.022` *(all)* | **`0.674 ± 0.029`** | **`0.122 ± 0.002`** | **`10.0 ± 0.2`** |
| | **Chemprop v2** | `163` *(~133)* | `11,320–11,801` | `0.713 ± 0.026` | `0.638 ± 0.033` | `0.635 ± 0.019` *(all)* | `0.716 ± 0.027` | `0.254 ± 0.013` | `21.5 ± 1.0` |
| **SolProp `CombiSolu-Exp`** *(243–364 K)* | **SM3** | `33` *(15)* | `794` | **`0.808 ± 0.011`** | **`0.670 ± 0.036`** | **`0.568 ± 0.033`** | **`0.654 ± 0.063`** | **`0.209 ± 0.005`** | **`10.5 ± 0.5`** |
| | **Chemprop v2** | `33` *(15)* | `794` | `0.795 ± 0.043` | `0.614 ± 0.117` | `0.505 ± 0.110` | `0.676 ± 0.051` | `0.365 ± 0.002` | `25.6 ± 0.4` |
| **SolProp `CombiSolu-Exp-HighT`** *(273–593 K)* | **SM3** | `34` *(1)* | `417` | `0.926 ± 0.037` | `0.667 ± 0.231` | `0.556 ± 0.193` | `1.660 ± 0.204` | **`0.541 ± 0.102`** | **`36.4 ± 6.8`** |
| | **Chemprop v2** | `34` *(1)* | `417` | **`0.972 ± 0.004`** | `0.600 ± 0.346` | `0.556 ± 0.385` | **`1.202 ± 0.062`** | `0.897 ± 0.029` | `46.7 ± 1.2` |
| **MixtureSolDB Pure Endpoints** *(252–383 K)* | **SM3** | `50` *(21)* | `1,130` | **`0.822 ± 0.012`** | **`0.845 ± 0.025`** | **`0.799 ± 0.017`** | **`0.972 ± 0.027`** | **`0.179 ± 0.010`** | **`12.3 ± 0.7`** |
| | **Chemprop v2** | `50` *(21)* | `1,130` | `0.732 ± 0.016` | `0.597 ± 0.091` | `0.561 ± 0.087` | `0.989 ± 0.064` | `0.250 ± 0.003` | `21.0 ± 0.4` |
| **MixtureSolDB Binary Mixtures** *(zero-shot)* | **SM3** *(Exp 5, s42)* | `78` *(77)* | `9,372` | **`0.788`** | **`0.797`** | **`0.733`** | **`0.784`** | **`0.118`** | **`10.3`** |
| | **Chemprop v2** | *n/a* | *n/a* | *n/a* | *n/a* | *n/a* | *n/a* | *n/a* | *n/a* |
| **ONSC Solid Ambient Pure** *(~25 °C)* | **SM3** | `2,422` *(147)* | `4,687` | **`0.712 ± 0.017`** | **`0.667 ± 0.020`** | **`0.574 ± 0.026`** | **`1.029 ± 0.011`** | — | — |
| | **Chemprop v2**\* | `2,390` *(140)* | `4,602` | `0.601 ± 0.042` | `0.601 ± 0.042` | `0.518 ± 0.047` | `1.034 ± 0.033` | — | — |
| **Pooled All External (Pure Only)** | **SM3** | `2,490` *(174)* | `7,028` | **`0.743 ± 0.015`** | **`0.666 ± 0.022`** | **`0.578 ± 0.025`** | `1.015 ± 0.010` | **`0.278 ± 0.027`** | **`17.0 ± 1.8`** |
| | **Chemprop v2**\* | `2,456` *(167)* | `6,943` | `0.705 ± 0.030` | `0.606 ± 0.034` | `0.524 ± 0.041` | **`0.996 ± 0.022`** | `0.494 ± 0.010` | `27.6 ± 0.6` |
| **Novartis OOD** *(18 solvents, ordinal 1–4)* | **SM3** | `310` *(294)* | `5,550` | **`0.497 ± 0.004`** | **`0.497 ± 0.004`** | **`0.416 ± 0.005`** | *n/a (ordinal)* | — | — |
| | **Chemprop v2** | `310` *(294)* | `5,550` | `0.481 ± 0.065` | `0.481 ± 0.065` | `0.400 ± 0.057` | *n/a (ordinal)* | — | — |
| | *SM1 xTB ET100 (ref)* | `310` *(294)* | `5,550` | `0.460 ± 0.005` | `0.460 ± 0.005` | `0.376 ± 0.004` | *n/a (ordinal)* | — | — |

*\*RDKit parsing note on ONSC:* `32` of the `2,422` raw ONSC spreadsheet solutes (`85` observations, `7` CS25 solutes) fail RDKit aromaticity/kekulization sanitization (e.g., malformed spreadsheet SMILES) and are dropped by Chemprop while pure-Rust SM3 parses them. **All paired statistical tests in Section 2 compare strictly on the exact shared RDKit-parseable solute intersection** (`n = 139` CS25 on ONSC; `n = 165` CS25 on Pooled Pure).  
*Additional BigSolDB v2.2 TEST metrics (3-seed mean ± std):* SM3 $R^2 = \mathbf{0.436 \pm 0.013}$ vs. Chemprop `0.384 ± 0.039`; SM3 $\Delta H_\text{sol}$ Pearson $r = \mathbf{0.409 \pm 0.055}$ vs. `0.324 ± 0.107`; SM3 within-solute $\Delta H_\text{sol}$ $\rho = \mathbf{0.316 \pm 0.011}$ vs. `0.242 ± 0.123`.

---

## 2. Paired Per-Solute Statistical Tests (`SM3 − Chemprop v2`, 3-Seed Mean per Solute)

Each solute's score is averaged across seeds `42, 43, 44`, restricted to the exact shared finite solute set, and tested with a 5,000-sample paired bootstrap 95% CI and two-sided Wilcoxon signed-rank test:

| Benchmark | Metric | Paired $n$ | Mean Chemprop | Mean SM3 | $\Delta$ (`SM3 − CP`) | 95% Bootstrap CI | Wilcoxon $p$ | SM3 / Tie / CP Wins |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SolProp `CombiSolu-Exp`** | Cross-Solvent $\rho$ | `15` | `0.614` | **`0.670`** | `+0.056` | `[-0.091, +0.179]` | `0.121` | `11 / 0 / 4` |
| | All-Cond $\rho$ | `31` | `0.795` | **`0.809`** | `+0.013` | `[-0.059, +0.080]` | `0.273` | `14 / 8 / 9` |
| **SolProp `CombiSolu-Exp-HighT`** | All-Cond $\rho$ | `34` | **`0.972`** | `0.926` | `-0.046` | `[-0.104, -0.002]` | **`5.16 × 10⁻³`** | `2 / 18 / 14` |
| **MixtureSolDB Pure Endpoints** | Cross-Solvent $\rho$ | `21` | `0.597` | **`0.845`** | **`+0.248`** | `[+0.092, +0.445]` | **`4.47 × 10⁻³`** | **`13 / 6 / 2`** |
| | All-Cond $\rho$ | `48` | `0.732` | **`0.822`** | `+0.090` | `[-0.016, +0.204]` | `0.195` | `16 / 17 / 15` |
| **ONSC Solid Ambient Pure** | Cross-Solvent $\rho$ | `139` | `0.599` | **`0.679`** | **`+0.080`** | `[+0.041, +0.119]` | **`1.70 × 10⁻⁴`** | **`86 / 15 / 38`** |
| | All-Cond $\rho$ | `140` | `0.601` | **`0.679`** | **`+0.078`** | `[+0.038, +0.121]` | **`9.98 × 10⁻⁴`** | **`87 / 5 / 48`** |
| **Pooled All External (Pure)** | Cross-Solvent $\rho$ | `165` | `0.602` | **`0.674`** | **`+0.072`** | `[+0.035, +0.108]` | **`6.28 × 10⁻⁵`** | **`101 / 20 / 44`** |
| | All-Cond $\rho$ | `228` | `0.701` | **`0.735`** | **`+0.033`** | `[+0.003, +0.063]` | **`2.97 × 10⁻²`** | **`107 / 34 / 87`** |
| **Novartis OOD** | Cross-Solvent $\rho$ | `294` | `0.481` | **`0.497`** | **`+0.016`** | `[+0.004, +0.029]` | **`4.01 × 10⁻³`** | **`178 / 0 / 116`** |

Notice also the **seed-to-seed stability** on `Novartis OOD`: Chemprop v2 spans `0.406, 0.515, 0.522` across seeds `42, 43, 44` (`std = 0.065`), whereas SM3 stays tightly clustered at `0.501, 0.497, 0.493` (`std = 0.004`, **16× lower variance**).

---

## 3. Applicability Domain: `Pooled All External (Pure)` by Max ECFP4 Tanimoto Similarity

Computed on the shared RDKit-parseable solutes (`3`-seed mean per solute; Max ECFP4 Tanimoto against the `seed = 42` BigSolDB v2.2 training parents):

| Max Tanimoto Bin | Shared Solutes (`n`) | CS25 (`n`) | SM3 All-Cond $\rho$ | Chemprop All-Cond $\rho$ | SM3 CS25 $\rho$ | Chemprop CS25 $\rho$ | SM3 Per-Sol MAE | Chemprop Per-Sol MAE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0 - 0.1` | `2` | `0` | — | — | — | — | **`0.890`** | `1.019` |
| `0.1 - 0.2` | `95` | `2` | `0.665` | **`0.758`** | `-0.133` | **`0.300`** | `1.704` | **`1.540`** |
| `0.2 - 0.3` | `542` | `28` | **`0.720`** | `0.613` | **`0.601`** | `0.513` | `1.355` | **`1.257`** |
| `0.3 - 0.4` | `662` | `27` | **`0.778`** | `0.734` | **`0.707`** | `0.623` | `1.290` | **`1.265`** |
| `0.4 - 0.5` | `450` | `34` | **`0.821`** | `0.757` | **`0.789`** | `0.664` | `1.100` | **`1.043`** |
| `0.5 - 0.6` | `380` | `33` | `0.766` | **`0.768`** | **`0.698`** | `0.665` | `0.941` | **`0.936`** |
| `0.6 - 0.7` | `216` | `31` | **`0.679`** | `0.639` | **`0.645`** | `0.599` | **`0.852`** | `0.865` |
| `0.7 - 0.8` | `80` | `9` | **`0.666`** | `0.620` | **`0.565`** | `0.496` | **`1.090`** | `1.151` |
| `0.8 - 0.9` | `14` | `0` | `0.690` | **`0.752`** | — | — | **`1.025`** | `1.171` |
| `0.9 - 1.0` | `15` | `1` | `0.655` | **`0.738`** | `0.667` | **`0.833`** | `2.296` | **`2.106`** |

Across **every single populated core drug-like bin (`0.2–0.8`)**, Solvmate 3.0 beats Chemprop v2 on Cross-Solvent $\rho$ by **`+0.033` to `+0.125`**, with the largest margins (`+0.088`, `+0.083`, `+0.125`) in the low-to-medium similarity OOD regime (`0.2–0.5`).

---

## 4. Model Scale, Speed & Practical Capabilities (Apple M5, 10 Cores, 16 GB RAM)

| Property | Chemprop v2.3.1 (`MulticomponentMPNN`) | Solvmate 3.0 (`GINEConv + Apelblat`) |
| :--- | :--- | :--- |
| **Parameters** | `637,801` | **`198,726` (`3.2×` smaller)** |
| **Checkpoint size on disk** | `7.33 MB` (`.ckpt`) | **`388.2 KiB` (`.sm3` `f16`, `~19×` smaller)** |
| **Training wall-clock (CPU, per seed)** | `2,419.7 s` (`40.3 min`, 3 seeds in parallel, 3 threads/seed) | **`31.2 s` (`~25–77×` faster, Apple Accelerate AMX)** |
| **Cross-solvent ranking (Pooled External Pure)** | $\rho = 0.606 \pm 0.034$ | **$\rho = 0.666 \pm 0.022$** ($p = 6.28 \times 10^{-5}$) |
| **Temperature-slope physics ($\Delta T$ / $\Delta H_\text{sol}$ MAE, BigSolDB)** | `0.254` / `21.5 kJ/mol` | **`0.122` / `10.0 kJ/mol` (`>2×` lower)** |
| **Zero-shot binary solvent mixtures** | *n/a* (standard 2-component MPNN) | **Built-in (`MixtureSolDB` $\rho = 0.788$, CS25 $\rho = 0.797$)** |
| **User experimental anchors at inference** | Not supported natively | **Built-in WLS anchor calibration** |
| **Runtime & deployment** | Python + PyTorch + Lightning + RDKit | **Zero-dependency Rust binary + browser WASM** |

---

## 5. Exact Reproduction Commands

All artifacts created by the runner live under `sm3/experiments/chemprop_vs_sm3/`:
- Runner script: [`run_chemprop_vs_sm3.py`](./run_chemprop_vs_sm3.py)
- Aggregated JSON: [`results/summary.json`](./results/summary.json)
- Publication-ready LaTeX table: [`results/chemprop_vs_sm3_table.tex`](./results/chemprop_vs_sm3_table.tex) (regenerable anytime with `--tex-only`)
- Per-solute public-domain table: [`results/chemprop_vs_sm3_public_domain_per_solute.tsv`](./results/chemprop_vs_sm3_public_domain_per_solute.tsv)
- Ignored scratch/cache directory: `.cache/` (Python env, exported splits, checkpoints, `MPLCONFIGDIR`)

### Step 1 — Create the isolated Python 3.11 + Chemprop v2 environment

Run from the repository root:

```bash
mamba create -y -p sm3/experiments/chemprop_vs_sm3/.cache/env python=3.11 pip numpy pandas scipy rdkit
sm3/experiments/chemprop_vs_sm3/.cache/env/bin/pip install "chemprop>=2.1" "lightning>=2.2" "torch>=2.2" openpyxl
```

*(macOS Apple Silicon note: if conda's `libomp.dylib` conflicts with PyTorch's bundled `torch/lib/libomp.dylib` causing `OMP: Error #15/#179`, unify them with a single symlink inside `.cache/env`:)*

```bash
ln -sf ../../../../libomp.dylib \
  sm3/experiments/chemprop_vs_sm3/.cache/env/lib/python3.11/site-packages/torch/lib/libomp.dylib
```

### Step 2 — Build `solvmate-cli` in release mode

```bash
cd sm3
RUSTFLAGS="-C target-cpu=native" cargo build --offline --release -p solvmate-cli
cd ..
```

### Step 3 — Train all 3 Chemprop v2 seeds (`42, 43, 44`) and run the full evaluation

Option A — **single end-to-end command** (sequential seeds):

```bash
MPLCONFIGDIR=sm3/experiments/chemprop_vs_sm3/.cache/mpl \
  sm3/experiments/chemprop_vs_sm3/.cache/env/bin/python \
  sm3/experiments/chemprop_vs_sm3/run_chemprop_vs_sm3.py \
  --seeds 42,43,44 --epochs 30 --batch-size 512 --threads 8
```

Option B — **faster parallel training** (3 seeds concurrently, then combined SM3 training + evaluation):

```bash
for s in 42 43 44; do
  MPLCONFIGDIR=sm3/experiments/chemprop_vs_sm3/.cache/mpl \
    sm3/experiments/chemprop_vs_sm3/.cache/env/bin/python \
    sm3/experiments/chemprop_vs_sm3/run_chemprop_vs_sm3.py \
    --only-train-seed "$s" --epochs 30 --batch-size 512 --threads 3 &
done
wait

MPLCONFIGDIR=sm3/experiments/chemprop_vs_sm3/.cache/mpl \
  sm3/experiments/chemprop_vs_sm3/.cache/env/bin/python \
  sm3/experiments/chemprop_vs_sm3/run_chemprop_vs_sm3.py \
  --eval-only --seeds 42,43,44 --threads 8
```
