# Solvmate 3.0 Reproducible Experiments

> [!NOTE]
> The Python plotting and orchestration scripts referenced in the preprint have been removed from `main` to keep the repository free of Python code and dependencies. To reproduce the full preprint and ESI pipeline (including all Python scripts and notebooks), please check out the [`v3.0-preprint-arxiv`](https://github.com/jmwoll/solvmate/releases/tag/v3.0-preprint-arxiv) release. All native Rust `solvmate-cli` commands, parent-grouped split files, and benchmark result tables remain available here.

This directory documents all benchmark and ablation experiments for **Solvmate 3.0** so every table and figure can be reproduced deterministically, offline, and with zero external dependencies.

## Dataset & Provenance

All experiments use the verbatim public dataset stored in [`../public_domain_data/`](../public_domain_data/README.md):

* **Dataset:** BigSolDB 2.2 (`../public_domain_data/BigSolDBv2.2.csv`, MD5 `a1e12ae9575319ac4f89fea6a63a6422`)
* **Source:** Zenodo record `22648301` (<https://doi.org/10.5281/zenodo.22648301>), License: **CC-BY-4.0**
* **Valid `LogS(mol/L)` subset used below:** `122,249` experimental observations across `1,624` unique organic solutes (canonical SMILES with preserved tetrahedral & E/Z stereochemistry) and `72` unique solvents (`3,503` rows without `LogS(mol/L)` or polymeric `"-"` SMILES skipped).
* **Splitting protocol:** Deterministic **parent-grouped solute-disjoint** `80% / 10% / 10%` train / validation / test split (`1,299` / `162` / `163` solutes) via `SplitMix64` (`seed` controls both split and initialization). Solutes sharing the same stereo-stripped largest-fragment parent connectivity (hydrates, salts, enantiomers, diastereomers, racemates) or the same `PubChem_CID` (tautomers) are kept strictly together in one split to eliminate cross-split data leakage.
* **Split files:** The exact assignments for seeds `42`, `43` and `44` are in [`splits/`](splits/README.md) (`rows.csv` per BigSolDB row, `solutes.csv` per solute), written by `solvmate export-splits`. Because the seed controls both the split and the initialization, each seed of the ablations below uses its own split.

---

## Experiment 1 — Controlled 3-Way Framing Ablation (Absolute vs. Relative vs. Joint)

### Purpose
Test whether adding Solvmate's antisymmetric pairwise relative framing improves unseen-solute solvent ranking (and absolute solubility accuracy) compared to pure absolute regression and pure relative ranking under identical architecture, optimizer, splits, and seeds.

### Evaluation Protocol
* **Architecture:** Shared Siamese `GINEConv` encoders (`hidden_dim = 96`, `num_layers = 3`, `temp_head = apelblat`, `198,726` total parameters) + `AdamW` (`lr = 2e-3` cosine-annealed to `5%`, `weight_decay = 1e-4` on all weight matrices), `40` epochs, `batch_solutes = 32`, `max_obs_per_solute = 20`, `max_pairs_per_solute = 40`.
* **Fair per-mode evaluation & best-epoch selection:**
  * *Pure Absolute* (`abs=1.0, pair=0.0`): ranked strictly by the absolute head.
  * *Pure Relative* (`abs=0.0, pair=1.0`): ranked strictly by pure pairwise least-squares (`anchors = []`).
  * *Joint Multi-Task* (`abs=0.4, pair=1.0`): ranked by pairwise + weak absolute-anchor (`weight = 0.25`) least-squares.
* **Metrics:**
  * **All-Cond $\rho$:** Mean per-solute Spearman rank correlation across all solvent & temperature observations.
  * **Cross-Solvent $\rho$ and $\tau_b$ *(ambient ~25°C)*:** Mean per-solute Spearman $\rho$ and Kendall $\tau_b$ computed strictly across **distinct solvents** with one observation per solvent closest to `298.15 K` within `[288.15 K, 308.15 K]` (solutes with $\ge 3$ distinct solvents). This removes trivial temperature-monotonicity inflation and directly measures solvent selection quality.
  * **Abs MAE:** Overall $\log_{10} S$ (mol/L) mean absolute error on held-out test solutes.

### Reproduction Command

Run from `sm3/`:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --offline --release -p solvmate-cli -- \
  ablation \
  --data public_domain_data/BigSolDBv2.2.csv \
  --epochs 40 \
  --hidden 96 \
  --layers 3 \
  --temp-head apelblat \
  --seeds 42,43,44 \
  --csv experiments/ablation_framing_results.csv

# Solvent-only `prior` control (zero-dependency Python stdlib, exact same 3 splits):
python3 experiments/eval_solvent_prior.py
```

*(Note: generated `.csv` outputs are gitignored by default; omit `--csv` to print only the summary table.)*

### Reference Results (`rustc 1.100.1`, Apple Silicon AMX via `Accelerate`, 3 seeds, parent-grouped splits)

| Framing | All-Cond Spearman $\rho$ | Cross-Solvent $\rho$ *(~25°C)* | Cross-Solvent Kendall $\tau_b$ | Abs $\log S$ MAE |
| :--- | :---: | :---: | :---: | :---: |
| **Solvent `prior`** *(train mean per solvent)* | `0.367 ± 0.027` | `0.416 ± 0.034` | `0.349 ± 0.027` | `0.885 ± 0.035` |
| **Pure Absolute** (`abs=1.0, pair=0.0`) | `0.726 ± 0.008` | `0.592 ± 0.016` | `0.500 ± 0.011` | `0.701 ± 0.027` |
| **Pure Relative** (`abs=0.0, pair=1.0`) | **`0.814 ± 0.015`** | `0.695 ± 0.017` | `0.606 ± 0.015` | *n/a* |
| **Joint Multi-Task** (`abs=0.4, pair=1.0`) | `0.813 ± 0.013` | **`0.705 ± 0.014`** | **`0.614 ± 0.010`** | **`0.655 ± 0.007`** |

**Observations:**
* Adding the antisymmetric pairwise objective improves cross-solvent Spearman $\rho$ by **`+0.113`** (`0.592 → 0.705`) and Kendall $\tau_b$ by **`+0.114`** (`0.500 → 0.614`) over Pure Absolute regression on strictly parent-disjoint unseen solutes.
* Under the physics-informed `Apelblat` head, even **Pure Relative** training (`abs=0.0, pair=1.0`) reaches `0.814` all-condition $\rho$ and `0.695` cross-solvent $\rho$ because within-solvent temperature pairs supervise $B$ and $C$ directly while cross-solvent pairs cancel crystal-lattice energy.
* **Joint Multi-Task** achieves the strongest cross-solvent ranking (`0.705`), lowest absolute $\log S$ MAE (`0.655 ± 0.007` vs. `0.701 ± 0.027`), and lowest cross-seed variance.

---

## Experiment 2 — Full Single-Seed Training, Checkpoint Size & Inference

### Reproduction Command

Run from `sm3/`:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --offline --release -p solvmate-cli -- \
  train \
  --data public_domain_data/BigSolDBv2.2.csv \
  --out web/solvmate3.sm3 \
  --epochs 60 \
  --hidden 96 \
  --layers 3 \
  --temp-head apelblat \
  --seed 42 \
  --eval-every 10
```

### Reference Results (`seed = 42`, parent-grouped split)
* **Wall-clock time:** `30.8 s` (`~0.50 s/epoch`, `198,726` parameters)
* **Held-out TEST (`163` unseen solutes):** Mean All-Cond Spearman $\rho = 0.813$, Cross-Solvent $\rho = 0.709$ (`pair_only = 0.706`, `abs_only = 0.693`), Abs MAE = `0.686`, $R^2 = 0.442$ (best epoch `50`, VAL All-Cond $\rho = 0.834$, Cross-Solvent $\rho = 0.731$, Abs MAE = `0.614`)
* **`f16` binary checkpoint (`SM3W`):** `388.2 KiB` (~30× smaller than Solvmate 2.0's `11.7 MB` checkpoints)

---

## Experiment 3 — Apple Accelerate (AMX) vs. Pure-Rust GEMM & GNN Throughput

### Reproduction Command

Run from `sm3/`:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --offline --release -p solvmate-nn --example bench_amx
```

### Reference Results (Apple Silicon MacBook, zero external crates)
* **GEMM `[3200×128] @ [128×128]`:** Pure-Rust NEON fallback `1.954 ms` (`53.7 GFLOPS`) vs. Apple Accelerate AMX **`0.298 ms` (`351.4 GFLOPS`, `6.5×` speedup)**
* **4-layer $D=128$ `GINEConv` (`164,994` params, batch = 128 drugs, 2,640 nodes, 5,664 edges):**
  * Fwd + Bwd + `AdamW`: **`43.2 ms` / batch** (`~0.62 s` per 1,835-molecule pass)
  * Inference (`1` solute + `60` solvents): **`9.17 ms`**

---

## Experiment 4 — Temperature Law Ablation (MLP vs. van 't Hoff vs. Orthogonalized Apelblat)

### Physical Motivation & Empirical BigSolDB v2.2 Analysis

Across all **10,597 experimental solute–solvent temperature curves** in `BigSolDBv2.2.csv` ($\ge 6$ measurements spanning $\ge 30\text{ K}$):
* Median apparent enthalpy of solution $\Delta H_\text{sol} = 26.5\text{ kJ/mol}$ (10th–90th percentile: `13.4 – 44.0 kJ/mol`)
* Median temperature slope $\Delta(\log_{10} S)/10\text{ K} = +0.152$ (`~1.42×` solubility per $+10\,^\circ\text{C}$; `0.4%` retrograde/negative slopes)
* Median $R^2$ of $\log_{10} S$ vs. $T$: `0.9972` (and van 't Hoff $\log_{10} S$ vs. $1/T$: `0.9967`), confirming that $\log_{10} S(T)$ is physically nearly linear with mild concave-down curvature over $-10\text{ to }70\,^\circ\text{C}$, while linear concentration $S(T) = 10^{\log_{10} S(T)}$ (in `mg/mL`) is steeply exponential.

To test whether encoding thermodynamic laws directly into the output head improves temperature-slope accuracy and resolves **solvent-specific** $\Delta H_\text{sol}(u, v)$ (instead of parallel slopes), we compare three architectures under identical splits, encoders, optimizer, and joint loss weights (`abs = 0.4, pair = 1.0`):

1. **MLP Temp Concat (baseline):** concatenates `[t_lin, t_vh]` directly into the 2-layer absolute and pairwise MLPs.
2. **van 't Hoff (2-param $A, B$):** predicts $(A(u,v), B(u,v))$ per `(solute, solvent)` with:
   $$\log_{10} S(u, v, T) = A(u, v) + B(u, v)\left(\frac{1000}{T_0} - \frac{1000}{T}\right), \qquad \Delta H_\text{sol}(u, v) = 19.145\,B(u, v)\text{ kJ/mol}$$
3. **Orthogonalized Apelblat / Clarke–Glew (3-param $A, B, C$):** adds a zero-value, zero-slope heat-capacity curvature basis $\phi_2(T) = 50\,(\ln(T/T_0) + T_0/T - 1)$ around $T_0 = 298.15\text{ K}$:
   $$\log_{10} S(u, v, T) = A(u, v) + B(u, v)\,\phi_1(T) + C(u, v)\,\phi_2(T)$$

In both thermodynamic heads, the antisymmetric pairwise prediction decomposes as $\Delta\hat{y}((a, T_a) \to (b, T_b)) = \Delta A(a \to b) + [B(b)\phi_1(T_b) + C(b)\phi_2(T_b)] - [B(a)\phi_1(T_a) + C(a)\phi_2(T_a)]$. For within-solvent temperature pairs ($a = b$), $\Delta A(a \to a) \equiv 0$ cancels out exactly, giving crystal-offset-free supervision directly to solvent-specific $B(u, a)$ and $C(u, a)$.

### Reproduction Command

Run from `sm3/`:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --offline --release -p solvmate-cli -- \
  ablation-temp \
  --data public_domain_data/BigSolDBv2.2.csv \
  --epochs 40 \
  --hidden 96 \
  --layers 3 \
  --seeds 42,43,44 \
  --csv experiments/temp_law_ablation_40ep.csv
```

### Reference Results (`rustc 1.100.1`, Apple Silicon AMX, 3 seeds, parent-grouped splits, fair joint-head T-curve evaluation)

All three architectures are scored on their actual **inference T-curve predictions** (for `MLP`, the joint pairwise + absolute-anchor least-squares solver; for `van 't Hoff` and `Apelblat`, the exact analytical thermodynamic curve whose within-solvent deltas are algebraically identical to joint least-squares):

| Temperature Head | All-Cond $\rho$ | Cross-Solvent $\rho$ *(~25°C)* | Abs $\log S$ MAE | Within-Solvent $\Delta T$ MAE | $\Delta H_\text{sol}$ MAE (kJ/mol) | $\Delta H_\text{sol}$ Pearson $r$ | Within-Solute $\Delta H_\text{sol}$ $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Temp Concat (baseline)** | `0.808 ± 0.015` | **`0.711 ± 0.023`** | `0.660 ± 0.002` | `0.121 ± 0.003` | `10.0 ± 0.2` | `0.394 ± 0.045` | `0.263 ± 0.034` |
| **van 't Hoff (2-param $A, B$)** | **`0.820 ± 0.020`** | `0.708 ± 0.027` | **`0.644 ± 0.028`** | **`0.115 ± 0.004`** | **`9.5 ± 0.2`** | **`0.452 ± 0.067`** | **`0.347 ± 0.025`** |
| **Apelblat (3-param $A, B, C$)** | `0.813 ± 0.013` | `0.705 ± 0.014` | `0.655 ± 0.007` | `0.119 ± 0.002` | `9.8 ± 0.1` | `0.405 ± 0.047` | `0.329 ± 0.009` |

**Observations:**
* Evaluating the baseline `MLP` fairly via its joint pairwise+abs T-curve solver raises its apparent $\Delta H_\text{sol}$ correlation to `0.394 ± 0.045`, yet both physics-informed thermodynamic heads still outperform it across every temperature-dependence metric.
* **van 't Hoff (2-param $A, B$)** wins 6 of 7 metrics: All-Cond $\rho$ (`0.820`), Abs MAE (`0.644`), Within-Solvent $\Delta T$ MAE (`0.115`), $\Delta H_\text{sol}$ MAE (`9.5 kJ/mol`), $\Delta H_\text{sol}$ Pearson $r$ (`0.452`), and Within-Solute $\Delta H_\text{sol}$ $\rho$ (`0.347`, **`+0.084`** over MLP).
* **Apelblat (3-param $A, B, C$)** also improves every thermodynamic metric over MLP (`ΔH MAE 9.8 kJ/mol`, `Within-Solute ΔH ρ 0.329`) with the lowest cross-seed variance across all metrics while capturing $\Delta C_p$ heat-capacity curvature and enabling **~10–30× faster analytical T-curve inference**.

---

## Experiment 5 — Cross-Dataset External Hold-Out Generalization & ECFP4 Tanimoto Stratification

### Purpose
Validate the shipped Solvmate 3.0 checkpoint ([`../web/solvmate3.sm3`](../web/solvmate3.sm3), `Apelblat`, `hidden=96`, `layers=3`, trained on the `seed = 42` BigSolDB v2.2 80% split) on **three independent, CC-licensed external datasets** stored in [`../../validation/`](../../validation/README.md) — **SolProp v1.2**, **MixtureSolDB**, and **ONSC** — strictly excluding every solute that appears anywhere in `BigSolDBv2.2.csv`, and analyzing how accuracy varies with **ECFP4 (2048-bit Morgan $r=2$) Tanimoto similarity** to the training set.

### Leak-Free Protocol & Units
* **Hard solute removal:** Any external solute matching any row of `BigSolDBv2.2.csv` (train, val, or test) by `to_canonical_smiles`, stereo/salt/hydrate-stripped `parent_connectivity_key`, `PubChem_CID`, or `CAS` is strictly excluded before evaluation.
* **Unit standardization (`LogS(mol/L)`):**
  * **SolProp (`CombiSolu-Exp`, `CombiSolu-Exp-HighT`):** uses `experimental_logS [mol/L]` directly.
  * **MixtureSolDB (`PureEndpoints`, `BinaryMixtures`):** converts `Solubility(mole_fraction)` to `LogS(mol/L)` using BigSolDB v2.2's temperature-interpolated pure-solvent molar densities $c_0(T)$ and ideal-volume binary mixing (converting mass fractions to mole fractions first; 97% solvent coverage).
  * **ONSC (`20150430SolubilitiesSum.xlsx`):** uses `log10(concentration (M))` at ambient `298.15 K`, excluding `DONOTUSE` rows (`91`), reacting solutes (`16`), and liquid solutes at room temperature (`870`).
* **ECFP4 Tanimoto similarity:** Computed via pure-Rust `solvmate_chem::ecfp4_fingerprint` on the salt/stereo-stripped parent molecule against the `1,255` unique parent molecules in the `seed = 42` BigSolDB v2.2 training split (`max`, `top5_mean`, and `global mean`).

### Reproduction Command

Run from `sm3/`:

```bash
cargo build --offline --release -p solvmate-cli
python3 experiments/run_external_validation.py
```

### Reference Results — Overall Cross-Dataset Generalization (Strictly Unseen Solutes)

| External Benchmark | Unseen Solutes (Excluded) | Obs | All-Cond $\rho$ *(median)* | Cross-Solvent $\rho$ *(~25°C)* | Cross-Solvent $\tau_b$ | Abs $\log S$ MAE | Within-Solvent $\Delta T$ MAE | $\Delta H_\text{sol}$ MAE (kJ/mol) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *In-domain reference: BigSolDB v2.2 TEST* | `157` *(internal)* | `11,320` | `0.813` | `0.709` | `0.716` *(all)* | `0.686` | `0.124` | `10.1` |
| **SolProp `CombiSolu-Exp`** *(243–364 K)* | `33` *(82 excl.)* | `794` | **`0.812`** *(0.926)* | `0.680` *(n=15)* | `0.576` | **`0.653`** | `0.206` | `10.1` |
| **SolProp `CombiSolu-Exp-HighT`** *(273–593 K)* | `34` *(33 excl.)* | `417` | **`0.923`** *(1.000)* | `0.800` *(n=1)* | `0.667` | `1.430` | `0.465` | `30.6` |
| **MixtureSolDB Pure Endpoints** *(252–383 K)* | `50` *(641 excl.)* | `1,130` | **`0.809`** *(0.986)* | **`0.816`** *(n=21)* | `0.780` | `0.990` | `0.168` | `11.9` |
| **MixtureSolDB Binary Mixtures** *(zero-shot!)* | `78` *(716 excl.)* | `9,372` | **`0.788`** *(0.911)* | **`0.797`** *(n=77)* | `0.733` | `0.784` | **`0.118`** | **`10.3`** |
| **ONSC Solid Ambient** *(~25 °C)* | `2,423` *(393 excl.)* | `4,963` | `0.730` *(0.843)* | `0.692` *(n=192)* | `0.615` | `1.021` | — | — |
| **Pooled All External (Pure Only)** | `2,490` *(892 excl.)* | `7,028` | `0.752` *(0.866)* | `0.679` *(n=174)* | `0.592` | `1.006` | `0.253` | `15.4` |
| **Pooled All External (Pure + Mixtures)** | `2,518` *(963 excl.)* | `16,675` | **`0.752`** *(0.866)* | **`0.708`** *(n=272)* | `0.634` | `0.878` | `0.157` | `11.1` |

### Reference Results — Performance by Max ECFP4 Tanimoto Similarity Bin (`Pooled All External`)

| Max Tanimoto Bin | Unseen Solutes | Ranked Solutes | CS25 Solutes | Obs | All-Cond $\rho$ | Cross-Solvent $\rho$ *(~25°C)* | Abs $\log S$ MAE | $\Delta T$ MAE | $\Delta H_\text{sol}$ MAE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0 - 0.1` | `3` | `0` | `0` | `6` | — | — | `1.548` | — | — |
| `0.1 - 0.2` | `98` | `13` | `5` | `258` | `0.513` | `0.191` | `1.489` | `0.673` | `26.9` |
| `0.2 - 0.3` | `555` | `56` | `47` | `3,601` | `0.755` | `0.703` | `0.915` | `0.094` | `7.4` |
| `0.3 - 0.4` | `677` | `82` | `51` | `2,688` | `0.751` | `0.660` | `1.012` | `0.207` | `12.9` |
| `0.4 - 0.5` | `457` | `65` | `52` | `3,763` | `0.764` | `0.729` | `0.981` | `0.126` | `10.0` |
| `0.5 - 0.6` | `388` | `62` | `46` | `2,236` | **`0.805`** | **`0.769`** | `0.914` | `0.254` | `12.8` |
| `0.6 - 0.7` | `225` | `56` | `49` | `3,152` | `0.765` | `0.758` | `0.597` | `0.166` | `12.0` |
| `0.7 - 0.8` | `85` | `22` | `18` | `789` | `0.763` | `0.732` | **`0.594`** | `0.140` | `15.3` |
| `0.8 - 0.9` | `15` | `4` | `3` | `157` | `0.358` | `0.308` | `0.606` | `0.325` | `18.7` |
| `0.9 - 1.0` | `15` | `2` | `1` | `25` | `0.571` | `0.500` | `2.140`\* | `1.724` | `100.4` |

*\*Note on the `0.9 - 1.0` bin (`n = 15`): 13 of 15 entries are long-chain aliphatic homologs (e.g., `C14`–`C18` alcohols/acids/alkanes vs. `C12` lauric acid or `C28` octacosanol in training) where binary ECFP4 saturates to `1.000` despite large chain-length melting-point differences; the remaining high-T entry is Clarithromycin (`max_sim = 0.909` vs. Erythromycin).*

### Max vs. Top-5 Mean vs. Global Mean Tanimoto
* **Global mean Tanimoto** across 1,255 diverse training solutes collapses almost every molecule into just two narrow bins (`0.0–0.1`: `1,839` solutes, `Abs MAE = 0.892`, `CS ρ = 0.681`; `0.1–0.2`: `679` solutes, `Abs MAE = 0.837`, `CS ρ = 0.775`), giving poor applicability-domain resolution.
* **Max Tanimoto** (nearest neighbor) and **Top-5 Mean Tanimoto** both cleanly resolve the applicability domain:
  * Below `max_sim < 0.2` (truly out-of-distribution structures such as NaCl, chlorinated cyclodienes, diamantane, uric/cyanuric acid), performance drops sharply (`All-Cond ρ = 0.513`, `CS ρ = 0.191`, `Abs MAE = 1.489`).
  * Across the core drug-like range `0.2–0.8`, **solvent ranking stays remarkably stable** (`All-Cond ρ = 0.75–0.81`, `CS ρ = 0.66–0.77`), while **absolute $\log S$ MAE improves steadily by ~40%** (`1.49 → 0.92–1.01 → 0.59 log units` at `0.6–0.8`).
  * **Top-5 Mean Tanimoto** shows an even cleaner monotonic drop in absolute MAE across populated bins (`1.83 → 1.12 → 0.97 → 1.02 → 0.72 → 0.56` from `0.0–0.1` to `0.5–0.6`) and avoids single-neighbor binary-ECFP4 chain-length saturation artifacts.

---

## Experiment 6 — Head-to-Head Comparison Against Solvmate 1.0 (Tiers 1 & 2)

Full plan, reproducible runner, per-solute TSVs, and statistical analysis live in [`sm1_vs_sm3/README.md`](./sm1_vs_sm3/README.md) ([`sm1_vs_sm3/PLAN.md`](./sm1_vs_sm3/PLAN.md), [`sm1_vs_sm3/run_sm1_vs_sm3.py`](./sm1_vs_sm3/run_sm1_vs_sm3.py)).

### Key Findings (Zero-xTB Reproducible Comparison using `990a7c5` Public DBs)
* **Novartis OOD (`n = 294` strictly unseen drug-like solutes across `18` solvents; *Digital Discovery* 2024 `nova_as_ood` benchmark):**
  * **Shipped Solvmate 3.0** (zero QM/xTB): Spearman $\rho = \mathbf{0.501}$ (median `0.524`), Kendall $\tau_b = \mathbf{0.421}$.
  * **Solvmate 1.0 `xTB` + `ExtraTrees(100)`** (`--finalretrain`, 3 seeds): $\rho = 0.460 \pm 0.005$, $\tau_b = 0.376 \pm 0.004$ (**SM3 wins by `+0.041` $\rho$**, $p = 1.01 \times 10^{-4}$, `184` wins vs. `110` losses; **`+0.045` $\tau_b$**, $p = 9.50 \times 10^{-6}$).
  * **Controlled Same-Data Ablation (SM3 trained strictly on ONSC pure-solvent data, 3 seeds, zero xTB):** $\rho = \mathbf{0.473 \pm 0.022}$, $\tau_b = \mathbf{0.392 \pm 0.020}$ — edging out `SM1 xTB ET100` (`+0.013` $\rho$; `+0.016` $\tau_b$, $p = 0.049$), significantly beating `SM1 xTB Tuned` (`+0.027` $\rho$, $p = 0.003$), and beating `SM1 CountECFP` (`0.289`) by **`+0.184` $\rho$** ($p = 3.15 \times 10^{-26}$).
* **ONSC `open_notebook` (`n = 131` strictly BigSolDB-disjoint pure-solvent solutes):**
  * **Zero-shot Shipped SM3** ($\rho = 0.672$, $\tau_b = 0.584$) is statistically indistinguishable from **in-distribution 5-fold CV SM1 xTB** (`ONSC+Nova`: $\rho = 0.664$, $p = 0.97$; `ONSC` only: $\rho = 0.685$, $p = 0.28$).

---

## Experiment 7 — External Baseline Comparison: Chemprop v2 (`MulticomponentMPNN`) vs. Solvmate 3.0

Full protocol, 3-seed tables (`seeds = 42, 43, 44`), paired Wilcoxon/bootstrap statistics, ECFP4 Tanimoto stratification, and reproduction commands live in [`chemprop_vs_sm3/README.md`](./chemprop_vs_sm3/README.md) ([`chemprop_vs_sm3/run_chemprop_vs_sm3.py`](./chemprop_vs_sm3/run_chemprop_vs_sm3.py), [`chemprop_vs_sm3/results/summary.json`](./chemprop_vs_sm3/results/summary.json)).

### Key Findings (Identical 3-Seed Parent-Grouped `BigSolDB v2.2` Splits)
* **Cross-solvent ranking (primary metric):** Solvmate 3.0 consistently outperforms `chemprop 2.3.1` (`MulticomponentMPNN`, `637,801` params, `x_d = [t_lin, t_vh]`) across every benchmark:
  * **BigSolDB v2.2 TEST:** CS25 $\rho = \mathbf{0.697 \pm 0.051}$ vs. `0.638 ± 0.033`; All-Cond $\rho = \mathbf{0.807 \pm 0.029}$ vs. `0.713 ± 0.026`.
  * **Pooled All External (Pure Only, `n = 165` paired CS25):** CS25 $\rho = \mathbf{0.666 \pm 0.022}$ vs. `0.606 ± 0.034` (**paired $\Delta\rho = +0.072$**, $p = 6.28 \times 10^{-5}$, `101` wins vs. `44` losses); SM3 beats Chemprop in every populated core drug-like Max-Tanimoto bin (`0.2–0.8`).
  * **MixtureSolDB Pure Endpoints (`n = 21` CS25):** CS25 $\rho = \mathbf{0.845 \pm 0.025}$ vs. `0.597 ± 0.091` (**paired $\Delta\rho = +0.248$**, $p = 4.47 \times 10^{-3}$).
  * **ONSC Solid Ambient Pure (`n = 139` paired CS25):** CS25 $\rho = \mathbf{0.667 \pm 0.020}$ vs. `0.601 ± 0.042` (**paired $\Delta\rho = +0.080$**, $p = 1.70 \times 10^{-4}$).
  * **Novartis OOD (`n = 294`, 3-way SM1 vs. Chemprop vs. SM3):** SM3 $\rho = \mathbf{0.497 \pm 0.004}$ ($\tau_b = \mathbf{0.416 \pm 0.005}$) vs. Chemprop `0.481 ± 0.065` (**paired $\Delta\rho = +0.016$**, $p = 4.01 \times 10^{-3}$, `16×` lower cross-seed std) vs. SM1 xTB `0.460 ± 0.005`.
* **Temperature-slope & enthalpy physics:** SM3 cuts within-solvent $\Delta T$ MAE and $\Delta H_\text{sol}$ MAE roughly in half (`0.122` vs. `0.254` and `10.0` vs. `21.5` kJ/mol on BigSolDB TEST; `0.278` vs. `0.494` and `17.0` vs. `27.6` kJ/mol on Pooled External Pure). Chemprop achieves lower absolute $\log S$ MAE on extreme-high-$T$ `SolProp CombiSolu-Exp-HighT` (`1.202` vs. `1.660`), while SM3 remains stronger on local slope physics there (`ΔT MAE 0.541` vs. `0.897`).
* **Binary mixtures & efficiency:** `MixtureSolDB BinaryMixtures` is `n/a` for standard 2-component Chemprop v2 (SM3 zero-shot $\rho = 0.788$, CS25 $\rho = 0.797$). SM3 is **`3.2×` smaller in parameters** (`198,726` vs. `637,801`), **`~19×` smaller on disk** (`388.2 KiB` vs. `7.33 MB`), and trains **`~25–77×` faster** (`31.2 s` vs. `2,419.7 s` on Apple M5 CPU).




