# Solvmate 1.0 vs. Solvmate 3.0 — Tier 1 & Tier 2 Validation Report

**Branch:** `compare-sm-1`  
**Legacy Solvmate 1.0 Reference:** git commit `990a7c5` (`src/solvmate/`, `data/training_data__public_domain.db`, `data/xtb_features__public_domain.db`)  
**Solvmate 3.0 Reference:** `sm3/web/solvmate3.sm3` (`hidden=96`, `layers=3`, `Apelblat`, `388.2 KiB`, trained on `BigSolDB v2.2`, `seed=42`)

---

## Executive Summary

Across both **Tier 1** (strictly unseen out-of-distribution **Novartis** crystallization screen + **ONSC** 5-fold CV) and **Tier 2** (controlled **same-training-data** ablation on ONSC):

1. **Solvmate 3.0 significantly outperforms Solvmate 1.0 on the headline Novartis OOD benchmark** (*Digital Discovery* 2024 `nova_as_ood` protocol, **`294` strictly unseen ranked drug-like solutes**, `5,550` observations across `18` solvents):
   - **Shipped SM3 (zero xTB, zero QM):** Spearman $\rho = \mathbf{0.501}$ (median `0.524`), Kendall $\tau_b = \mathbf{0.421}$.
   - **SM1 xTB + ExtraTrees (100 trees, `--finalretrain`):** $\rho = 0.460 \pm 0.005$ (median `0.484`), $\tau_b = 0.376 \pm 0.004$.
   - **Paired gain (SM3 vs. SM1 xTB):** **`+0.041` $\rho$** (`95% CI [+0.021, +0.062]`, Wilcoxon $p = 1.01 \times 10^{-4}$, **`184` wins vs. `110` losses**); **`+0.045` $\tau_b$** ($p = 9.50 \times 10^{-6}$). Against paper-tuned SM1 (`SimpleGridSearchCV`, $\rho = 0.445$), the gain widens to **`+0.056` $\rho$** ($p = 4.43 \times 10^{-7}$, `192` wins vs. `102` losses).
2. **Even when restricted to the EXACT SAME small ONSC training set (`Tier 2`), Solvmate 3.0's pure-2D GNN matches or beats Solvmate 1.0's GFN2-xTB model — and crushes Solvmate 1.0's 2D fingerprint model:**
   - **SM3 trained strictly on ONSC (`8.4 s` training, zero xTB):** $\rho = \mathbf{0.473 \pm 0.022}$ (median `0.498`), $\tau_b = \mathbf{0.392 \pm 0.020}$ — edging out `SM1 xTB ET100` (`+0.013` $\rho$; **`+0.016` $\tau_b$**, $p = 0.049$), significantly beating `SM1 xTB Tuned` (**`+0.027` $\rho$**, $p = 0.0030$), and beating `SM1 CountECFP` by **`+0.184` $\rho$** ($p = 3.15 \times 10^{-26}$, `229` wins vs. `65` losses).
   - **Clean gain decomposition on Novartis OOD:** ~`+0.013` to `+0.027` $\rho$ comes from **architecture alone** (`GINEConv` vs. `xTB + ExtraTrees`, while eliminating minutes of per-solute QM compute), and an additional `+0.028` $\rho$ comes from training on **`BigSolDB v2.2`** (`1,299` vs. `438` solutes).
3. **On Solvmate 1.0's own home turf (ONSC `open_notebook`, `131` BigSolDB-disjoint solutes), zero-shot SM3 matches in-distribution 5-fold CV SM1:**
   - **Shipped SM3 (strictly zero-shot):** $\rho = 0.672$, $\tau_b = 0.584$.
   - **SM1 xTB 5-fold CV (`ONSC + Nova`, shipped v0.1 scope):** $\rho = 0.664 \pm 0.002$, $\tau_b = 0.570 \pm 0.002$ ($\Delta\rho = +0.008$, $p = 0.97$).
   - **SM1 xTB 5-fold CV (`ONSC` only, in-distribution):** $\rho = 0.685 \pm 0.002$, $\tau_b = 0.602 \pm 0.004$ ($\Delta\rho = -0.013$, $p = 0.28$, statistically indistinguishable).

**Takeaway:** Solvmate 3.0 preserves — and on unseen drug-like crystallization screens significantly exceeds — the solvent-ranking performance established in the Solvmate 1.0 publication, while removing the GFN2-xTB quantum-chemistry bottleneck and adding calibrated absolute $\log_{10} S$, analytical temperature curves $S(T)$ / $\Delta H_\text{sol}$, zero-shot binary mixtures, and millisecond browser/WASM inference.

---

## 1. Tier 1A & Tier 2 — Novartis Crystallization Screen OOD (`nova`)

### Protocol & Leak-Free Hygiene
- **Benchmark:** `nova` table from `990a7c5:data/training_data__public_domain.db` (`319` drug-like solutes, `5,712` rows, `18` organic solvents, ordinal solubility classes `1.0–4.0`).
- **Dual-sided strict leak removal:**
  - Excluded `1` solute overlapping `open_notebook` (diuron, `CN(C)C(=O)Nc1ccc(Cl)c(Cl)c1`, matched by both exact SMILES and RDKit parent connectivity key).
  - Excluded `8` solutes overlapping `BigSolDBv2.2.csv` (`3` canonical SMILES + `5` stereo/salt-stripped parent connectivity key matches via `solvmate validate-ext`).
  - Remaining: **`310` strictly unseen solutes** (`5,550` observations), of which **`294` solutes** have non-constant ground-truth solubility across the 18 solvents (the other `16` have identical class across all 18 solvents, making rank correlation undefined for all models).
- **SM1 reproduction fidelity:** Exact `scripts/build_pairs.py` logic (`MIN_LOG_S_DIFF_THRESHOLD = 0.01`, per-solute sqrt downsampling `N_min = 50`, `random_state = 123` -> `18,989` training pairs from `open_notebook`), exact `253`-dim precomputed GFN2-xTB ALPB vectors (`100%` cache hit for all solutes and solvents), `pairwise_reduction = "diff"` (`506` features), `to_absolute_strategy = "mean"`, averaged over `3` seeds (`42, 43, 44`).
- **Tier 2 same-data SM3:** Trained via `solvmate train` (`epochs=60`, `hidden=96`, `layers=3`, `temp_head=apelblat`, `3` seeds `42, 43, 44`) on deduplicated pure-solvent `open_notebook` rows (`437` solutes, `3,646` unique `(solute, solvent)` pairs at `298.15 K`). Note that `solvmate train` internally reserves `10%` for validation early-stopping and `10%` for internal test, so Tier 2 SM3 actually fits on **~80% (`~350` solutes)** of ONSC vs. SM1's `100%` (`438` solutes) — making Tier 2 a conservative test of SM3's architecture.

### Results — Novartis OOD (`n = 294` strictly unseen ranked solutes)

| Model | Training Data | Requires xTB? | Mean Spearman $\rho$ | Median $\rho$ | Mean Kendall $\tau_b$ | Train Time *(1 seed)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SM1 `CountECFP` + ExtraTrees (100)** | ONSC (`438` solutes) | No (2D FP) | `0.289 ± 0.010` | `0.294` | `0.241 ± 0.007` | `174.7 s` |
| **SM1 `xTB` Absolute + ExtraTrees (100)** | ONSC (`438` solutes) | **Yes** | `0.406 ± 0.015` | `0.408` | `0.333 ± 0.013` | `2.9 s`* |
| **SM1 `xTB` Pairwise + Tuned CV** *(paper)* | ONSC (`438` solutes) | **Yes** | `0.445 ± 0.029` | `0.463` | `0.363 ± 0.025` | `21.5 s`* |
| **SM1 `xTB` Pairwise + ExtraTrees (100)** | ONSC (`438` solutes) | **Yes** | `0.460 ± 0.005` | `0.484` | `0.376 ± 0.004` | `10.7 s`* |
| **SM3 `GINEConv` (Tier 2 Same-Data)** | ONSC pure (`~350` tr / `~44` val) | **No** | `0.473 ± 0.022` | `0.498` | `0.392 ± 0.020` | `8.4 s` |
| **SM3 `GINEConv + Apelblat` (Shipped)** | BigSolDB v2.2 (`1,299` tr) | **No** | **`0.501`** | **`0.524`** | **`0.421`** | `30.8 s` |

*\*SM1 train times exclude GFN2-xTB quantum-chemistry generation time (23 ALPB single-point runs per molecule), which was precomputed in `xtb_features__public_domain.db`.*

### Paired Statistical Tests on Novartis OOD (`n = 294`, 5,000-sample Bootstrap & Wilcoxon Signed-Rank)

| Comparison (`B` vs. `A`) | $\Delta\rho$ (`B − A`) | 95% Bootstrap CI ($\Delta\rho$) | Wilcoxon $p$ ($\rho$) | Wins / Ties / Losses ($\rho$) | $\Delta\tau_b$ (`B − A`) | Wilcoxon $p$ ($\tau_b$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SM3 Shipped** vs. **SM1 xTB ET100** | **`+0.041`** | `[+0.021, +0.062]` | **`1.01 × 10⁻⁴`** | **`184 / 0 / 110`** | **`+0.045`** | **`9.50 × 10⁻⁶`** |
| **SM3 Shipped** vs. **SM1 xTB Tuned** | **`+0.056`** | `[+0.035, +0.077]` | **`4.43 × 10⁻⁷`** | **`192 / 0 / 102`** | **`+0.058`** | **`2.26 × 10⁻⁸`** |
| **SM3 Shipped** vs. **SM1 CountECFP** | **`+0.212`** | `[+0.180, +0.245]` | **`5.23 × 10⁻²⁵`** | **`225 / 0 / 69`** | **`+0.179`** | **`3.43 × 10⁻²⁵`** |
| **SM3 ONSC (Same-Data)** vs. **SM1 xTB ET100** | `+0.013` | `[-0.005, +0.031]` | `9.44 × 10⁻²` | `174 / 0 / 120` | **`+0.016`** | **`4.94 × 10⁻²`** |
| **SM3 ONSC (Same-Data)** vs. **SM1 xTB Tuned** | **`+0.027`** | `[+0.008, +0.046]` | **`3.01 × 10⁻³`** | **`179 / 0 / 115`** | **`+0.029`** | **`8.14 × 10⁻⁴`** |
| **SM3 ONSC (Same-Data)** vs. **SM1 CountECFP** | **`+0.184`** | `[+0.156, +0.211]` | **`3.15 × 10⁻²⁶`** | **`229 / 0 / 65`** | **`+0.150`** | **`1.03 × 10⁻²⁵`** |

### Novartis OOD Stratified by Max ECFP4 Tanimoto Similarity to BigSolDB v2.2 Training Set

| Max Tanimoto Bin | Solutes (`n`) | SM1 `CountECFP` $\rho$ | SM1 `xTB ET100` $\rho$ | SM3 `ONSC` (Same-Data) $\rho$ | SM3 `Shipped` $\rho$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0 – 0.2` | `7` | `0.259` | `0.514` | **`0.554`** | `0.545` |
| `0.2 – 0.3` | `86` | `0.231` | `0.440` | `0.494` | **`0.526`** |
| `0.3 – 0.4` | `114` | `0.266` | `0.464` | `0.508` | **`0.516`** |
| `0.4 – 0.5` | `18` | `0.308` | `0.477` | `0.463` | **`0.521`** |
| `0.5 – 0.6` | `48` | `0.338` | **`0.466`** | `0.373` | `0.432` |
| `0.6 – 1.0` | `37` | `0.419` | `0.467` | `0.446` | **`0.475`** |

Notably, SM3's largest improvements over SM1 xTB occur in the **low-similarity OOD regime** (`0.2–0.4` Max Tanimoto, `200` of `310` solutes, `+0.052` to `+0.086` $\rho$), confirming strong chemical generalization rather than nearest-neighbor memorization.

---

## 2. Tier 1B — ONSC (`open_notebook`) 5-Fold Solute-Disjoint CV vs. Zero-Shot SM3

### Protocol
- **Dataset:** Pure-solvent ONSC rows (`dont_use = 0`, median across replicate `(solute, solvent)` measurements, solutes with $\ge 3$ distinct pure solvents): **`305` total solutes**.
- **Strict BigSolDB-disjoint shared subset:** `solvmate validate-ext` excludes `174` solutes matching `BigSolDBv2.2.csv` (`167` canonical SMILES + `7` parent connectivity key), leaving **`131` strictly unseen ONSC solutes** (`1,434` observations).
- **Important asymmetry note:** On this benchmark, **SM1 is evaluated in-distribution** (5-fold solute-disjoint CV via legacy `add_cross_fold_by_col(seed=123)` on the same ONSC lab/solvent pool), whereas **shipped SM3 is evaluated strictly zero-shot** (never trained on ONSC).

### Results — ONSC Pure-Solvent Ranking & Absolute $\log_{10} S$

| Model | Evaluation Regime | All ONSC (`n=305`) $\rho$ / $\tau_b$ | Shared Unseen (`n=131`) Mean $\rho$ | Shared Median $\rho$ | Shared Mean $\tau_b$ | Shared Abs $\log S$ MAE *(per-sol / obs)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SM1 `xTB` Abs 5-Fold CV** (`ONSC`) | In-distribution CV | `0.623 / 0.540` | `0.633 ± 0.011` | `0.766` | `0.550 ± 0.009` | `0.625` / — |
| **SM1 `xTB` Pairwise 5-Fold CV** (`ONSC + Nova`, v0.1 scope) | In-distribution CV | `0.647 / 0.554` | `0.664 ± 0.002` | `0.788` | `0.570 ± 0.002` | *n/a* |
| **SM1 `xTB` Pairwise 5-Fold CV** (`ONSC` only) | In-distribution CV | `0.653 / 0.568` | **`0.685 ± 0.002`** | **`0.800`** | **`0.602 ± 0.004`** | *n/a* |
| **SM3 `Shipped` (`BigSolDB v2.2`)** | **Strictly Zero-Shot** | *n/a* | `0.672` | `0.771` | `0.584` | `0.761` / **`0.706`** |

### Paired Statistical Tests on Shared ONSC Subset (`n = 131`)

| Comparison (`SM3 Zero-Shot` vs. `SM1 In-Dist CV`) | $\Delta\rho$ | 95% Bootstrap CI ($\Delta\rho$) | Wilcoxon $p$ ($\rho$) | Wins / Ties / Losses ($\rho$) | $\Delta\tau_b$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SM3 Zero-Shot** vs. **SM1 xTB (`ONSC + Nova`, v0.1 scope)** | **`+0.008`** | `[-0.052, +0.073]` | `0.97` *(tie)* | `53 / 26 / 52` | **`+0.014`** |
| **SM3 Zero-Shot** vs. **SM1 xTB (`ONSC` only)** | `-0.013` | `[-0.072, +0.051]` | `0.28` *(tie)* | `48 / 26 / 57` | `-0.018` |
| **SM3 Zero-Shot** vs. **SM1 xTB Absolute (`ONSC` only)** | **`+0.039`** | `[-0.019, +0.102]` | `0.58` *(tie)* | `52 / 28 / 51` | **`+0.035`** |

Even without having seen a single ONSC measurement during training, **zero-shot SM3 is statistically indistinguishable from (and slightly ahead of shipped-scope `ONSC+Nova`) in-distribution 5-fold CV SM1 xTB** on solvent ranking. For absolute $\log_{10} S$, in-distribution SM1 Absolute achieves `0.625` per-solute MAE vs. zero-shot SM3's `0.706` obs-weighted (`0.761` per-solute) MAE — an expected small inter-dataset offset when transferring from BigSolDB v2.2 to crowdsourced ONSC without recalibration.

---

## 3. Capabilities & Practical Footprint Comparison

| Capability / Cost | Solvmate 1.0 (`990a7c5`) | Solvmate 3.0 (`sm3/`) |
| :--- | :--- | :--- |
| **Pure-solvent ranking (Novartis OOD)** | $\rho = 0.460$, $\tau_b = 0.376$ | **$\rho = 0.501$, $\tau_b = 0.421$** (`p = 1.0e-4`) |
| **Pure-solvent ranking (ONSC `n=131`)** | $\rho = 0.664$–$0.685$ *(in-dist CV)* | $\rho = 0.672$ *(zero-shot)* |
| **Quantum chemistry (`xtb`) required for new solutes?** | **Yes** (23 ALPB runs / molecule -> minutes) | **No** (~9 ms per solute × 60 solvents) |
| **Calibrated absolute $\log_{10} S$ (mol/L)** | Separate absolute model only | **Built-in joint head** (`0.655` BigSolDB test MAE) |
| **Temperature curves $S(T)$ & $\Delta H_\text{sol}$** | Not supported | **Built-in analytical `Apelblat` head** |
| **Binary solvent mixtures** | Not supported in `XTBFeaturizer` | **Zero-shot support** (`MixtureSolDB` $\rho = 0.788$) |
| **Deployment footprint** | Python + RDKit + `scikit-learn` + `xtb` + `opsin` + ~100 MB+ pickles | **Zero-dependency Rust / WASM (`388 KiB` checkpoint)** |

---

## 4. Artifacts & Reproduction

### Committed Outputs (`results/`)
- [`results/summary.json`](./results/summary.json) — Full machine-readable aggregate metrics, per-seed breakdowns, Tanimoto bins, and paired statistical tests.
- [`results/tier1a_tier2_novartis_public_domain_per_solute.tsv`](./results/tier1a_tier2_novartis_public_domain_per_solute.tsv) — Per-solute Spearman $\rho$, Kendall $\tau_b$, and BigSolDB Max/Top-5 Tanimoto for all `310` strictly unseen Novartis solutes across all 6 models.
- [`results/tier1b_onsc_public_domain_per_solute.tsv`](./results/tier1b_onsc_public_domain_per_solute.tsv) — Per-solute Spearman $\rho$, Kendall $\tau_b$, and absolute MAE for all `131` strictly BigSolDB-disjoint ONSC solutes across all 4 models.

### How to Reproduce
From the repository root:

```bash
# 1. Create the isolated Python environment (once; gitignored under .cache/)
mamba create -y -p sm3/experiments/sm1_vs_sm3/.cache/env -c conda-forge \
  python=3.10 numpy pandas scipy scikit-learn=1.5.0 joblib tqdm rdkit

# 2. Ensure release solvmate-cli is built
(cd sm3 && cargo build --offline --release -p solvmate-cli)

# 3. Run all Tier 1 & Tier 2 benchmarks (automatically extracts 990a7c5 DBs into .cache/)
sm3/experiments/sm1_vs_sm3/.cache/env/bin/python -u sm3/experiments/sm1_vs_sm3/run_sm1_vs_sm3.py
```
