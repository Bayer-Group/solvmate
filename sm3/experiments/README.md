# Solvmate 3.0 Reproducible Experiments

This directory documents all benchmark and ablation experiments for **Solvmate 3.0** so every table and figure can be reproduced deterministically, offline, and with zero external dependencies.

## Dataset & Provenance

All experiments use the verbatim public dataset stored in [`../public_domain_data/`](../public_domain_data/README.md):

* **Dataset:** BigSolDB 2.2 (`../public_domain_data/BigSolDBv2.2.csv`, MD5 `a1e12ae9575319ac4f89fea6a63a6422`)
* **Source:** Zenodo record `22648301` (<https://doi.org/10.5281/zenodo.22648301>), License: **CC-BY-4.0**
* **Valid `LogS(mol/L)` subset used below:** `122,249` experimental observations across `1,622` unique organic solutes and `72` unique solvents (`3,503` rows without `LogS(mol/L)` or polymeric `"-"` SMILES skipped).
* **Splitting protocol:** Deterministic **solute-disjoint** `80% / 10% / 10%` train / validation / test split (`1,298` / `162` / `162` solutes) via `SplitMix64` (`seed` controls both split and initialization). No solute appears in more than one split.

---

## Experiment 1 — Controlled 3-Way Framing Ablation (Absolute vs. Relative vs. Joint)

### Purpose
Test whether adding Solvmate's antisymmetric pairwise relative framing improves unseen-solute solvent ranking (and absolute solubility accuracy) compared to pure absolute regression and pure relative ranking under identical architecture, optimizer, splits, and seeds.

### Evaluation Protocol
* **Architecture:** Shared Siamese `GINEConv` encoders (`hidden_dim = 96`, `num_layers = 3`, `199,108` total parameters) + `AdamW` (`lr = 2e-3` cosine-annealed to `5%`, `weight_decay = 1e-4`), `40` epochs, `batch_solutes = 32`, `max_obs_per_solute = 20`, `max_pairs_per_solute = 40`.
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
  --seeds 42,43,44 \
  --csv experiments/ablation_framing_results.csv
```

*(Note: generated `.csv` outputs are gitignored by default; omit `--csv` to print only the summary table.)*

### Reference Results (`rustc 1.100.1`, Apple Silicon AMX via `Accelerate`, 3 seeds, 3m13s total)

| Framing | All-Cond Spearman $\rho$ | Cross-Solvent $\rho$ *(~25°C)* | Cross-Solvent Kendall $\tau_b$ | Abs $\log S$ MAE |
| :--- | :---: | :---: | :---: | :---: |
| **Pure Absolute** (`abs=1.0, pair=0.0`) | `0.732 ± 0.020` | `0.604 ± 0.036` | `0.508 ± 0.028` | `0.729 ± 0.014` |
| **Pure Relative** (`abs=0.0, pair=1.0`) | `0.736 ± 0.021` | `0.590 ± 0.038` | `0.497 ± 0.033` | *n/a* |
| **Joint Multi-Task** (`abs=0.4, pair=1.0`) | **`0.821 ± 0.004`** | **`0.720 ± 0.022`** | **`0.618 ± 0.019`** | **`0.655 ± 0.029`** |

**Observations:**
* Adding the relative pairwise loss to absolute regression improves cross-solvent Spearman $\rho$ by **`+0.116`** (`0.604 → 0.720`) and Kendall $\tau_b$ by **`+0.110`** (`0.508 → 0.618`), while cutting cross-seed variance substantially.
* Joint training also reduces absolute $\log S$ MAE by ~10% (`0.729 → 0.655`), confirming that cancelling crystal-lattice variance in the pairwise objective regularizes the shared molecular encoders.

---

## Experiment 2 — Full Single-Seed Training, Checkpoint Size & Inference

### Reproduction Command

Run from `sm3/`:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --offline --release -p solvmate-cli -- \
  train \
  --data public_domain_data/BigSolDBv2.2.csv \
  --out /tmp/solvmate3_v1.sm3 \
  --epochs 40 \
  --hidden 96 \
  --layers 3 \
  --eval-every 5
```

### Reference Results (`seed = 42`)
* **Wall-clock time:** `21.1 s` (`~0.50 s/epoch`)
* **Held-out TEST (`162` unseen solutes):** Mean Spearman $\rho = 0.831$ (median `0.910`), Kendall $\tau_b = 0.735$, Abs MAE = `0.687`, RMSE = `0.920`, $R^2 = 0.448$
* **`f16` binary checkpoint (`SM3W`):** `388.9 KiB` (~30× smaller than Solvmate 2.0's `11.7 MB` checkpoints)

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
