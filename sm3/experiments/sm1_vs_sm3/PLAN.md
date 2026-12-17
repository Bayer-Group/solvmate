# Validation Plan: Solvmate 1.0 vs. Solvmate 3.0

**Branch:** `compare-sm-1` (branched from `sm3-validation` @ `3f170bf`)  
**Directory:** `sm3/experiments/sm1_vs_sm3/`

---

## 1. Executive Summary: Script Call vs. Retraining?

**Bottom line:** **Retraining Solvmate 1.0 directly from the legacy SQLite databases already in git history is both the easiest and the most scientifically rigorous path** — and for our primary benchmark (**Novartis OOD + ONSC CV**), it requires **zero `xtb` quantum-chemistry runs** and takes **under 1 minute on CPU**.

### Why not just download & call the pre-trained `v0.1` pickles?
While commit `990a7c5` contains `scripts/download_models.py` (which fetches `recommender_0.pkl`–`recommender_4.pkl` from the `v0.1` GitHub release), relying on those pickles introduces three issues:
1. **Scikit-learn pickle fragility:** `ExtraTreesRegressor` pickles serialized with older Cython tree layouts frequently fail to unpickle cleanly across Python / `scikit-learn` versions (legacy `requirements.txt` pins `scikit-learn==1.5.0`).
2. **Data leakage on public benchmarks:** The 5 shipped `v0.1` pickles were trained via 5-fold CV on **both `open_notebook` (ONSC) and `nova` (Novartis)** combined, so evaluating them out-of-the-box on Novartis or ONSC would leak training solutes unless exact fold indices are reconstructed.
3. **Import-time `xtb` hard check:** Importing `solvmate.xtb_solv` runs `xtb --version` at module load time and aborts if `xtb` is missing — even when `skip_calculations=True` and all features are already cached.

### Why retraining from git history is fast, clean, and leak-free
All Solvmate 1.0 code and public-domain databases are already preserved intact in this repository at commit **`990a7c5`** (immediately before `281f0e2`, which removed legacy V1/V2 files):
- **Source & scripts:** `src/solvmate/ranksolv/{featurizer.py, recommender.py, recommender_factory.py, reference_model.py, ood.py}`, `scripts/build_pairs.py`, `scripts/train_recommender.py`.
- **`data/training_data__public_domain.db` (`3.4 MB`):**
  - `nova` (Novartis crystallization screen, *CrystEngComm* 2017): **`5,712` rows**, **`319` unique solutes** (all `319` have $\ge 5$ solvents), **`18` solvents**, ordinal solubility labels `1.0–4.0`.
  - `open_notebook` (ONSC): **`5,991` rows**, **`438` unique solutes** (`350` with $\ge 3$ solvents, `226` with $\ge 5$ solvents), **`179` solvents**, $\log_{10} S$ (`mol/L`) labels.
- **`data/xtb_features__public_domain.db` (`6.1 MB`):**
  - **`37,191` rows** covering **`934` unique SMILES** × **`23` ALPB solvents** × **`11` GFN2-xTB descriptors** (`253` features/molecule).
  - **100% cache coverage** for Solvmate 1.0's entire public corpus: **`756 / 756` solutes** and **`180 / 180` solvents** (including `319 / 319` Novartis solutes and `18 / 18` Novartis solvents) are **already precomputed**!

Retraining Solvmate 1.0's `ExtraTreesRegressor` (`n_estimators=100`, `pairwise_reduction="diff"`, `to_absolute_strategy="mean"`) on the precomputed `253`-dim xTB vectors takes **~5–20 seconds on CPU**, avoids duplicating any legacy binary DBs in git (we extract from `990a7c5` into a gitignored `.cache/` directory on demand), and lets us enforce **strict solute-disjoint, leak-free splits** across both models.

---

## 2. Side-by-Side Architecture & Capability Scope

| Dimension | Solvmate 1.0 (`990a7c5`) | Solvmate 3.0 (`sm3/`) |
| :--- | :--- | :--- |
| **Input Representation** | 253-dim GFN2-xTB ALPB solvation energy vector per molecule (`23` solvents × `11` properties); pairwise diff `[x_solute, x_solv_b - x_solv_a]` (`506` dims). *(Also `CountECFP` / `ECFP` ablations.)* | 2D molecular graph parsed directly from SMILES (pure Rust, zero QM/xTB). |
| **Model** | `ExtraTreesRegressor` (`n_estimators=100` default / `SimpleGridSearchCV` tuned) + `mean` pairwise-to-rank aggregation. | Shared Siamese 3-layer `GINEConv` (`hidden=96`, `198,726` params) + physics-informed `Apelblat` thermodynamic head + joint pairwise/absolute loss. |
| **Public Training Corpus** | `open_notebook` (`438` solutes) + `nova` (`319` solutes) = `756` solutes (`11,703` rows). | `BigSolDB v2.2` (`1,299` train solutes in `seed=42`, `122,249` total rows across `1,624` solutes). |
| **Outputs Supported** | **Pure-solvent ranking only** (ambient; no calibrated $\log S$ in pairwise ranker; no $T$ dependence; no solvent mixtures). | **Solvent ranking** + **calibrated $\log_{10} S$ (mol/L)** + **analytical $S(T)$ / $\Delta H_\text{sol}$** + **zero-shot binary mixtures**. |
| **Runtime Dependencies** | Python 3.10 + `scikit-learn` + `rdkit` + `xtb >= 6.5.1` (minutes per new solute for 23 ALPB runs). | Zero-dependency Rust binary / WASM (`388 KiB` `f16` checkpoint; ~9 ms per solute). |

Because Solvmate 1.0's pairwise recommender is strictly an **ambient pure-solvent ranker**, the core head-to-head accuracy metrics are **per-solute cross-solvent Spearman $\rho$** and **Kendall $\tau_b$** on identical, strictly leak-free solute sets, complemented by a **runtime & capability matrix**.

---

## 3. Tiered Validation Roadmap

We propose executing in **three incremental tiers**, starting with the zero-xTB benchmarks that give immediate, publication-grade results before deciding whether to run fresh `xtb` calculations for Tier 3.

### Tier 1 — Zero-xTB Leak-Free Core Benchmarks *(Fastest, Recommended First Pass)*

Requires **zero new `xtb` calculations** (100% precomputed in `990a7c5:data/xtb_features__public_domain.db`) and only standard Python ML packages (`numpy`, `pandas`, `scipy`, `scikit-learn==1.5.0`, `joblib`, `rdkit`).

#### Benchmark 1A: Novartis Crystallization Screen (`nova`) — Strictly Unseen by BOTH Models
- **Why this is the cleanest headline test:** `nova` (`319` drug-like solutes, `5,712` rows, `18` solvents) was literally the primary public OOD benchmark in the original Solvmate 1.0 paper (*Digital Discovery* 2024, `train_recommender.py --paper` -> `nova_as_ood=True`).
- **Solvmate 1.0 setup:** Retrain strictly on `open_notebook` (`438` solutes) using exact legacy `build_pairs.py` logic (`MIN_LOG_S_DIFF_THRESHOLD = 0.01`, per-solute sqrt downsampling `N_min = 50`, `random_state = 123`) and `XTBFeaturizer(pairwise_reduction="diff")` + `ExtraTreesRegressor` + `to_absolute_strategy="mean"`.
  - Report **both** `ExtraTreesRegressor(n_estimators=100)` (fixed default from `--finalretrain`) and `SimpleGridSearchCV` (from `--paper`), averaged over 3 random seeds (plus optional `CountECFPFeaturizer` baseline for context).
- **Solvmate 3.0 setup:** Evaluate the shipped checkpoint `sm3/web/solvmate3.sm3` (`BigSolDB v2.2`, `seed=42`) directly via `solvmate validate-ext` at ambient `298.15 K`.
- **Strict dual-sided leak removal:** Exclude any Novartis solute matching `BigSolDB v2.2` (canonical SMILES, stereo/salt/hydrate-stripped parent connectivity key, PubChem CID, or CAS) OR matching `open_notebook` (only ~3 exact overlaps with BigSolDB v2.2; expected ~310+ strictly unseen shared solutes).
- **Metrics:** Mean & median per-solute Spearman $\rho$ and Kendall $\tau_b$, paired Wilcoxon signed-rank $p$-value, 95% bootstrap CI on $\Delta\rho$ and $\Delta\tau_b$, solute-level win/tie/loss counts, and performance binned by ECFP4 Max Tanimoto similarity. *(Absolute $\log S$ MAE is intentionally omitted on `nova` because Novartis labels are ordinal solubility classes `1–4`.)*

#### Benchmark 1B: Solvmate 1.0's ONSC (`open_notebook`) Corpus — 5-Fold Solute-Disjoint CV vs. SM3 Zero-Shot
- **Dataset:** The `438` ONSC solutes in `training_data__public_domain.db` (`350` with $\ge 3$ solvents), **intersected with the strictly BigSolDB-v2.2-disjoint subset** (~236 solutes, ensuring zero leakage for SM3 as well).
- **Solvmate 1.0 setup:** Exact 5-fold solute-disjoint CV (`add_cross_fold_by_col`, `random_seed=123`) on `open_notebook` (and a second variant where `nova` is also included in training folds, matching the shipped SM1 `v0.1` model).
- **Solvmate 3.0 setup:** Shipped `sm3/web/solvmate3.sm3` evaluated zero-shot via `solvmate validate-ext`.
- **Bonus absolute check:** Because `open_notebook` has real `log10(mol/L)` labels, we can also compare SM1's `AbsoluteRecommender` (`reference_model.py`) vs. SM3's absolute $\log S$ MAE on the exact same held-out ONSC subset.

---

### Tier 2 — Controlled Same-Data Ablation *(Zero-xTB, Disentangles Architecture vs. Data)*

A key scientific question is whether any accuracy difference comes from **architecture** (`GINEConv + Apelblat` vs. `xTB + ExtraTrees`) or **training data** (`BigSolDB v2.2` `1,299` solutes vs. `open_notebook` `438` solutes).

- **Experiment 2A (Same Training Data -> Novartis OOD):**
  - Export `open_notebook` (`438` solutes, `5,991` rows at `298.15 K`) into a BigSolDB-compatible CSV and train a fresh Solvmate 3.0 model on it (`solvmate train`, ~5–10 seconds in Rust, 3 seeds).
  - Evaluate both **SM1 (trained on ONSC)** and **SM3 (trained on ONSC)** on the exact same held-out **Novartis (`nova`)** benchmark alongside **SM3 (as-shipped, trained on BigSolDB v2.2)**.
- **Resulting 3-way attribution table:**
  1. `SM1 (ONSC, xTB + ExtraTrees)` — baseline
  2. `SM3 (ONSC, GINEConv)` — isolates **pure architecture effect** on identical data
  3. `SM3 (BigSolDB v2.2, shipped)` — shows **full system gain** (architecture + richer modern corpus)

---

### Tier 3 — External Hold-Out Datasets Beyond SM1's Precomputed xTB DB *(Optional, Requires `xtb`)*

To compare the **full shipped SM1 model** (trained on `open_notebook + nova`, `756` solutes) against **shipped SM3** on external datasets unseen by **both** models:

1. **Install `xtb >= 6.5.1`** in our dedicated `mamba` env (`conda-forge::xtb`), so legacy `XTBSolv` runs unmodified on unseen molecules.
2. **Select compact, high-value external benchmarks** from `validation/` (to keep xTB compute reasonable — 23 ALPB single-point runs per new solute):
   - **SolProp `CombiSolu-Exp`** (ambient `[288.15, 308.15] K`, $\ge 3$ solvents, excluding overlaps with *both* `BigSolDB v2.2` and SM1's `756` solutes): **$\le 15$–$33$ solutes** (~5–15 min total xTB on Apple Silicon multi-core).
   - **MixtureSolDB `PureEndpoints`** (ambient, $\ge 3$ solvents, excluding overlaps with *both* corpora): **$\le 21$–$50$ solutes** (~10–25 min total xTB).
   - *(Optional)* **BigSolDB v2.2 TEST (`seed=42`)** excluding SM1 overlaps: ~130–160 solutes (~30–60 min xTB; note this is in-domain for SM3).
3. **Runtime & Resource Benchmark:** Measure end-to-end wall-clock inference latency for 1 new solute × 18 solvents:
   - SM1: RDKit 3D conformer + 23 ALPB `xtb` runs + `ExtraTrees` prediction vs. SM1 cached-xTB prediction.
   - SM3: Cold-start CLI `solvmate rank` and warm batch inference.
4. *(Optional sanity check)* Also compare against `v0.1` GitHub release pickles (`public_data_models.zip`) on SolProp / MixtureSolDB if `scikit-learn==1.5.0` loads them cleanly — verifying that our retrained SM1 matches the originally released weights.

---

## 4. Environment & Implementation Design

### Local Environment (Verified on this Machine)
- System `/usr/bin/python3` is bare macOS Python `3.9.6` (no `numpy`, `pandas`, `scipy`, `scikit-learn`, `rdkit`), and `xtb` / `docker` are not currently installed.
- **`/opt/homebrew/bin/mamba` (micromamba 2.10) IS installed**, and **`sm3/target/release/solvmate`** + **`sm3/web/solvmate3.sm3`** are already built and ready.
- **Recommended isolated environment (zero impact on `sm3/`):**
  ```bash
  # For Tiers 1 & 2 (zero xTB needed):
  mamba create -y -n sm1-eval -c conda-forge \
    python=3.10 numpy pandas scipy scikit-learn=1.5.0 joblib tqdm rdkit

  # Add only if running Tier 3 (live xTB calculations on SolProp / MixtureSolDB):
  mamba install -y -n sm1-eval -c conda-forge xtb
  ```

### Clean Implementation Details & Pitfalls to Guard Against
1. **No legacy clutter in git:** Extract `data/training_data__public_domain.db`, `data/xtb_features__public_domain.db`, and `src/solvmate/` from commit `990a7c5` into `sm3/experiments/sm1_vs_sm3/.cache/` (gitignored) via `git archive 990a7c5`.
2. **Avoid import-time `xtb --version` crash in Tiers 1 & 2:** Either shim `xtb_solv.XTBSolv.get_dataframe()` to read `SELECT * FROM solv_en` directly from `.cache/data/xtb_features__public_domain.db` using the exact pivot + `SimpleImputer` + `diff` pipeline from `XTBFeaturizer`, or install `xtb` in `sm1-eval` from the start so legacy `src/solvmate` imports completely unmodified.
3. **Exact SMILES canonicalization alignment:**
   - SM1's `xtb_features__public_domain.db` keys molecules by RDKit canonical SMILES strings stored in `training_data__public_domain.db`.
   - SM3's `solvmate validate-ext` outputs per-solute TSVs keyed by pure-Rust canonical SMILES + stereo/salt-stripped `parent_key`.
   - We will pass a stable `solute_id` in the `compound_name` column of the TSV sent to `solvmate validate-ext`, guaranteeing 1-to-1 exact joining between SM1 and SM3 per-solute predictions even if RDKit vs. Rust canonical SMILES strings differ syntactically!
4. **Identical tie-handling & ranking definitions:**
   - Compute both models' Spearman $\rho$ and Kendall $\tau_b$ with the exact same `scipy.stats.spearmanr` / `scipy.stats.kendalltau(..., variant='b')` function on the exact same per-solute `(solvent, true_value)` rows (especially important on Novartis where `1–4` ordinal labels have ties!).
   - Verify SM1 sign convention carefully: in legacy `recommender.py`, `preds` estimates `conc_b - conc_a` and `mean` aggregates `g["preds"].mean()` grouped by `solvent SMILES a` sorted descending (`-itm[1]`), while `recommender_factory.py` correlates `pred_place` (`0` = best) against `reals_to_placement(conc)` (`0` = highest). We will unit-test the sign convention on a trivial 3-solvent sanity case so there is zero risk of sign inversion!

---

## 5. Planned Subdirectory Layout (`sm3/experiments/sm1_vs_sm3/`)

```text
sm3/experiments/sm1_vs_sm3/
├── PLAN.md                 # This validation plan
├── .gitignore              # Ignores .cache/ (extracted legacy DBs, temp pickles, xtb scratch)
├── run_sm1_vs_sm3.py       # Single reproducible runner (extracts 990a7c5 -> trains/evals SM1 & SM3 -> stats)
├── results/                # Committed lightweight CSV/TSV summaries (per-solute scores & aggregate tables)
└── README.md               # Final results report, statistical tests, and reproduction instructions
```

---

## 6. Execution Checklist (Once Approved)

1. Set up the `sm1-eval` mamba environment (confirm whether we want Tiers 1–2 only first, or also `xtb` for Tier 3).
2. Implement `sm3/experiments/sm1_vs_sm3/run_sm1_vs_sm3.py` and `.gitignore`.
3. Run **Tier 1** (Novartis OOD + ONSC 5-fold CV) and verify SM1 reproduction numbers match the original *Digital Discovery* 2024 paper (`nova_as_ood` sanity check).
4. Run **Tier 2** (SM3 trained on `open_notebook` only -> Novartis OOD) to separate architecture vs. training-data effects.
5. *(If desired)* Run **Tier 3** (live `xtb` on unseen SolProp `CombiSolu-Exp` and MixtureSolDB `PureEndpoints` + runtime latency benchmark).
6. Write final tables, paired statistical tests, and takeaways in `sm3/experiments/sm1_vs_sm3/README.md` (and link from `sm3/experiments/README.md` as Experiment 6).
