#!/usr/bin/env python3
"""Reproducible Tier 1 & Tier 2 validation comparing Solvmate 1.0 vs. Solvmate 3.0.

Uses the verbatim Solvmate 1.0 public databases preserved in git history (`990a7c5`):
  - `data/training_data__public_domain.db` (`nova`: 319 solutes / 5,712 rows;
    `open_notebook`: 438 solutes / 5,991 rows)
  - `data/xtb_features__public_domain.db` (37,191 precomputed GFN2-xTB ALPB rows,
    100% coverage of all 756 solutes and 180 solvents)

Experiments executed:
  - Tier 1A (Novartis OOD — strictly unseen by BOTH models):
      * SM1 (xTB + ExtraTrees, default n=100 & tuned SimpleGridSearchCV, 3 seeds)
        trained strictly on `open_notebook` (reproducing Digital Discovery 2024
        `nova_as_ood=True` protocol), plus `CountECFP` and `AbsoluteRecommender` baselines.
      * SM3 (as-shipped `sm3/web/solvmate3.sm3`, trained on BigSolDB v2.2 seed=42).
      * Dual-sided leak removal: excludes any Novartis solute overlapping
        `BigSolDBv2.2.csv` (canonical SMILES, parent connectivity key, PubChem CID, CAS)
        OR `open_notebook` (exact SMILES or RDKit parent connectivity key).
  - Tier 1B (ONSC `open_notebook` 5-fold solute-disjoint CV vs. SM3 zero-shot):
      * SM1 5-fold solute-disjoint CV (`open_notebook` only, and `open_notebook + nova`
        matching shipped v0.1), plus `AbsoluteRecommender` for logS MAE.
      * SM3 (as-shipped `solvmate3.sm3`) zero-shot on the strictly BigSolDB-disjoint
        ONSC pure-solvent subset.
  - Tier 2 (Controlled Same-Data Ablation -> Novartis OOD):
      * Fresh SM3 (`GINEConv` + `Apelblat`, 3 seeds) trained strictly on `open_notebook`
        pure-solvent data (same source corpus as SM1) and evaluated on the exact same
        leak-free Novartis OOD benchmark to separate architecture vs. data gains.

Run with the isolated environment created by mamba:
  sm3/experiments/sm1_vs_sm3/.cache/env/bin/python sm3/experiments/sm1_vs_sm3/run_sm1_vs_sm3.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, rdFingerprintGenerator
from scipy.stats import kendalltau, spearmanr, wilcoxon
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.impute import SimpleImputer
from sklearn.model_selection import HalvingRandomSearchCV


# ---------------------------------------------------------------------------
# Paths & git-archive extraction
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
SM3_DIR = HERE.parents[1]
REPO_ROOT = SM3_DIR.parent
CACHE_DIR = HERE / ".cache"
LEGACY_DIR = CACHE_DIR / "sm1_legacy"
RESULTS_DIR = HERE / "results"

LEGACY_COMMIT = "990a7c5"
MIN_LOG_S_DIFF_THRESHOLD = 0.01  # Exact legacy value from src/solvmate/__init__.py


def ensure_legacy_extracted() -> tuple[Path, Path]:
    td_db = LEGACY_DIR / "data" / "training_data__public_domain.db"
    xtb_db = LEGACY_DIR / "data" / "xtb_features__public_domain.db"
    if not (td_db.exists() and xtb_db.exists()):
        LEGACY_DIR.mkdir(parents=True, exist_ok=True)
        cmd = (
            f"git archive {LEGACY_COMMIT} "
            "data/training_data__public_domain.db "
            "data/xtb_features__public_domain.db "
            "src/solvmate scripts/build_pairs.py scripts/train_recommender.py "
            f"| tar -x -C {LEGACY_DIR}"
        )
        subprocess.run(cmd, shell=True, cwd=str(REPO_ROOT), check=True)
    assert td_db.exists() and xtb_db.exists()
    return td_db, xtb_db


# ---------------------------------------------------------------------------
# Chemistry & leak-checking helpers
# ---------------------------------------------------------------------------

def rdkit_parent_key(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    largest = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    return Chem.MolToSmiles(largest, isomericSmiles=False, canonical=True)


# ---------------------------------------------------------------------------
# Faithful Solvmate 1.0 components (matching 990a7c5 exact logic)
# ---------------------------------------------------------------------------

def load_xtb_table(xtb_db: Path) -> pd.DataFrame:
    """Loads `solv_en` pivoted to 253 features/molecule exactly as in legacy XTBFeaturizer."""
    con = sqlite3.connect(xtb_db)
    df = pd.read_sql("SELECT * FROM solv_en", con)
    con.close()
    for col in ["index", "level_0"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    piv = df.drop_duplicates(["smiles", "solvent"]).pivot(index="smiles", columns="solvent")
    piv.columns = [str(c) for c in piv.columns.values]
    feat_cols = [c for c in piv.columns if "(" in c]
    piv = piv[feat_cols]
    assert piv.shape[1] == 253, f"expected 253 xTB features, got {piv.shape[1]}"
    return piv


class LegacyXTBFeaturizer:
    """Exact mirror of `XTBFeaturizer(pairwise_reduction='diff')` using cached `solv_en`."""

    def __init__(self, xtb_piv: pd.DataFrame) -> None:
        self.xtb_piv = xtb_piv
        self.feat_cols = list(xtb_piv.columns)
        self.imputer = SimpleImputer(strategy="mean")
        self._fitted = False

    def _raw_matrix(self, smiles: list[str]) -> np.ndarray:
        sub = self.xtb_piv.reindex(smiles)
        return sub.to_numpy(dtype=np.float64)

    def fit(self, train_smiles: list[str]) -> None:
        uniq = list(dict.fromkeys(train_smiles))
        raw = self._raw_matrix(uniq)
        self.imputer.fit(raw)
        self._fitted = True

    def transform_single(self, smiles: list[str]) -> dict[str, np.ndarray]:
        assert self._fitted
        uniq = list(dict.fromkeys(smiles))
        mat = self.imputer.transform(self._raw_matrix(uniq))
        return {s: mat[i] for i, s in enumerate(uniq)}

    def transform_pairs(
        self, compounds: list[str], solvents_a: list[str], solvents_b: list[str]
    ) -> np.ndarray:
        all_smis = list(dict.fromkeys(compounds + solvents_a + solvents_b))
        lut = self.transform_single(all_smis)
        x_c = np.vstack([lut[s] for s in compounds])
        x_a = np.vstack([lut[s] for s in solvents_a])
        x_b = np.vstack([lut[s] for s in solvents_b])
        return np.hstack([x_c, x_b - x_a])

    def transform_absolute(self, compounds: list[str], solvents: list[str]) -> np.ndarray:
        all_smis = list(dict.fromkeys(compounds + solvents))
        lut = self.transform_single(all_smis)
        x_c = np.vstack([lut[s] for s in compounds])
        x_s = np.vstack([lut[s] for s in solvents])
        return np.hstack([x_c, x_s])


class LegacyCountECFPFeaturizer:
    """Exact mirror of `CountECFPFeaturizer(pairwise_reduction='diff')` from 990a7c5."""

    def __init__(self) -> None:
        self._fpgen = rdFingerprintGenerator.GetRDKitFPGenerator()
        self._cache: dict[str, np.ndarray] = {}

    def _fp(self, smi: str) -> np.ndarray:
        if smi not in self._cache:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                arr = np.zeros((2048,), dtype=np.float32)
            else:
                fp = self._fpgen.GetCountFingerprint(mol)
                arr = np.zeros((2048,), dtype=np.float32)
                DataStructs.ConvertToNumpyArray(fp, arr)
            self._cache[smi] = arr
        return self._cache[smi]

    def fit(self, train_smiles: list[str]) -> None:
        for s in set(train_smiles):
            self._fp(s)

    def transform_pairs(
        self, compounds: list[str], solvents_a: list[str], solvents_b: list[str]
    ) -> np.ndarray:
        x_c = np.vstack([self._fp(s) for s in compounds])
        x_a = np.vstack([self._fp(s) for s in solvents_a])
        x_b = np.vstack([self._fp(s) for s in solvents_b])
        return np.hstack([x_c, x_b - x_a])


def build_legacy_pairs(df: pd.DataFrame, n_min: int = 50, sample_seed: int = 123) -> pd.DataFrame:
    """Exact mirror of `scripts/build_pairs.py` (ordered pairs + per-solute sqrt downsampling)."""
    rows = []
    for smi, g in df.groupby("solute SMILES", sort=False):
        solvs = g["solvent SMILES"].tolist()
        concs = g["conc"].tolist()
        srcs = g["source"].tolist()
        n = len(solvs)
        solu_pairs = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if srcs[i] != srcs[j]:
                    continue
                diff = concs[j] - concs[i]
                if abs(diff) < MIN_LOG_S_DIFF_THRESHOLD:
                    continue
                solu_pairs.append((smi, solvs[i], solvs[j], diff))
        if len(solu_pairs) > n_min:
            target = int(n_min + (len(solu_pairs) - n_min) ** 0.5)
            rng = np.random.RandomState(sample_seed)
            idx = rng.choice(len(solu_pairs), size=target, replace=False)
            solu_pairs = [solu_pairs[k] for k in idx]
        rows.extend(solu_pairs)
    return pd.DataFrame(rows, columns=["solute SMILES", "solvent SMILES a", "solvent SMILES b", "conc diff"])


def make_sm1_regressor(mode: str, seed: int, n_jobs: int = -1):
    if mode == "et100":
        return ExtraTreesRegressor(n_estimators=100, n_jobs=n_jobs, random_state=seed)
    if mode == "tuned":
        base = ExtraTreesRegressor(n_jobs=n_jobs, random_state=seed)
        grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5, 10],
        }
        return HalvingRandomSearchCV(
            base, grid, cv=3, scoring="r2", n_jobs=1, random_state=seed
        )
    raise ValueError(f"unknown SM1 mode: {mode}")


def sm1_predict_scores_for_solutes(
    reg,
    featurizer,
    solute_to_solvents: dict[str, list[str]],
    is_absolute: bool = False,
) -> dict[str, dict[str, float]]:
    """Returns per-solute `{solvent: predicted_score}` where HIGHER score = HIGHER solubility.

    Exact equivalence to legacy `Recommender.recommend(to_absolute_strategy='mean')`:
      In legacy `recommender.py`, `preds` predicts `conc_b - conc_a`.
      For solvent `a`, `d_a = mean_{b != a} pred(a -> b) ≈ mean(conc) - conc_a`.
      Legacy sorts ascending solubility by `-d_a` descending (so lowest conc_a gets rank 0).
      Therefore `-d_a` is monotonically increasing with predicted solubility `conc_a`.
    """
    out: dict[str, dict[str, float]] = {}
    if is_absolute:
        comp, solv = [], []
        for u, svs in solute_to_solvents.items():
            for v in svs:
                comp.append(u)
                solv.append(v)
        X = featurizer.transform_absolute(comp, solv)
        preds = reg.predict(X)
        idx = 0
        for u, svs in solute_to_solvents.items():
            out[u] = {v: float(preds[idx + k]) for k, v in enumerate(svs)}
            idx += len(svs)
        return out

    # Pairwise mean aggregation
    comp, sa, sb = [], [], []
    slices: list[tuple[str, list[str], int, int]] = []
    for u, svs in solute_to_solvents.items():
        start = len(comp)
        for i, a in enumerate(svs):
            for j, b in enumerate(svs):
                if i != j:
                    comp.append(u)
                    sa.append(a)
                    sb.append(b)
        slices.append((u, svs, start, len(comp)))

    # Predict in chunks to match legacy memory behavior
    preds = np.empty(len(comp), dtype=np.float64)
    chunk = 8192
    for start in range(0, len(comp), chunk):
        end = min(start + chunk, len(comp))
        X = featurizer.transform_pairs(comp[start:end], sa[start:end], sb[start:end])
        preds[start:end] = reg.predict(X)

    for u, svs, start, end in slices:
        m = len(svs)
        if m < 2:
            out[u] = {v: 0.0 for v in svs}
            continue
        p_mat = preds[start:end].reshape(m, m - 1)
        # Higher -mean_b(pred(a->b)) => higher predicted solubility for solvent a
        scores = -p_mat.mean(axis=1)
        out[u] = {svs[i]: float(scores[i]) for i in range(m)}
    return out


# ---------------------------------------------------------------------------
# Unit tests (sign convention & tie handling)
# ---------------------------------------------------------------------------

def run_unit_tests() -> None:
    """Verifies SM1 ranking sign convention and exact rank-correlation behavior."""
    # Synthetic 4-solvent test: true log S = [0.1, 0.01, 0.5, 0.2]
    solvs = ["A", "B", "C", "D"]
    true_y = {"A": 0.1, "B": 0.01, "C": 0.5, "D": 0.2}

    class OraclePairReg:
        def predict(self, X):
            # X encodes (conc_b - conc_a) directly in col 0
            return X[:, 0]

    class DummyFeat:
        def transform_pairs(self, compounds, solvents_a, solvents_b):
            return np.array([[true_y[b] - true_y[a]] for a, b in zip(solvents_a, solvents_b)])

    scores = sm1_predict_scores_for_solutes(OraclePairReg(), DummyFeat(), {"u": solvs})["u"]
    pred_vec = [scores[s] for s in solvs]
    true_vec = [true_y[s] for s in solvs]
    rho = float(spearmanr(pred_vec, true_vec).statistic)
    tau = float(kendalltau(pred_vec, true_vec, variant="b").statistic)
    assert abs(rho - 1.0) < 1e-12, f"sign convention bug! rho={rho}"
    assert abs(tau - 1.0) < 1e-12, f"sign convention bug! tau={tau}"

    # Verify tie handling (ordinal 1..4 like Novartis)
    y_ties = [1.0, 1.0, 2.0, 4.0, 4.0]
    p_ties = [0.1, 0.2, 0.5, 0.8, 0.9]
    rho_t = float(spearmanr(p_ties, y_ties).statistic)
    tau_t = float(kendalltau(p_ties, y_ties, variant="b").statistic)
    assert 0.9 < rho_t <= 1.0 and 0.8 < tau_t <= 1.0

    # Verify legacy Recommender.recommend() placement equivalence
    # Legacy sorts descending by d_a = mean_b(conc_b - conc_a) -> index 0 = lowest conc ('B'), index 3 = highest ('C')
    legacy_d = {a: np.mean([true_y[b] - true_y[a] for b in solvs if b != a]) for a in solvs}
    legacy_order = [s for s, _ in sorted(legacy_d.items(), key=lambda kv: -kv[1])]
    our_order = [s for s, _ in sorted(scores.items(), key=lambda kv: kv[1])]
    assert legacy_order == our_order == ["B", "A", "D", "C"], (legacy_order, our_order)
    print("[PASS] Unit tests: SM1 ranking sign convention, tie handling, and legacy parity verified.")


# ---------------------------------------------------------------------------
# Metrics & paired statistics
# ---------------------------------------------------------------------------

def score_predictions(
    truth_by_solute: dict[str, dict[str, float]],
    preds_by_solute: dict[str, dict[str, float]],
    solute_ids: list[str],
) -> dict[str, dict[str, float]]:
    """Computes per-solute Spearman rho, Kendall tau-b, and abs MAE/RMSE."""
    per_sol: dict[str, dict[str, float]] = {}
    for u in solute_ids:
        tmap = truth_by_solute[u]
        pmap = preds_by_solute[u]
        solvs = sorted(set(tmap.keys()) & set(pmap.keys()))
        if len(solvs) < 2:
            continue
        yt = np.array([tmap[s] for s in solvs], dtype=np.float64)
        yp = np.array([pmap[s] for s in solvs], dtype=np.float64)
        rho = float(spearmanr(yp, yt).statistic) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else float("nan")
        tau = float(kendalltau(yp, yt, variant="b").statistic) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else float("nan")
        mae = float(np.mean(np.abs(yp - yt)))
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        per_sol[u] = {"n_solv": len(solvs), "rho": rho, "tau": tau, "mae": mae, "rmse": rmse}
    return per_sol


def summarize_scores(per_sol: dict[str, dict[str, float]]) -> dict[str, float]:
    rhos = np.array([v["rho"] for v in per_sol.values() if math.isfinite(v["rho"])])
    taus = np.array([v["tau"] for v in per_sol.values() if math.isfinite(v["tau"])])
    maes = np.array([v["mae"] for v in per_sol.values() if math.isfinite(v["mae"])])
    return {
        "n_solutes": int(len(rhos)),
        "mean_rho": float(np.mean(rhos)) if len(rhos) else float("nan"),
        "median_rho": float(np.median(rhos)) if len(rhos) else float("nan"),
        "std_rho": float(np.std(rhos, ddof=1)) if len(rhos) > 1 else float("nan"),
        "mean_tau": float(np.mean(taus)) if len(taus) else float("nan"),
        "median_tau": float(np.median(taus)) if len(taus) else float("nan"),
        "mean_mae": float(np.mean(maes)) if len(maes) else float("nan"),
    }


def paired_comparison(
    a_scores: dict[str, dict[str, float]],
    b_scores: dict[str, dict[str, float]],
    metric: str = "rho",
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired statistical comparison of `B - A` (e.g., SM3 minus SM1) on shared valid solutes."""
    shared = [
        u for u in sorted(set(a_scores.keys()) & set(b_scores.keys()))
        if math.isfinite(a_scores[u][metric]) and math.isfinite(b_scores[u][metric])
    ]
    xa = np.array([a_scores[u][metric] for u in shared], dtype=np.float64)
    xb = np.array([b_scores[u][metric] for u in shared], dtype=np.float64)
    diff = xb - xa

    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    nonzero = diff[np.abs(diff) > 1e-12]
    p_val = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 10 else float("nan")

    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(diff) - wins - losses)
    return {
        "n_paired": len(diff),
        "mean_a": float(xa.mean()),
        "mean_b": float(xb.mean()),
        "delta_mean": float(diff.mean()),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wilcoxon_p": p_val,
        "b_wins": wins,
        "ties": ties,
        "a_wins": losses,
    }


# ---------------------------------------------------------------------------
# Solvmate 3.0 CLI wrappers
# ---------------------------------------------------------------------------

def get_sm3_cli() -> Path:
    cli = SM3_DIR / "target" / "release" / "solvmate"
    if not cli.exists():
        env = os.environ.copy()
        env["PATH"] = str(Path.home() / ".cargo" / "bin") + os.pathsep + env.get("PATH", "")
        subprocess.run(
            ["cargo", "build", "--offline", "--release", "-p", "solvmate-cli"],
            cwd=str(SM3_DIR),
            env=env,
            check=True,
        )
    return cli


def run_sm3_validate_ext(
    cli: Path,
    model_path: Path,
    train_csv: Path,
    rows: list[tuple[str, str, float, float, str]],
    dataset_name: str,
    seed: int = 42,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], str]:
    """Runs `solvmate validate-ext` and returns (per_solute_metrics_by_id, tanimoto_meta_by_id, stdout)."""
    with tempfile.TemporaryDirectory(prefix="sm3_cmp_") as tmp:
        tmp_p = Path(tmp)
        ext_tsv = tmp_p / "ext.tsv"
        out_sol = tmp_p / "solutes.tsv"
        out_bins = tmp_p / "bins.csv"
        with ext_tsv.open("w", encoding="utf-8", newline="") as f:
            f.write("solute_smiles\tsolvent_components\ttemp_k\tlog_s\tpubchem_cid\tcas\tcompound_name\n")
            for solu, solv, temp_k, logs, sid in rows:
                f.write(f"{solu}\t{solv}\t{temp_k:.4f}\t{logs:.6f}\t\t\t{sid}\n")
        cmd = [
            str(cli),
            "validate-ext",
            "--model", str(model_path),
            "--train-data", str(train_csv),
            "--ext-data", str(ext_tsv),
            "--name", dataset_name,
            "--seed", str(seed),
            "--out-solutes", str(out_sol),
            "--out-bins", str(out_bins),
        ]
        res = subprocess.run(cmd, check=True, text=True, capture_output=True)
        per_sol: dict[str, dict[str, float]] = {}
        meta: dict[str, dict[str, float]] = {}
        with out_sol.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                sid = r["name"]
                rho = float(r["cs_rho"]) if r["cs_rho"] else float("nan")
                tau = float(r["cs_tau"]) if r["cs_tau"] else float("nan")
                all_rho = float(r["all_cond_rho"]) if r["all_cond_rho"] else float("nan")
                all_tau = float(r["all_cond_tau"]) if r["all_cond_tau"] else float("nan")
                mae = float(r["abs_mae"]) if r["abs_mae"] else float("nan")
                rmse = float(r["abs_rmse"]) if r["abs_rmse"] else float("nan")
                per_sol[sid] = {
                    "n_solv": int(r["num_conds"]),
                    "rho": rho,
                    "tau": tau,
                    "all_rho": all_rho,
                    "all_tau": all_tau,
                    "mae": mae,
                    "rmse": rmse,
                }
                meta[sid] = {
                    "max_tanimoto": float(r["max_tanimoto"]),
                    "top5_tanimoto": float(r["top5_tanimoto"]),
                    "mean_tanimoto": float(r["mean_tanimoto"]),
                    "canonical_smiles": r["canonical_smiles"],
                    "parent_key": r["parent_key"],
                }
        return per_sol, meta, res.stdout


def train_sm3_on_csv(
    cli: Path,
    train_csv: Path,
    out_model: Path,
    epochs: int = 60,
    hidden: int = 96,
    layers: int = 3,
    temp_head: str = "apelblat",
    seed: int = 42,
) -> tuple[float, str]:
    t0 = time.perf_counter()
    cmd = [
        str(cli),
        "train",
        "--data", str(train_csv),
        "--out", str(out_model),
        "--epochs", str(epochs),
        "--hidden", str(hidden),
        "--layers", str(layers),
        "--temp-head", temp_head,
        "--seed", str(seed),
    ]
    res = subprocess.run(cmd, check=True, text=True, capture_output=True)
    return time.perf_counter() - t0, res.stdout


def write_bigsoldb_format_csv(path: Path, df: pd.DataFrame) -> None:
    """Exports pure-solvent ambient rows into BigSolDBv2.2 CSV layout for `solvmate train`."""
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "SMILES_Solute", "Temperature_K", "Solubility(mole_fraction)",
            "SMILES_Solvent", "Solubility(mol/L)", "LogS(mole_fraction)",
            "LogS(mol/L)", "Compound_Name", "CAS", "Source", "PubChem_CID",
        ])
        for _, row in df.iterrows():
            w.writerow([
                row["solute SMILES"], "298.15", "",
                row["solvent SMILES"], "", "",
                f"{float(row['conc']):.6f}", "", "", row["source"], "",
            ])


# ---------------------------------------------------------------------------
# Legacy 5-fold solute split (exact mirror of `add_cross_fold_by_col`)
# ---------------------------------------------------------------------------

def assign_legacy_cv_folds(solutes: list[str], n_cv: int = 5, seed: int = 123) -> dict[str, int]:
    random.seed(seed)
    folds = random.choices([cv + 1 for cv in range(n_cv)], weights=[1 / n_cv] * n_cv, k=len(solutes))
    return dict(zip(solutes, folds))


# ---------------------------------------------------------------------------
# Main experiment orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Run Tier 1 & Tier 2 Solvmate 1.0 vs. 3.0 benchmarks.")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds for multi-seed training")
    parser.add_argument("--sm3-epochs", type=int, default=60, help="Epochs for Tier 2 SM3-on-ONSC training")
    parser.add_argument("--skip-tuned", action="store_true", help="Skip HalvingRandomSearchCV SM1 variant")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    run_unit_tests()

    td_db, xtb_db = ensure_legacy_extracted()
    cli = get_sm3_cli()
    sm3_shipped = SM3_DIR / "web" / "solvmate3.sm3"
    bigsoldb_csv = SM3_DIR / "public_domain_data" / "BigSolDBv2.2.csv"
    assert sm3_shipped.exists(), f"Missing {sm3_shipped}"

    # Load legacy data
    con = sqlite3.connect(td_db)
    td_all = pd.read_sql("SELECT * FROM training_data", con)
    con.close()
    td_all = td_all[td_all["dont_use"] == 0].copy()
    td_nova = td_all[td_all["source"] == "nova"].copy()
    td_onsc = td_all[td_all["source"] == "open_notebook"].copy()
    xtb_piv = load_xtb_table(xtb_db)

    print(
        f"\nLoaded legacy DBs: nova={len(td_nova)} rows ({td_nova['solute SMILES'].nunique()} solutes), "
        f"open_notebook={len(td_onsc)} rows ({td_onsc['solute SMILES'].nunique()} solutes), "
        f"xTB table={xtb_piv.shape}."
    )

    # Identify exact & parent-key overlap between nova and open_notebook
    onsc_pks = {rdkit_parent_key(s) for s in td_onsc["solute SMILES"].unique()} - {None}
    onsc_smis = set(td_onsc["solute SMILES"].unique())
    nova_solutes_all = sorted(td_nova["solute SMILES"].unique())
    nova_excluded_onsc = [
        s for s in nova_solutes_all if (s in onsc_smis or rdkit_parent_key(s) in onsc_pks)
    ]
    nova_clean_solutes = [s for s in nova_solutes_all if s not in set(nova_excluded_onsc)]
    print(f"Novartis vs ONSC overlap removed: {len(nova_excluded_onsc)} solute(s) -> {len(nova_clean_solutes)} remaining.")

    # Assign stable solute IDs for Novartis (1-to-1 join between SM1 & SM3)
    nova_smi_to_id = {s: f"NOVA_{i:04d}" for i, s in enumerate(nova_clean_solutes)}
    nova_id_to_smi = {v: k for k, v in nova_smi_to_id.items()}

    # Build Novartis ground-truth table and TSV rows for SM3
    nova_truth: dict[str, dict[str, float]] = defaultdict(dict)
    nova_tsv_rows: list[tuple[str, str, float, float, str]] = []
    for _, r in td_nova[td_nova["solute SMILES"].isin(nova_smi_to_id)].iterrows():
        u = r["solute SMILES"]
        v = r["solvent SMILES"]
        c = float(r["conc"])
        sid = nova_smi_to_id[u]
        nova_truth[sid][v] = c
        nova_tsv_rows.append((u, v, 298.15, c, sid))

    # =========================================================================
    # TIER 1A: NOVARTIS OOD (Strictly unseen by BOTH SM1 and SM3)
    # =========================================================================
    print("\n" + "=" * 78)
    print("TIER 1A — Novartis Crystallization Screen OOD (Strictly Unseen by Both)")
    print("=" * 78)

    # 1. Evaluate shipped SM3 via `solvmate validate-ext` (automatically excludes BigSolDB v2.2 overlap!)
    t0 = time.perf_counter()
    sm3_nova_scores, sm3_nova_meta, sm3_nova_stdout = run_sm3_validate_ext(
        cli, sm3_shipped, bigsoldb_csv, nova_tsv_rows, "Novartis_OOD_SM3_Shipped", seed=42
    )
    t_sm3_nova = time.perf_counter() - t0
    print(sm3_nova_stdout.strip())

    # Strictly unseen shared Novartis solute IDs (disjoint from BOTH BigSolDB v2.2 AND ONSC)
    shared_nova_ids = sorted(sm3_nova_scores.keys())
    shared_nova_smis = [nova_id_to_smi[sid] for sid in shared_nova_ids]
    nova_solu_to_solvs = {
        nova_id_to_smi[sid]: sorted(nova_truth[sid].keys()) for sid in shared_nova_ids
    }
    print(f"\nShared strictly-unseen Novartis solutes (disjoint from BigSolDB v2.2 & ONSC): {len(shared_nova_ids)}")

    # 2. Train & evaluate SM1 models strictly on `open_notebook`
    onsc_pairs = build_legacy_pairs(td_onsc, n_min=50, sample_seed=123)
    print(f"Built SM1 ONSC training pairs (exact build_pairs.py logic): {len(onsc_pairs)} pairs.")

    xtb_feat_onsc = LegacyXTBFeaturizer(xtb_piv)
    xtb_feat_onsc.fit(
        td_onsc["solute SMILES"].unique().tolist() + td_onsc["solvent SMILES"].unique().tolist()
    )
    X_onsc_pairs_xtb = xtb_feat_onsc.transform_pairs(
        onsc_pairs["solute SMILES"].tolist(),
        onsc_pairs["solvent SMILES a"].tolist(),
        onsc_pairs["solvent SMILES b"].tolist(),
    )
    y_onsc_pairs = onsc_pairs["conc diff"].to_numpy(dtype=np.float64)

    tier1a_models: dict[str, dict] = {}

    def eval_sm1_variant_on_nova(label: str, mode: str, featurizer, X_tr, y_tr, is_abs: bool = False):
        seed_summaries = []
        per_seed_sol_scores = []
        train_times, infer_times = [], []
        for seed in seeds:
            t0 = time.perf_counter()
            reg = make_sm1_regressor(mode, seed=seed, n_jobs=-1)
            reg.fit(X_tr, y_tr)
            train_times.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            raw_preds = sm1_predict_scores_for_solutes(reg, featurizer, nova_solu_to_solvs, is_absolute=is_abs)
            infer_times.append(time.perf_counter() - t1)

            preds_by_id = {nova_smi_to_id[u]: smap for u, smap in raw_preds.items()}
            sol_sc = score_predictions(nova_truth, preds_by_id, shared_nova_ids)
            per_seed_sol_scores.append(sol_sc)
            seed_summaries.append(summarize_scores(sol_sc))

        # Average per-solute metrics across seeds for paired statistical tests
        avg_sol: dict[str, dict[str, float]] = {}
        for sid in shared_nova_ids:
            avg_sol[sid] = {
                "n_solv": per_seed_sol_scores[0][sid]["n_solv"],
                "rho": float(np.nanmean([sc[sid]["rho"] for sc in per_seed_sol_scores])),
                "tau": float(np.nanmean([sc[sid]["tau"] for sc in per_seed_sol_scores])),
                "mae": float(np.nanmean([sc[sid]["mae"] for sc in per_seed_sol_scores])),
                "rmse": float(np.nanmean([sc[sid]["rmse"] for sc in per_seed_sol_scores])),
            }
        rhos = [s["mean_rho"] for s in seed_summaries]
        taus = [s["mean_tau"] for s in seed_summaries]
        med_rhos = [s["median_rho"] for s in seed_summaries]
        tier1a_models[label] = {
            "mean_rho": float(np.mean(rhos)),
            "std_rho_seeds": float(np.std(rhos, ddof=1)) if len(rhos) > 1 else 0.0,
            "median_rho": float(np.mean(med_rhos)),
            "mean_tau": float(np.mean(taus)),
            "std_tau_seeds": float(np.std(taus, ddof=1)) if len(taus) > 1 else 0.0,
            "train_sec": float(np.mean(train_times)),
            "infer_sec": float(np.mean(infer_times)),
            "per_solute": avg_sol,
            "seed_summaries": seed_summaries,
        }
        print(
            f"  {label:34s} | rho={np.mean(rhos):.3f} ± {np.std(rhos, ddof=1):.3f} "
            f"(med={np.mean(med_rhos):.3f}) | tau={np.mean(taus):.3f} ± {np.std(taus, ddof=1):.3f} "
            f"| train={np.mean(train_times):.1f}s infer={np.mean(infer_times):.2f}s"
        )

    # 2a. SM1 xTB + ExtraTrees(100) (finalretrain default)
    eval_sm1_variant_on_nova("SM1_xTB_ET100", "et100", xtb_feat_onsc, X_onsc_pairs_xtb, y_onsc_pairs)

    # 2b. SM1 xTB + HalvingRandomSearchCV (paper SimpleGridSearchCV)
    if not args.skip_tuned:
        eval_sm1_variant_on_nova("SM1_xTB_Tuned", "tuned", xtb_feat_onsc, X_onsc_pairs_xtb, y_onsc_pairs)

    # 2c. SM1 xTB AbsoluteRecommender baseline
    X_onsc_abs_xtb = xtb_feat_onsc.transform_absolute(
        td_onsc["solute SMILES"].tolist(), td_onsc["solvent SMILES"].tolist()
    )
    y_onsc_abs = td_onsc["conc"].to_numpy(dtype=np.float64)
    eval_sm1_variant_on_nova(
        "SM1_xTB_Absolute_ET100", "et100", xtb_feat_onsc, X_onsc_abs_xtb, y_onsc_abs, is_abs=True
    )

    # 2d. SM1 CountECFP + ExtraTrees(100) (zero-QM legacy baseline)
    ecfp_feat_onsc = LegacyCountECFPFeaturizer()
    ecfp_feat_onsc.fit(
        td_onsc["solute SMILES"].unique().tolist() + td_onsc["solvent SMILES"].unique().tolist()
    )
    X_onsc_pairs_ecfp = ecfp_feat_onsc.transform_pairs(
        onsc_pairs["solute SMILES"].tolist(),
        onsc_pairs["solvent SMILES a"].tolist(),
        onsc_pairs["solvent SMILES b"].tolist(),
    )
    eval_sm1_variant_on_nova("SM1_CountECFP_ET100", "et100", ecfp_feat_onsc, X_onsc_pairs_ecfp, y_onsc_pairs)

    # Record shipped SM3 on Novartis
    sm3_nova_sum = summarize_scores(sm3_nova_scores)
    tier1a_models["SM3_Shipped_BigSolDB"] = {
        "mean_rho": sm3_nova_sum["mean_rho"],
        "std_rho_seeds": 0.0,
        "median_rho": sm3_nova_sum["median_rho"],
        "mean_tau": sm3_nova_sum["mean_tau"],
        "std_tau_seeds": 0.0,
        "train_sec": 30.8,
        "infer_sec": t_sm3_nova,
        "per_solute": sm3_nova_scores,
    }
    print(
        f"  {'SM3_Shipped_BigSolDB':34s} | rho={sm3_nova_sum['mean_rho']:.3f} "
        f"(med={sm3_nova_sum['median_rho']:.3f}) | tau={sm3_nova_sum['mean_tau']:.3f} "
        f"| infer(CLI+ext_val)={t_sm3_nova:.2f}s"
    )

    # =========================================================================
    # TIER 2: CONTROLLED SAME-DATA ABLATION (SM3 trained on ONSC -> Novartis OOD)
    # =========================================================================
    print("\n" + "=" * 78)
    print("TIER 2 — Controlled Same-Data Ablation (SM3 trained on ONSC -> Novartis OOD)")
    print("=" * 78)

    # Export clean pure-solvent ONSC rows (excluding any dot-separated mixtures) to BigSolDB CSV format
    td_onsc_pure = td_onsc[~td_onsc["solvent SMILES"].str.contains(r"\.", regex=True)].copy()
    # Deduplicate repeat measurements per (solute, solvent) by median logS for clean SM3 training
    td_onsc_pure_dedup = (
        td_onsc_pure.groupby(["solute SMILES", "solvent SMILES", "source"], as_index=False)["conc"]
        .median()
    )
    onsc_csv = CACHE_DIR / "onsc_pure_for_sm3.csv"
    write_bigsoldb_format_csv(onsc_csv, td_onsc_pure_dedup)
    print(
        f"Exported pure-solvent ONSC for SM3 training: {len(td_onsc_pure_dedup)} unique (solute, solvent) rows, "
        f"{td_onsc_pure_dedup['solute SMILES'].nunique()} solutes."
    )

    sm3_onsc_seed_scores = []
    sm3_onsc_train_times = []
    for seed in seeds:
        out_m = CACHE_DIR / f"sm3_onsc_seed{seed}.sm3"
        t_tr, tr_out = train_sm3_on_csv(
            cli, onsc_csv, out_m, epochs=args.sm3_epochs, hidden=96, layers=3, temp_head="apelblat", seed=seed
        )
        sm3_onsc_train_times.append(t_tr)
        # Evaluate on the EXACT same `shared_nova_ids` (passing `onsc_csv` as exclusion ref;
        # `shared_nova_ids` already excludes both BigSolDB & ONSC!)
        nova_shared_rows = [r for r in nova_tsv_rows if r[4] in set(shared_nova_ids)]
        sol_sc, _, _ = run_sm3_validate_ext(
            cli, out_m, onsc_csv, nova_shared_rows, f"Novartis_OOD_SM3_ONSC_s{seed}", seed=seed
        )
        sm3_onsc_seed_scores.append(sol_sc)
        s_sum = summarize_scores(sol_sc)
        print(
            f"  SM3_ONSC (seed={seed}): n={s_sum['n_solutes']} | rho={s_sum['mean_rho']:.3f} "
            f"(med={s_sum['median_rho']:.3f}) | tau={s_sum['mean_tau']:.3f} | train={t_tr:.1f}s"
        )

    # Aggregate Tier 2 across seeds
    sm3_onsc_avg: dict[str, dict[str, float]] = {}
    for sid in shared_nova_ids:
        vals_r = [sc[sid]["rho"] for sc in sm3_onsc_seed_scores if sid in sc]
        vals_t = [sc[sid]["tau"] for sc in sm3_onsc_seed_scores if sid in sc]
        sm3_onsc_avg[sid] = {
            "n_solv": sm3_nova_scores[sid]["n_solv"],
            "rho": float(np.nanmean(vals_r)) if vals_r else float("nan"),
            "tau": float(np.nanmean(vals_t)) if vals_t else float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
        }
    t2_seed_rhos = [summarize_scores(sc)["mean_rho"] for sc in sm3_onsc_seed_scores]
    t2_seed_taus = [summarize_scores(sc)["mean_tau"] for sc in sm3_onsc_seed_scores]
    t2_seed_meds = [summarize_scores(sc)["median_rho"] for sc in sm3_onsc_seed_scores]
    tier1a_models["SM3_ONSC_SameData"] = {
        "mean_rho": float(np.mean(t2_seed_rhos)),
        "std_rho_seeds": float(np.std(t2_seed_rhos, ddof=1)) if len(t2_seed_rhos) > 1 else 0.0,
        "median_rho": float(np.mean(t2_seed_meds)),
        "mean_tau": float(np.mean(t2_seed_taus)),
        "std_tau_seeds": float(np.std(t2_seed_taus, ddof=1)) if len(t2_seed_taus) > 1 else 0.0,
        "train_sec": float(np.mean(sm3_onsc_train_times)),
        "infer_sec": float("nan"),
        "per_solute": sm3_onsc_avg,
    }
    print(
        f"  {'SM3_ONSC_SameData (3-seed mean)':34s} | rho={np.mean(t2_seed_rhos):.3f} ± "
        f"{np.std(t2_seed_rhos, ddof=1):.3f} (med={np.mean(t2_seed_meds):.3f}) | "
        f"tau={np.mean(t2_seed_taus):.3f} ± {np.std(t2_seed_taus, ddof=1):.3f}"
    )

    # Paired tests on Novartis OOD
    print("\nPaired Statistical Comparisons on Novartis OOD (shared strictly unseen solutes):")
    nova_paired_tests = {}
    comparisons = [
        ("SM1_xTB_ET100", "SM3_Shipped_BigSolDB"),
        ("SM1_xTB_ET100", "SM3_ONSC_SameData"),
        ("SM1_CountECFP_ET100", "SM3_ONSC_SameData"),
        ("SM1_CountECFP_ET100", "SM3_Shipped_BigSolDB"),
    ]
    if "SM1_xTB_Tuned" in tier1a_models:
        comparisons.insert(1, ("SM1_xTB_Tuned", "SM3_Shipped_BigSolDB"))
        comparisons.insert(2, ("SM1_xTB_Tuned", "SM3_ONSC_SameData"))
    for a_name, b_name in comparisons:
        p_rho = paired_comparison(tier1a_models[a_name]["per_solute"], tier1a_models[b_name]["per_solute"], "rho")
        p_tau = paired_comparison(tier1a_models[a_name]["per_solute"], tier1a_models[b_name]["per_solute"], "tau")
        nova_paired_tests[f"{b_name}_vs_{a_name}"] = {"rho": p_rho, "tau": p_tau}
        print(
            f"  {b_name} vs {a_name} (n={p_rho['n_paired']}): "
            f"Δrho={p_rho['delta_mean']:+.3f} [{p_rho['ci95_lo']:+.3f}, {p_rho['ci95_hi']:+.3f}] "
            f"(p={p_rho['wilcoxon_p']:.2e}, W/T/L={p_rho['b_wins']}/{p_rho['ties']}/{p_rho['a_wins']}) | "
            f"Δtau={p_tau['delta_mean']:+.3f} (p={p_tau['wilcoxon_p']:.2e})"
        )

    # Tanimoto-binned comparison on Novartis OOD (SM1_xTB_ET100 vs SM3_ONSC vs SM3_Shipped)
    tani_bins = [(0.0, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 1.01)]
    nova_tani_rows = []
    for lo, hi in tani_bins:
        bin_ids = [
            sid for sid in shared_nova_ids
            if lo <= sm3_nova_meta[sid]["max_tanimoto"] < hi
        ]
        if not bin_ids:
            continue
        row = {"bin": f"{lo:.1f}-{min(hi, 1.0):.1f}", "n": len(bin_ids)}
        for mname in ["SM1_xTB_ET100", "SM1_CountECFP_ET100", "SM3_ONSC_SameData", "SM3_Shipped_BigSolDB"]:
            if mname in tier1a_models:
                vals = [tier1a_models[mname]["per_solute"][sid]["rho"] for sid in bin_ids]
                vals = [v for v in vals if math.isfinite(v)]
                row[f"{mname}_rho"] = float(np.mean(vals)) if vals else float("nan")
        nova_tani_rows.append(row)

    # Save per-solute Novartis CSV
    nova_sol_out = RESULTS_DIR / "tier1a_tier2_novartis_public_domain_per_solute.tsv"
    with nova_sol_out.open("w", encoding="utf-8", newline="") as f:
        model_keys = list(tier1a_models.keys())
        cols = ["solute_id", "smiles", "n_solvents", "max_tanimoto_bigsoldb", "top5_tanimoto_bigsoldb"]
        for mk in model_keys:
            cols.extend([f"{mk}_rho", f"{mk}_tau"])
        w = csv.writer(f, delimiter="\t")
        w.writerow(cols)
        for sid in shared_nova_ids:
            r = [
                sid,
                nova_id_to_smi[sid],
                sm3_nova_scores[sid]["n_solv"],
                f"{sm3_nova_meta[sid]['max_tanimoto']:.4f}",
                f"{sm3_nova_meta[sid]['top5_tanimoto']:.4f}",
            ]
            for mk in model_keys:
                sc = tier1a_models[mk]["per_solute"].get(sid, {})
                r.append(f"{sc.get('rho', float('nan')):.4f}")
                r.append(f"{sc.get('tau', float('nan')):.4f}")
            w.writerow(r)

    # =========================================================================
    # TIER 1B: ONSC 5-FOLD SOLUTE-DISJOINT CV (SM1) vs. ZERO-SHOT SM3
    # =========================================================================
    print("\n" + "=" * 78)
    print("TIER 1B — ONSC (`open_notebook`) 5-Fold Solute-Disjoint CV vs. SM3 Zero-Shot")
    print("=" * 78)

    # Build clean pure-solvent ONSC ground truth (median across replicate pure-solvent rows, >=3 solvents)
    onsc_truth_all: dict[str, dict[str, float]] = defaultdict(dict)
    for _, r in td_onsc_pure_dedup.iterrows():
        onsc_truth_all[r["solute SMILES"]][r["solvent SMILES"]] = float(r["conc"])
    onsc_eval_solutes = sorted([u for u, m in onsc_truth_all.items() if len(m) >= 3])
    onsc_smi_to_id = {u: f"ONSC_{i:04d}" for i, u in enumerate(onsc_eval_solutes)}
    onsc_id_to_smi = {v: k for k, v in onsc_smi_to_id.items()}
    onsc_truth_by_id = {onsc_smi_to_id[u]: onsc_truth_all[u] for u in onsc_eval_solutes}

    onsc_tsv_rows = [
        (u, v, 298.15, c, onsc_smi_to_id[u])
        for u in onsc_eval_solutes
        for v, c in onsc_truth_all[u].items()
    ]

    # Run SM3 zero-shot on ONSC via `solvmate validate-ext` (strictly excludes all BigSolDB v2.2 overlap!)
    sm3_onsc_zs_scores, sm3_onsc_zs_meta, sm3_onsc_zs_stdout = run_sm3_validate_ext(
        cli, sm3_shipped, bigsoldb_csv, onsc_tsv_rows, "ONSC_Pure_SM3_ZeroShot", seed=42
    )
    print(sm3_onsc_zs_stdout.strip())
    shared_onsc_ids = sorted(sm3_onsc_zs_scores.keys())
    print(
        f"\nONSC pure-solvent solutes (>=3 solvents): {len(onsc_eval_solutes)} total -> "
        f"{len(shared_onsc_ids)} strictly unseen by BigSolDB v2.2."
    )

    # Run SM1 5-fold solute-disjoint CV (exact legacy `add_cross_fold_by_col` seed=123)
    all_onsc_solutes = td_onsc["solute SMILES"].unique().tolist()
    fold_map = assign_legacy_cv_folds(all_onsc_solutes, n_cv=5, seed=123)
    td_onsc = td_onsc.copy()
    td_onsc["cross_fold"] = td_onsc["solute SMILES"].map(fold_map)

    tier1b_variants = [
        ("SM1_xTB_5FoldCV_ONSC", False, False),       # pairwise xTB, trained on 4 ONSC folds
        ("SM1_xTB_5FoldCV_ONSC+Nova", True, False),   # pairwise xTB, trained on 4 ONSC folds + Nova (shipped v0.1 scope)
        ("SM1_xTB_Abs_5FoldCV_ONSC", False, True),    # AbsoluteRecommender xTB (for logS MAE + ranking)
    ]
    tier1b_results: dict[str, dict] = {}

    for label, include_nova, is_abs in tier1b_variants:
        seed_oof_scores_all = []
        seed_oof_scores_shared = []
        for seed in seeds:
            oof_preds_by_id: dict[str, dict[str, float]] = {}
            for cv_test in sorted(set(fold_map.values())):
                df_tr = td_onsc[td_onsc["cross_fold"] != cv_test].copy()
                if include_nova:
                    # Exclude any nova solute matching test fold by SMILES or parent key
                    test_sols = set(td_onsc[td_onsc["cross_fold"] == cv_test]["solute SMILES"].unique())
                    test_pks = {rdkit_parent_key(s) for s in test_sols} - {None}
                    nova_ok = td_nova[
                        ~td_nova["solute SMILES"].isin(test_sols)
                        & ~td_nova["solute SMILES"].map(lambda s: rdkit_parent_key(s) in test_pks)
                    ]
                    df_tr = pd.concat([df_tr, nova_ok], ignore_index=True)

                test_eval_u = [u for u in onsc_eval_solutes if fold_map.get(u) == cv_test]
                if not test_eval_u:
                    continue

                feat = LegacyXTBFeaturizer(xtb_piv)
                feat.fit(df_tr["solute SMILES"].unique().tolist() + df_tr["solvent SMILES"].unique().tolist())
                reg = make_sm1_regressor("et100", seed=seed, n_jobs=-1)

                if is_abs:
                    X_tr = feat.transform_absolute(
                        df_tr["solute SMILES"].tolist(), df_tr["solvent SMILES"].tolist()
                    )
                    y_tr = df_tr["conc"].to_numpy(dtype=np.float64)
                else:
                    pairs_tr = build_legacy_pairs(df_tr, n_min=50, sample_seed=123)
                    X_tr = feat.transform_pairs(
                        pairs_tr["solute SMILES"].tolist(),
                        pairs_tr["solvent SMILES a"].tolist(),
                        pairs_tr["solvent SMILES b"].tolist(),
                    )
                    y_tr = pairs_tr["conc diff"].to_numpy(dtype=np.float64)

                reg.fit(X_tr, y_tr)
                test_s2s = {u: sorted(onsc_truth_all[u].keys()) for u in test_eval_u}
                raw_preds = sm1_predict_scores_for_solutes(reg, feat, test_s2s, is_absolute=is_abs)
                for u, smap in raw_preds.items():
                    oof_preds_by_id[onsc_smi_to_id[u]] = smap

            sc_all = score_predictions(onsc_truth_by_id, oof_preds_by_id, list(onsc_truth_by_id.keys()))
            sc_shared = {sid: sc_all[sid] for sid in shared_onsc_ids if sid in sc_all}
            seed_oof_scores_all.append(sc_all)
            seed_oof_scores_shared.append(sc_shared)

        avg_shared: dict[str, dict[str, float]] = {}
        for sid in shared_onsc_ids:
            avg_shared[sid] = {
                "n_solv": seed_oof_scores_shared[0][sid]["n_solv"],
                "rho": float(np.nanmean([sc[sid]["rho"] for sc in seed_oof_scores_shared])),
                "tau": float(np.nanmean([sc[sid]["tau"] for sc in seed_oof_scores_shared])),
                "mae": float(np.nanmean([sc[sid]["mae"] for sc in seed_oof_scores_shared])),
                "rmse": float(np.nanmean([sc[sid]["rmse"] for sc in seed_oof_scores_shared])),
            }
        all_rhos = [summarize_scores(sc)["mean_rho"] for sc in seed_oof_scores_all]
        all_taus = [summarize_scores(sc)["mean_tau"] for sc in seed_oof_scores_all]
        sh_rhos = [summarize_scores(sc)["mean_rho"] for sc in seed_oof_scores_shared]
        sh_taus = [summarize_scores(sc)["mean_tau"] for sc in seed_oof_scores_shared]
        sh_meds = [summarize_scores(sc)["median_rho"] for sc in seed_oof_scores_shared]
        sh_maes = [summarize_scores(sc)["mean_mae"] for sc in seed_oof_scores_shared]
        tier1b_results[label] = {
            "all_n": len(seed_oof_scores_all[0]),
            "all_mean_rho": float(np.mean(all_rhos)),
            "all_mean_tau": float(np.mean(all_taus)),
            "shared_n": len(shared_onsc_ids),
            "shared_mean_rho": float(np.mean(sh_rhos)),
            "shared_std_rho_seeds": float(np.std(sh_rhos, ddof=1)) if len(sh_rhos) > 1 else 0.0,
            "shared_median_rho": float(np.mean(sh_meds)),
            "shared_mean_tau": float(np.mean(sh_taus)),
            "shared_std_tau_seeds": float(np.std(sh_taus, ddof=1)) if len(sh_taus) > 1 else 0.0,
            "shared_mean_mae": float(np.mean(sh_maes)) if is_abs else float("nan"),
            "per_solute": avg_shared,
        }
        mae_str = f" | abs MAE={np.mean(sh_maes):.3f}" if is_abs else ""
        print(
            f"  {label:30s} | ALL(n={len(seed_oof_scores_all[0])}): rho={np.mean(all_rhos):.3f} tau={np.mean(all_taus):.3f} "
            f"| SHARED(n={len(shared_onsc_ids)}): rho={np.mean(sh_rhos):.3f} ± {np.std(sh_rhos, ddof=1):.3f} "
            f"(med={np.mean(sh_meds):.3f}) tau={np.mean(sh_taus):.3f}{mae_str}"
        )

    sm3_onsc_sum = summarize_scores(sm3_onsc_zs_scores)
    tier1b_results["SM3_Shipped_ZeroShot"] = {
        "shared_n": sm3_onsc_sum["n_solutes"],
        "shared_mean_rho": sm3_onsc_sum["mean_rho"],
        "shared_std_rho_seeds": 0.0,
        "shared_median_rho": sm3_onsc_sum["median_rho"],
        "shared_mean_tau": sm3_onsc_sum["mean_tau"],
        "shared_std_tau_seeds": 0.0,
        "shared_mean_mae": sm3_onsc_sum["mean_mae"],
        "per_solute": sm3_onsc_zs_scores,
    }
    print(
        f"  {'SM3_Shipped_ZeroShot':30s} | SHARED(n={sm3_onsc_sum['n_solutes']}): "
        f"rho={sm3_onsc_sum['mean_rho']:.3f} (med={sm3_onsc_sum['median_rho']:.3f}) "
        f"tau={sm3_onsc_sum['mean_tau']:.3f} | abs MAE={sm3_onsc_sum['mean_mae']:.3f}"
    )

    # Paired tests on ONSC shared strictly-unseen subset
    print("\nPaired Statistical Comparisons on ONSC (BigSolDB-disjoint shared subset):")
    onsc_paired_tests = {}
    for a_name in ["SM1_xTB_5FoldCV_ONSC", "SM1_xTB_5FoldCV_ONSC+Nova", "SM1_xTB_Abs_5FoldCV_ONSC"]:
        p_rho = paired_comparison(tier1b_results[a_name]["per_solute"], sm3_onsc_zs_scores, "rho")
        p_tau = paired_comparison(tier1b_results[a_name]["per_solute"], sm3_onsc_zs_scores, "tau")
        entry = {"rho": p_rho, "tau": p_tau}
        if a_name == "SM1_xTB_Abs_5FoldCV_ONSC":
            entry["mae"] = paired_comparison(tier1b_results[a_name]["per_solute"], sm3_onsc_zs_scores, "mae")
        onsc_paired_tests[f"SM3_vs_{a_name}"] = entry
        extra = f" | ΔMAE={entry['mae']['delta_mean']:+.3f} (p={entry['mae']['wilcoxon_p']:.2e})" if "mae" in entry else ""
        print(
            f"  SM3 vs {a_name} (n={p_rho['n_paired']}): "
            f"Δrho={p_rho['delta_mean']:+.3f} [{p_rho['ci95_lo']:+.3f}, {p_rho['ci95_hi']:+.3f}] "
            f"(p={p_rho['wilcoxon_p']:.2e}, W/T/L={p_rho['b_wins']}/{p_rho['ties']}/{p_rho['a_wins']}) | "
            f"Δtau={p_tau['delta_mean']:+.3f}{extra}"
        )

    # Save ONSC per-solute TSV
    onsc_sol_out = RESULTS_DIR / "tier1b_onsc_public_domain_per_solute.tsv"
    with onsc_sol_out.open("w", encoding="utf-8", newline="") as f:
        mkeys = list(tier1b_results.keys())
        cols = ["solute_id", "smiles", "n_solvents", "max_tanimoto_bigsoldb"]
        for mk in mkeys:
            cols.extend([f"{mk}_rho", f"{mk}_tau", f"{mk}_mae"])
        w = csv.writer(f, delimiter="\t")
        w.writerow(cols)
        for sid in shared_onsc_ids:
            r = [
                sid,
                onsc_id_to_smi[sid],
                sm3_onsc_zs_scores[sid]["n_solv"],
                f"{sm3_onsc_zs_meta[sid]['max_tanimoto']:.4f}",
            ]
            for mk in mkeys:
                sc = tier1b_results[mk]["per_solute"].get(sid, {})
                r.extend([
                    f"{sc.get('rho', float('nan')):.4f}",
                    f"{sc.get('tau', float('nan')):.4f}",
                    f"{sc.get('mae', float('nan')):.4f}",
                ])
            w.writerow(r)

    # Save structured JSON summary for reproducible reporting
    def strip_per_sol(d: dict) -> dict:
        return {k: {kk: vv for kk, vv in v.items() if kk != "per_solute"} for k, v in d.items()}

    summary = {
        "seeds": seeds,
        "sm3_epochs_tier2": args.sm3_epochs,
        "tier1a_tier2_novartis": {
            "n_input_nova": len(nova_solutes_all),
            "n_excluded_onsc_overlap": len(nova_excluded_onsc),
            "n_shared_strictly_unseen": len(shared_nova_ids),
            "models": strip_per_sol(tier1a_models),
            "paired_tests": nova_paired_tests,
            "tanimoto_bins": nova_tani_rows,
        },
        "tier1b_onsc": {
            "n_onsc_pure_ge3": len(onsc_eval_solutes),
            "n_shared_bigsoldb_disjoint": len(shared_onsc_ids),
            "models": strip_per_sol(tier1b_results),
            "paired_tests": onsc_paired_tests,
        },
    }
    summary_path = RESULTS_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all results to {RESULTS_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
