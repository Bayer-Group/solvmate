#!/usr/bin/env python3
"""Reproducible 3-seed comparison of Chemprop v2 (MulticomponentMPNN) vs. Solvmate 3.0.

Trains standard Chemprop v2 (`MulticomponentMPNN`, two separate `BondMessagePassing`
D-MPNN encoders with `d_h = 300`, `depth = 3`, `637,801` params, + temperature `x_d`)
and Solvmate 3.0 (`GINEConv` + van 't Hoff head, `hidden = 96`, `layers = 3`, `198,629` params)
on the EXACT same parent-grouped `BigSolDB v2.2` splits (`seeds = 42, 43, 44`, exported
by `solvmate export-splits`), and evaluates both models under identical leak-free
protocols and metrics across:

  1. BigSolDB v2.2 TEST (in-domain, exact per-seed held-out solutes)
  2. SolProp CombiSolu-Exp (strictly unseen external)
  3. SolProp CombiSolu-Exp-HighT (strictly unseen external)
  4. MixtureSolDB PureEndpoints (strictly unseen external)
  5. MixtureSolDB BinaryMixtures -> marked `n/a` for standard 2-component Chemprop
  6. ONSC Solid Ambient Pure (strictly unseen external)
  7. Pooled All External Pure (plus ECFP4 Max-Tanimoto similarity bins)
  8. Novartis OOD (from legacy commit `990a7c5`, 3-way comparison with SM1 & SM3)

Usage (from repo root):
  # Full end-to-end 3-seed run:
  MPLCONFIGDIR=sm3/experiments/chemprop_vs_sm3/.cache/mpl \\
    sm3/experiments/chemprop_vs_sm3/.cache/env/bin/python -u \\
    sm3/experiments/chemprop_vs_sm3/run_chemprop_vs_sm3.py --seeds 42,43,44 --epochs 30

  # Or train individual seeds in parallel, then aggregate with `--eval-only`:
  ... run_chemprop_vs_sm3.py --only-train-seed 42 --epochs 30 --threads 3 &
  ... run_chemprop_vs_sm3.py --only-train-seed 43 --epochs 30 --threads 3 &
  ... run_chemprop_vs_sm3.py --only-train-seed 44 --epochs 30 --threads 3 &
  wait
  ... run_chemprop_vs_sm3.py --eval-only --seeds 42,43,44
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightning import pytorch as pl
from rdkit import Chem
from scipy.stats import kendalltau, pearsonr, spearmanr, wilcoxon

from chemprop import data as cp_data
from chemprop import featurizers as cp_feat
from chemprop import models as cp_models
from chemprop import nn as cp_nn

warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
EXPERIMENTS_DIR = HERE.parent
SM3_DIR = EXPERIMENTS_DIR.parent
REPO_ROOT = SM3_DIR.parent
CACHE_DIR = HERE / ".cache"
SPLITS_DIR = CACHE_DIR / "splits"
CKPT_DIR = CACHE_DIR / "checkpoints"
RESULTS_DIR = HERE / "results"
BIGSOLDB_CSV = SM3_DIR / "public_domain_data" / "BigSolDBv2.2.csv"
VALIDATION_DIR = REPO_ROOT / "validation"

sys.path.insert(0, str(EXPERIMENTS_DIR))
from run_external_validation import (  # noqa: E402
    build_solvent_molar_density_table,
    extract_mixturesoldb,
    extract_onsc,
    extract_solprop,
    write_tsv,
)

DEFAULT_TEMP_K = 298.15
SM3_TEMP_HEAD = "vanthoff"  # temperature head of the released Solvmate 3.0 model
SM3_N_PARAMS = 198_629
VAN_T_HOFF_KJ_PER_B = math.log(10.0) * 8.314_462_618  # 19.14473...


# ---------------------------------------------------------------------------
# Helpers: Rust CLI, temperature features, MolGraph cache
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


def ensure_splits(cli: Path, seeds: list[int]) -> None:
    missing = [s for s in seeds if not (SPLITS_DIR / f"seed{s}" / "train.csv").exists()]
    if missing:
        SPLITS_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(cli),
                "export-splits",
                "--data", str(BIGSOLDB_CSV),
                "--seeds", ",".join(str(s) for s in missing),
                "--out", str(SPLITS_DIR),
            ],
            check=True,
        )


def ensure_sm3_models(cli: Path, seeds: list[int], sm3_epochs: int = 60) -> dict[int, tuple[Path, float]]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[int, tuple[Path, float]] = {}
    for seed in seeds:
        mpath = CKPT_DIR / f"sm3_{SM3_TEMP_HEAD}_seed{seed}.sm3"
        tpath = CKPT_DIR / f"sm3_{SM3_TEMP_HEAD}_seed{seed}_train_sec.txt"
        if mpath.exists() and tpath.exists():
            out[seed] = (mpath, float(tpath.read_text().strip()))
            continue
        t0 = time.perf_counter()
        subprocess.run(
            [
                str(cli),
                "train",
                "--data", str(BIGSOLDB_CSV),
                "--out", str(mpath),
                "--epochs", str(sm3_epochs),
                "--hidden", "96",
                "--layers", "3",
                "--temp-head", SM3_TEMP_HEAD,
                "--seed", str(seed),
                "--eval-every", "10",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        tpath.write_text(f"{dt:.4f}\n", encoding="utf-8")
        out[seed] = (mpath, dt)
        print(f"  [SM3] Trained seed={seed} ({sm3_epochs} ep) in {dt:.1f}s -> {mpath.name}")
    return out


def encode_temp_xd(temps_k: np.ndarray) -> np.ndarray:
    """Identical `[t_lin, t_vh]` temperature encoding used by Solvmate 3.0's MLP baseline."""
    t = np.clip(temps_k.astype(np.float64), 100.0, 1000.0)
    t_lin = (t - DEFAULT_TEMP_K) / 50.0
    t_vh = (1000.0 / t) - (1000.0 / DEFAULT_TEMP_K)
    return np.column_stack([t_lin, t_vh]).astype(np.float32)


def phi1_temp(temp_k: float) -> float:
    t = min(max(temp_k, 100.0), 1000.0)
    return (1000.0 / DEFAULT_TEMP_K) - (1000.0 / t)


class SharedMolGraphCache:
    """Deduplicates RDKit/Chemprop MolGraph featurization per unique SMILES string."""

    def __init__(self) -> None:
        self.featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
        self._mols: dict[str, Chem.Mol] = {}
        self._graphs: dict[str, object] = {}

    def get_mol_and_graph(self, smi: str):
        if smi not in self._graphs:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f"RDKit failed to parse SMILES: {smi}")
            self._mols[smi] = mol
            self._graphs[smi] = self.featurizer(mol)
        return self._mols[smi], self._graphs[smi]


def build_multicomponent_dataset(
    solu_smis: list[str],
    solv_smis: list[str],
    temps_k: np.ndarray,
    log_s: np.ndarray | None,
    mg_cache: SharedMolGraphCache,
) -> cp_data.MulticomponentDataset:
    xd = encode_temp_xd(temps_k)
    ys = None if log_s is None else log_s.astype(np.float32).reshape(-1, 1)

    pts_u, pts_v = [], []
    graphs_u, graphs_v = [], []
    for i, (su, sv) in enumerate(zip(solu_smis, solv_smis)):
        mu, gu = mg_cache.get_mol_and_graph(su)
        mv, gv = mg_cache.get_mol_and_graph(sv)
        yi = None if ys is None else ys[i]
        pts_u.append(cp_data.MoleculeDatapoint(mol=mu, y=yi, x_d=xd[i]))
        pts_v.append(cp_data.MoleculeDatapoint(mol=mv))
        graphs_u.append(gu)
        graphs_v.append(gv)

    d_u = cp_data.MoleculeDataset(pts_u, mg_cache.featurizer)
    d_v = cp_data.MoleculeDataset(pts_v, mg_cache.featurizer)
    d_u._cache = graphs_u
    d_v._cache = graphs_v
    mcd = cp_data.MulticomponentDataset([d_u, d_v])
    mcd.cache = True
    return mcd


def load_split_csv(path: Path) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    solu, solv, temps, logs = [], [], [], []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            solu.append(r["SMILES_Solute"].strip())
            solv.append(r["SMILES_Solvent"].strip())
            temps.append(float(r["Temperature_K"]))
            logs.append(float(r["LogS(mol/L)"]))
    return solu, solv, np.array(temps, dtype=np.float64), np.array(logs, dtype=np.float64)


# ---------------------------------------------------------------------------
# Chemprop v2 training & checkpoint loading
# ---------------------------------------------------------------------------

def train_chemprop_seed(
    seed: int,
    epochs: int = 30,
    batch_size: int = 512,
    threads: int = 4,
) -> dict:
    """Trains standard Chemprop v2 MulticomponentMPNN on `seed{seed}` split."""
    torch.set_num_threads(threads)
    pl.seed_everything(seed, workers=True)

    seed_ckpt_dir = CKPT_DIR / f"chemprop_seed{seed}"
    meta_file = seed_ckpt_dir / "meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if Path(meta["best_ckpt"]).exists() and meta.get("epochs") == epochs:
            print(f"  [Chemprop seed={seed}] Reusing cached checkpoint: {meta['best_ckpt']}")
            return meta

    seed_ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Remove any old ckpts if retraining with different epoch count
    for old in seed_ckpt_dir.glob("*.ckpt"):
        old.unlink()

    mg_cache = SharedMolGraphCache()
    tr_u, tr_v, tr_t, tr_y = load_split_csv(SPLITS_DIR / f"seed{seed}" / "train.csv")
    va_u, va_v, va_t, va_y = load_split_csv(SPLITS_DIR / f"seed{seed}" / "valid.csv")

    t_feat0 = time.perf_counter()
    tr_mcd = build_multicomponent_dataset(tr_u, tr_v, tr_t, tr_y, mg_cache)
    va_mcd = build_multicomponent_dataset(va_u, va_v, va_t, va_y, mg_cache)
    t_feat = time.perf_counter() - t_feat0

    y_scaler = tr_mcd.normalize_targets()
    va_mcd.normalize_targets(y_scaler)
    xd_scalers = tr_mcd.normalize_inputs("X_d")
    va_mcd.normalize_inputs("X_d", xd_scalers)

    tr_loader = cp_data.build_dataloader(tr_mcd, batch_size=batch_size, shuffle=True, num_workers=0)
    va_loader = cp_data.build_dataloader(va_mcd, batch_size=batch_size, shuffle=False, num_workers=0)

    mp = cp_nn.MulticomponentMessagePassing(
        blocks=[cp_nn.BondMessagePassing(), cp_nn.BondMessagePassing()],
        n_components=2,
        shared=False,
    )
    agg = cp_nn.MeanAggregation()
    out_tf = cp_nn.UnscaleTransform.from_standard_scaler(y_scaler)
    ffn = cp_nn.RegressionFFN(input_dim=mp.output_dim + 2, output_transform=out_tf)
    model = cp_models.MulticomponentMPNN(
        mp,
        agg,
        ffn,
        batch_norm=True,
        metrics=[cp_nn.metrics.MAE(), cp_nn.metrics.RMSE()],
    )
    n_params = sum(p.numel() for p in model.parameters())

    ckpt_cb = pl.callbacks.ModelCheckpoint(
        dirpath=str(seed_ckpt_dir),
        filename="best-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        devices=1,
        logger=False,
        callbacks=[ckpt_cb],
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=False,
    )

    print(
        f"  [Chemprop seed={seed}] Training {n_params:,} params ({epochs} ep, bs={batch_size}, "
        f"threads={threads}, train={len(tr_y):,}, val={len(va_y):,}, feat={t_feat:.1f}s)..."
    )
    t0 = time.perf_counter()
    trainer.fit(model, tr_loader, va_loader)
    train_sec = time.perf_counter() - t0

    best_ckpt = Path(ckpt_cb.best_model_path)
    ckpt_bytes = best_ckpt.stat().st_size
    meta = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "n_params": n_params,
        "train_sec": train_sec,
        "feat_sec": t_feat,
        "best_val_loss": float(ckpt_cb.best_model_score),
        "best_ckpt": str(best_ckpt),
        "ckpt_bytes": ckpt_bytes,
        "y_mean": float(y_scaler.mean_[0]),
        "y_scale": float(y_scaler.scale_[0]),
        "xd_mean": [float(x) for x in xd_scalers[0].mean_],
        "xd_scale": [float(x) for x in xd_scalers[0].scale_],
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  [Chemprop seed={seed}] Done in {train_sec:.1f}s | best_val_loss={meta['best_val_loss']:.4f} "
        f"| ckpt={ckpt_bytes/1024/1024:.2f} MB"
    )
    return meta


def predict_chemprop(
    meta: dict,
    solu_smis: list[str],
    solv_smis: list[str],
    temps_k: np.ndarray,
    mg_cache: SharedMolGraphCache,
    batch_size: int = 512,
) -> tuple[np.ndarray, float]:
    """Runs inference with a trained Chemprop v2 checkpoint, returning physical LogS(mol/L) preds."""
    model = cp_models.MulticomponentMPNN.load_from_checkpoint(meta["best_ckpt"], map_location="cpu")
    model.eval()

    # Build dataset and apply exact training X_d scaling
    mcd = build_multicomponent_dataset(solu_smis, solv_smis, temps_k, None, mg_cache)
    xd_mean = np.array(meta["xd_mean"], dtype=np.float32)
    xd_scale = np.array(meta["xd_scale"], dtype=np.float32)
    for pt in mcd.datasets[0].data:
        pt.x_d = (pt.x_d - xd_mean) / xd_scale

    loader = cp_data.build_dataloader(mcd, batch_size=batch_size, shuffle=False, num_workers=0)
    t0 = time.perf_counter()
    preds_chunks = []
    with torch.no_grad():
        for batch in loader:
            bmg, V_ds, X_d, *_ = batch
            out = model(bmg, V_ds, X_d)
            preds_chunks.append(out.squeeze(-1).cpu().numpy())
    dt = time.perf_counter() - t0
    return np.concatenate(preds_chunks).astype(np.float64), dt


# ---------------------------------------------------------------------------
# Exact Experiment 5 metric computation (100% parity with Rust dataset.rs)
# ---------------------------------------------------------------------------

def evenly_spaced_indices(n: int, max_n: int) -> list[int]:
    if n <= max_n:
        return list(range(n))
    return [int(round(i * (n - 1) / (max_n - 1))) for i in range(max_n)]


def ols_slope(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    dx = x - x.mean()
    sxx = float(np.dot(dx, dx))
    if sxx < 1e-12:
        return None
    return float(np.dot(dx, y - y.mean()) / sxx)


def safe_spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    r = float(spearmanr(x, y).statistic)
    return r if math.isfinite(r) else None


def safe_kendall(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    t = float(kendalltau(x, y, variant="b").statistic)
    return t if math.isfinite(t) else None


def evaluate_predictions_exp5(
    solute_keys: list[str],
    solvent_keys: list[str],
    temps_k: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subsample_all_cond: bool = True,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Exact mirror of `solvmate-nn/src/dataset.rs` & `external.rs` evaluation metrics."""
    by_solu: dict[str, list[int]] = collections.defaultdict(list)
    for i, sk in enumerate(solute_keys):
        by_solu[sk].append(i)

    all_rhos, all_taus = [], []
    cs_rhos, cs_taus = [], []
    temp_delta_errs = []
    dh_true_all, dh_pred_all = [], []
    within_solute_dh_rhos = []
    per_solute: dict[str, dict[str, float]] = {}

    for sk, idxs in by_solu.items():
        # Group by solvent for T-curves and within-solvent ΔT
        by_solv: dict[str, list[int]] = collections.defaultdict(list)
        for i in idxs:
            by_solv[solvent_keys[i]].append(i)

        solu_dh_t, solu_dh_p = [], []
        for sv, s_idxs in by_solv.items():
            # Sort by temperature, average duplicate temperatures (same as external.rs)
            by_t: dict[int, list[int]] = collections.defaultdict(list)
            for i in s_idxs:
                by_t[int(round(temps_k[i] * 10.0))].append(i)
            pts = []
            for tk10 in sorted(by_t.keys()):
                g = by_t[tk10]
                pts.append((
                    float(np.mean([temps_k[i] for i in g])),
                    float(np.mean([y_true[i] for i in g])),
                    float(np.mean([y_pred[i] for i in g])),
                ))
            for a in range(len(pts)):
                for b in range(a + 1, len(pts)):
                    if abs(pts[b][0] - pts[a][0]) >= 10.0:
                        d_t = pts[b][1] - pts[a][1]
                        d_p = pts[b][2] - pts[a][2]
                        temp_delta_errs.append(abs(d_p - d_t))
            if len(pts) >= 4 and (pts[-1][0] - pts[0][0]) >= 20.0:
                phis = [phi1_temp(p[0]) for p in pts]
                yt_c = [p[1] for p in pts]
                yp_c = [p[2] for p in pts]
                bt = ols_slope(phis, yt_c)
                bp = ols_slope(phis, yp_c)
                if bt is not None and bp is not None:
                    dht = bt * VAN_T_HOFF_KJ_PER_B
                    dhp = bp * VAN_T_HOFF_KJ_PER_B
                    dh_true_all.append(dht)
                    dh_pred_all.append(dhp)
                    solu_dh_t.append(dht)
                    solu_dh_p.append(dhp)

        if len(solu_dh_t) >= 3:
            rdh = safe_spearman(solu_dh_p, solu_dh_t)
            if rdh is not None:
                within_solute_dh_rhos.append(rdh)

        # Collapse identical (solvent, rounded T) conditions
        by_cond: dict[tuple[str, int], list[int]] = collections.defaultdict(list)
        for i in idxs:
            by_cond[(solvent_keys[i], int(round(temps_k[i] * 10.0)))].append(i)
        conds = []
        for (sv, tk10) in sorted(by_cond.keys()):
            g = by_cond[(sv, tk10)]
            conds.append((
                sv,
                float(np.mean([temps_k[i] for i in g])),
                float(np.mean([y_true[i] for i in g])),
                float(np.mean([y_pred[i] for i in g])),
            ))

        # 1) All-condition ranking
        rho_all, tau_all = None, None
        if len(conds) >= 3:
            sub = [conds[j] for j in evenly_spaced_indices(len(conds), 48)] if subsample_all_cond else conds
            yt_s = [c[2] for c in sub]
            yp_s = [c[3] for c in sub]
            rho_all = safe_spearman(yp_s, yt_s)
            tau_all = safe_kendall(yp_s, yt_s)
            if rho_all is not None:
                all_rhos.append(rho_all)
            if tau_all is not None:
                all_taus.append(tau_all)

        # 2) Cross-solvent ambient ranking (~25 °C within ±10 K, >= 3 distinct solvents)
        best_per_sv: dict[str, tuple[float, float, float]] = {}
        for sv, tk, yt_c, yp_c in conds:
            dt = abs(tk - DEFAULT_TEMP_K)
            if dt <= 10.0:
                if sv not in best_per_sv or dt < best_per_sv[sv][0]:
                    best_per_sv[sv] = (dt, yt_c, yp_c)
        rho_cs, tau_cs = None, None
        if len(best_per_sv) >= 3:
            vals = list(best_per_sv.values())
            yt_cs = [v[1] for v in vals]
            yp_cs = [v[2] for v in vals]
            rho_cs = safe_spearman(yp_cs, yt_cs)
            tau_cs = safe_kendall(yp_cs, yt_cs)
            if rho_cs is not None:
                cs_rhos.append(rho_cs)
            if tau_cs is not None:
                cs_taus.append(tau_cs)

        yt_u = y_true[idxs]
        yp_u = y_pred[idxs]
        per_solute[sk] = {
            "n_obs": len(idxs),
            "n_conds": len(conds),
            "all_rho": rho_all if rho_all is not None else float("nan"),
            "all_tau": tau_all if tau_all is not None else float("nan"),
            "cs_rho": rho_cs if rho_cs is not None else float("nan"),
            "cs_tau": tau_cs if tau_cs is not None else float("nan"),
            "abs_mae": float(np.mean(np.abs(yp_u - yt_u))),
            "abs_rmse": float(np.sqrt(np.mean((yp_u - yt_u) ** 2))),
        }

    abs_err = y_pred - y_true
    abs_mae = float(np.mean(np.abs(abs_err)))
    abs_rmse = float(np.sqrt(np.mean(abs_err ** 2)))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    abs_r2 = float(1.0 - np.sum(abs_err ** 2) / ss_tot) if ss_tot > 1e-12 else float("nan")
    dh_mae = float(np.mean(np.abs(np.array(dh_pred_all) - np.array(dh_true_all)))) if dh_true_all else float("nan")
    dh_r = float(pearsonr(dh_true_all, dh_pred_all).statistic) if len(dh_true_all) >= 2 else float("nan")

    summary = {
        "n_solutes": len(by_solu),
        "n_ranked": len(all_rhos),
        "n_cs25": len(cs_rhos),
        "n_obs": int(len(y_true)),
        "n_temp_curves": len(dh_true_all),
        "all_cond_rho": float(np.mean(all_rhos)) if all_rhos else float("nan"),
        "all_cond_rho_median": float(np.median(all_rhos)) if all_rhos else float("nan"),
        "all_cond_tau": float(np.mean(all_taus)) if all_taus else float("nan"),
        "cs_rho": float(np.mean(cs_rhos)) if cs_rhos else float("nan"),
        "cs_tau": float(np.mean(cs_taus)) if cs_taus else float("nan"),
        "abs_mae": abs_mae,
        "abs_rmse": abs_rmse,
        "abs_r2": abs_r2,
        "temp_delta_mae": float(np.mean(temp_delta_errs)) if temp_delta_errs else float("nan"),
        "dh_mae_kj": dh_mae,
        "dh_pearson_r": dh_r,
        "within_solute_dh_rho": float(np.mean(within_solute_dh_rhos)) if within_solute_dh_rhos else float("nan"),
    }
    return summary, per_solute


# ---------------------------------------------------------------------------
# External datasets extraction & exact Rust leak-free solute filtering
# ---------------------------------------------------------------------------

def extract_novartis_public_domain() -> list[tuple[str, str, float, float, str, str, str]]:
    """Extracts public-domain Novartis OOD rows from legacy commit `990a7c5` (excluding ONSC overlap)."""
    legacy_db = REPO_ROOT / "sm3" / "experiments" / "sm1_vs_sm3" / ".cache" / "sm1_legacy" / "data" / "training_data__public_domain.db"
    if not legacy_db.exists():
        tmp_dir = CACHE_DIR / "sm1_db"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cmd = f"git archive 990a7c5 data/training_data__public_domain.db | tar -x -C {tmp_dir}"
        subprocess.run(cmd, shell=True, cwd=str(REPO_ROOT), check=True)
        legacy_db = tmp_dir / "data" / "training_data__public_domain.db"

    con = sqlite3.connect(legacy_db)
    nova_rows = con.execute(
        'SELECT "solute SMILES", "solvent SMILES", conc FROM training_data WHERE source="nova" AND dont_use=0'
    ).fetchall()
    onsc_smis = set(
        r[0] for r in con.execute(
            'SELECT DISTINCT "solute SMILES" FROM training_data WHERE source="open_notebook" AND dont_use=0'
        ).fetchall()
    )
    con.close()

    # Match Tier 1A: exclude diuron (overlaps ONSC) so Novartis matches SM1/SM3 3-way set exactly
    out = []
    for u, v, c in nova_rows:
        if u in onsc_smis:
            continue
        out.append((u, v, DEFAULT_TEMP_K, float(c), "", "", ""))
    return out


def run_sm3_validate_ext_full(
    cli: Path,
    model_path: Path,
    rows: list[tuple[str, str, float, float, str, str, str]],
    name: str,
    seed: int,
) -> tuple[dict[str, float], dict[str, dict], str]:
    """Runs `solvmate validate-ext`, returning parsed summary metrics + per-solute table."""
    with tempfile.TemporaryDirectory(prefix="sm3_cp_ext_") as tmp:
        tmp_p = Path(tmp)
        ext_tsv = tmp_p / "ext.tsv"
        out_sol = tmp_p / "solutes.tsv"
        write_tsv(ext_tsv, rows)
        res = subprocess.run(
            [
                str(cli),
                "validate-ext",
                "--model", str(model_path),
                "--train-data", str(BIGSOLDB_CSV),
                "--ext-data", str(ext_tsv),
                "--name", name,
                "--seed", str(seed),
                "--out-solutes", str(out_sol),
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        stdout = res.stdout
        per_sol: dict[str, dict] = {}
        with out_sol.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                per_sol[r["canonical_smiles"]] = {
                    "canonical_smiles": r["canonical_smiles"],
                    "parent_key": r["parent_key"],
                    "name": r["name"],
                    "n_obs": int(r["num_obs"]),
                    "n_conds": int(r["num_conds"]),
                    "max_tanimoto": float(r["max_tanimoto"]),
                    "top5_tanimoto": float(r["top5_tanimoto"]),
                    "all_rho": float(r["all_cond_rho"]) if r["all_cond_rho"] else float("nan"),
                    "all_tau": float(r["all_cond_tau"]) if r["all_cond_tau"] else float("nan"),
                    "cs_rho": float(r["cs_rho"]) if r["cs_rho"] else float("nan"),
                    "cs_tau": float(r["cs_tau"]) if r["cs_tau"] else float("nan"),
                    "abs_mae": float(r["abs_mae"]) if r["abs_mae"] else float("nan"),
                    "abs_rmse": float(r["abs_rmse"]) if r["abs_rmse"] else float("nan"),
                }

        # Parse overall stdout metrics
        m_ov = re.search(
            r"OVERALL \((\d+) unseen, (\d+) ranked, (\d+) cs_25C, (\d+) obs, (\d+) T-curves\):", stdout
        )
        m_r = re.search(
            r"All-Cond rho=([-\d.nan]+) \(median=([-\d.nan]+), pair=[-\d.nan]+, abs=[-\d.nan]+, tau=([-\d.nan]+)\) \| Cross-Solvent\(25C\) rho=([-\d.nan]+) \(tau=([-\d.nan]+)\)",
            stdout,
        )
        m_a = re.search(
            r"Abs MAE=([-\d.nan]+) RMSE=([-\d.nan]+) R2=([-\d.nan]+) \| Within-Solvent dT_MAE=([-\d.nan]+) \| dH_MAE=([-\d.nan]+) kJ/mol dH_r=([-\d.nan]+) within_dH_rho=([-\d.nan]+)",
            stdout,
        )
        def pf(x: str) -> float:
            v = float(x)
            return v if math.isfinite(v) else float("nan")

        n_t_curves = int(m_ov.group(5))
        summ = {
            "n_solutes": int(m_ov.group(1)),
            "n_ranked": int(m_ov.group(2)),
            "n_cs25": int(m_ov.group(3)),
            "n_obs": int(m_ov.group(4)),
            "n_temp_curves": n_t_curves,
            "all_cond_rho": pf(m_r.group(1)),
            "all_cond_rho_median": pf(m_r.group(2)),
            "all_cond_tau": pf(m_r.group(3)),
            "cs_rho": pf(m_r.group(4)),
            "cs_tau": pf(m_r.group(5)),
            "abs_mae": pf(m_a.group(1)),
            "abs_rmse": pf(m_a.group(2)),
            "abs_r2": pf(m_a.group(3)),
            "temp_delta_mae": pf(m_a.group(4)) if pf(m_a.group(4)) > 0 else float("nan"),
            "dh_mae_kj": pf(m_a.group(5)) if n_t_curves > 0 else float("nan"),
            "dh_pearson_r": pf(m_a.group(6)) if n_t_curves > 0 else float("nan"),
            "within_solute_dh_rho": pf(m_a.group(7)) if n_t_curves > 0 else float("nan"),
        }
        return summ, per_sol, stdout


def run_sm3_eval_bigsoldb_test(cli: Path, model_path: Path, seed: int) -> dict[str, float]:
    res = subprocess.run(
        [str(cli), "eval", "--data", str(BIGSOLDB_CSV), "--model", str(model_path), "--seed", str(seed)],
        check=True,
        text=True,
        capture_output=True,
    )
    m = re.search(
        r"TEST \((\d+) solutes, (\d+) obs\): rho=([-\d.]+) \(cs=([-\d.]+), tau=([-\d.]+)\) \| "
        r"MAE=([-\d.]+) R2=([-\d.]+) \| dT_MAE=([-\d.]+) dH_MAE=([-\d.]+) kJ/mol dH_r=([-\d.]+) within_dH_rho=([-\d.]+)",
        res.stdout,
    )
    if not m:
        raise RuntimeError(f"Could not parse solvmate eval output:\n{res.stdout}")
    return {
        "n_ranked": int(m.group(1)),
        "n_obs": int(m.group(2)),
        "all_cond_rho": float(m.group(3)),
        "cs_rho": float(m.group(4)),
        "all_cond_tau": float(m.group(5)),
        "abs_mae": float(m.group(6)),
        "abs_r2": float(m.group(7)),
        "temp_delta_mae": float(m.group(8)),
        "dh_mae_kj": float(m.group(9)),
        "dh_pearson_r": float(m.group(10)),
        "within_solute_dh_rho": float(m.group(11)),
    }


def rdkit_canon_and_parent(smi: str) -> tuple[str | None, str | None]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, None
    can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    frags = Chem.GetMolFrags(mol, asMols=True)
    largest = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    pk = Chem.MolToSmiles(largest, isomericSmiles=False, canonical=True)
    return can, pk


def filter_external_rows_matching_sm3(
    rows: list[tuple[str, str, float, float, str, str, str]],
    sm3_per_sol: dict[str, dict],
) -> tuple[list[tuple[str, str, float, float, str]], dict[str, str]]:
    """Filters external rows to the EXACT strictly unseen solutes surviving `solvmate validate-ext`.

    Matches each row's RDKit canonical SMILES and parent key against `sm3_per_sol`'s
    surviving `(canonical_smiles, parent_key)` set, ensuring exact 1-to-1 solute parity
    between Chemprop v2 and Solvmate 3.0.
    Returns `(filtered_rows_with_sm3_key, sm3_key_to_rdkit_can)`.
    """
    # Map RDKit canonical SMILES & RDKit parent key of each surviving SM3 canonical solute -> sm3_key
    rd_can_to_sm3: dict[str, str] = {}
    rd_pk_to_sm3: dict[str, list[str]] = collections.defaultdict(list)
    for sm3_can in sm3_per_sol.keys():
        rcan, rpk = rdkit_canon_and_parent(sm3_can)
        if rcan:
            rd_can_to_sm3[rcan] = sm3_can
        if rpk:
            rd_pk_to_sm3[rpk].append(sm3_can)

    filtered: list[tuple[str, str, float, float, str]] = []
    row_smi_cache: dict[str, str | None] = {}
    for solu, solv, tk, ls, _cid, _cas, _name in rows:
        if ";" in solv:  # Pure-solvent only for standard 2-component Chemprop
            continue
        if solu not in row_smi_cache:
            # First check exact SM3 canonical string, then RDKit canonical, then unique parent key
            if solu in sm3_per_sol:
                row_smi_cache[solu] = solu
            else:
                rcan, rpk = rdkit_canon_and_parent(solu)
                if rcan and rcan in rd_can_to_sm3:
                    row_smi_cache[solu] = rd_can_to_sm3[rcan]
                elif rpk and len(rd_pk_to_sm3.get(rpk, [])) == 1:
                    row_smi_cache[solu] = rd_pk_to_sm3[rpk][0]
                else:
                    row_smi_cache[solu] = None
        sm3_key = row_smi_cache[solu]
        if sm3_key is not None:
            # Verify solvent parses in RDKit
            if Chem.MolFromSmiles(solv) is not None:
                filtered.append((solu, solv, tk, ls, sm3_key))
    return filtered, {v: k for k, v in rd_can_to_sm3.items()}


def paired_stat_test(
    sm3_by_sol: dict[str, dict[str, float]],
    cp_by_sol: dict[str, dict[str, float]],
    metric: str,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired comparison of `SM3 - Chemprop` on shared finite solutes."""
    shared = [
        k for k in sorted(set(sm3_by_sol.keys()) & set(cp_by_sol.keys()))
        if math.isfinite(sm3_by_sol[k].get(metric, float("nan")))
        and math.isfinite(cp_by_sol[k].get(metric, float("nan")))
    ]
    if len(shared) < 2:
        return {"n_paired": len(shared)}
    x_cp = np.array([cp_by_sol[k][metric] for k in shared], dtype=np.float64)
    x_sm3 = np.array([sm3_by_sol[k][metric] for k in shared], dtype=np.float64)
    diff = x_sm3 - x_cp

    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    nz = diff[np.abs(diff) > 1e-12]
    p_val = float(wilcoxon(nz).pvalue) if len(nz) >= 10 else float("nan")
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    return {
        "n_paired": len(diff),
        "mean_chemprop": float(x_cp.mean()),
        "mean_sm3": float(x_sm3.mean()),
        "delta_sm3_minus_cp": float(diff.mean()),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wilcoxon_p": p_val,
        "sm3_wins": wins,
        "ties": int(len(diff) - wins - losses),
        "cp_wins": losses,
    }


def agg_mean_std(vals: list[float]) -> tuple[float, float]:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return float("nan"), float("nan")
    m = float(np.mean(clean))
    s = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return m, s


def _fmt_pm(mean_val: float, std_val: float, dec: int = 3, bold: bool = False, math_suffix: str = "") -> str:
    if not (isinstance(mean_val, (int, float)) and math.isfinite(mean_val)):
        return "---"
    m_str = f"{mean_val:.{dec}f}"
    if bold:
        m_str = rf"\mathbf{{{m_str}}}"
    if isinstance(std_val, (int, float)) and math.isfinite(std_val):
        return rf"${m_str} \pm {std_val:.{dec}f}{math_suffix}$"
    return rf"${m_str}{math_suffix}$"


def _fmt_pair_cells(
    sm3_d: dict,
    cp_d: dict,
    key: str,
    dec: int = 3,
    higher_is_better: bool = True,
    math_suffix: str = "",
) -> tuple[str, str]:
    sm3_m = sm3_d.get(key, {}).get("mean", float("nan"))
    sm3_s = sm3_d.get(key, {}).get("std", float("nan"))
    cp_m = cp_d.get(key, {}).get("mean", float("nan"))
    cp_s = cp_d.get(key, {}).get("std", float("nan"))

    sm3_bold = False
    cp_bold = False
    if math.isfinite(sm3_m) and math.isfinite(cp_m):
        sm3_r = round(sm3_m, dec)
        cp_r = round(cp_m, dec)
        if sm3_r != cp_r:
            if higher_is_better:
                sm3_bold = sm3_r > cp_r
                cp_bold = cp_r > sm3_r
            else:
                sm3_bold = sm3_r < cp_r
                cp_bold = cp_r < sm3_r

    c_sm3 = _fmt_pm(sm3_m, sm3_s, dec=dec, bold=sm3_bold, math_suffix=math_suffix)
    c_cp = _fmt_pm(cp_m, cp_s, dec=dec, bold=cp_bold, math_suffix=math_suffix)
    return c_sm3, c_cp


def write_latex_table(summary: dict, tex_path: Path) -> None:
    """Export a publication-ready booktabs LaTeX table from `summary.json`."""
    seeds_str = ", ".join(str(s) for s in summary["seeds"])
    bs = summary["bigsoldb_test"]
    ext = summary["external_benchmarks"]

    lines: list[str] = [
        "% Auto-generated by sm3/experiments/chemprop_vs_sm3/run_chemprop_vs_sm3.py",
        "% Required LaTeX packages: \\usepackage{booktabs} \\usepackage{amsmath}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Three-seed comparison (seeds "
        + seeds_str
        + r", mean $\pm$ SD) of Solvmate~3.0 (\textsc{GINEConv} + van~'t~Hoff, 198{,}629 parameters) "
        + r"against Chemprop~v2 (\texttt{MulticomponentMPNN}, 637{,}801 parameters) trained on identical "
        + r"parent-grouped BigSolDB~2.2 splits and evaluated on strictly BigSolDB-disjoint external hold-out "
        + r"benchmarks. Bold indicates the better mean on each benchmark.}",
        r"\label{tab:chemprop_vs_sm3}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"Dataset & Model & All-Cond $\rho$ & $\rho_{\mathrm{cs}}$ ($\approx 25\,^\circ\mathrm{C}$) & $\tau_{b,\mathrm{cs}}$ & Abs MAE & $\Delta T$ MAE & $\Delta H_{\mathrm{sol}}$ MAE \\",
        r" & & & & & ($\log_{10} S$) & ($\log_{10} S$) & ($\mathrm{kJ\,mol^{-1}}$) \\",
        r"\midrule",
    ]

    # Helper to append a 2-row SM3 / Chemprop block
    def add_pair_block(
        label: str,
        sm3_d: dict,
        cp_d: dict,
        tau_key: str = "cs_tau",
        tau_math_suffix: str = "",
        abs_na: bool = False,
        cp_note: str = "",
    ) -> None:
        r_all = _fmt_pair_cells(sm3_d, cp_d, "all_cond_rho", dec=3, higher_is_better=True)
        r_cs = _fmt_pair_cells(sm3_d, cp_d, "cs_rho", dec=3, higher_is_better=True)
        r_tau = _fmt_pair_cells(sm3_d, cp_d, tau_key, dec=3, higher_is_better=True, math_suffix=tau_math_suffix)
        if abs_na:
            r_mae = (r"n/a$^{\ddagger}$", r"n/a$^{\ddagger}$")
        else:
            r_mae = _fmt_pair_cells(sm3_d, cp_d, "abs_mae", dec=3, higher_is_better=False)
        r_dt = _fmt_pair_cells(sm3_d, cp_d, "temp_delta_mae", dec=3, higher_is_better=False)
        r_dh = _fmt_pair_cells(sm3_d, cp_d, "dh_mae_kj", dec=1, higher_is_better=False)

        lines.append(
            f"{label} & Solvmate~3.0 & {r_all[0]} & {r_cs[0]} & {r_tau[0]} & {r_mae[0]} & {r_dt[0]} & {r_dh[0]} \\\\"
        )
        lines.append(
            f" & Chemprop~v2{cp_note} & {r_all[1]} & {r_cs[1]} & {r_tau[1]} & {r_mae[1]} & {r_dt[1]} & {r_dh[1]} \\\\"
        )

    # 1. In-domain reference
    add_pair_block(
        r"BigSolDB~2.2 (test)",
        bs["sm3_mean_std"],
        bs["chemprop_mean_std"],
        tau_key="all_cond_tau",
        tau_math_suffix=r"^{\dagger}",
    )
    lines.append(r"\midrule")

    # 2. External benchmarks (dataset labels matching Table 1)
    add_pair_block(
        r"SolProp Exp",
        ext["SolProp_CombiSolu-Exp"]["sm3_mean_std"],
        ext["SolProp_CombiSolu-Exp"]["chemprop_mean_std"],
    )
    lines.append(r"\addlinespace[2pt]")

    add_pair_block(
        r"SolProp Exp-HighT",
        ext["SolProp_CombiSolu-Exp-HighT"]["sm3_mean_std"],
        ext["SolProp_CombiSolu-Exp-HighT"]["chemprop_mean_std"],
    )
    lines.append(r"\addlinespace[2pt]")

    add_pair_block(
        r"MixtureSolDB pure",
        ext["MixtureSolDB_PureEndpoints"]["sm3_mean_std"],
        ext["MixtureSolDB_PureEndpoints"]["chemprop_mean_std"],
    )
    lines.append(r"\addlinespace[2pt]")

    # Binary mixtures (zero-shot SM3 Exp 5 reference vs. n/a for standard 2-component Chemprop v2)
    lines.append(
        r"MixtureSolDB binary$^{\S}$ & Solvmate~3.0 & $\mathbf{0.788}$ & $\mathbf{0.797}$ & $\mathbf{0.733}$ & $\mathbf{0.784}$ & $\mathbf{0.118}$ & $\mathbf{10.3}$ \\"
    )
    lines.append(
        r" & Chemprop~v2 & n/a & n/a & n/a & n/a & n/a & n/a \\"
    )
    lines.append(r"\addlinespace[2pt]")

    add_pair_block(
        r"ONSC",
        ext["ONSC_Solid_Ambient_Pure"]["sm3_mean_std"],
        ext["ONSC_Solid_Ambient_Pure"]["chemprop_mean_std"],
        cp_note="$^{*}$",
    )
    lines.append(r"\midrule")

    add_pair_block(
        r"\textbf{Pooled external (pure)}",
        ext["Pooled_All_External_Pure"]["sm3_mean_std"],
        ext["Pooled_All_External_Pure"]["chemprop_mean_std"],
        cp_note="$^{*}$",
    )
    lines.append(r"\midrule")

    add_pair_block(
        r"Novartis OOD ($n = 294$)",
        ext["Novartis_OOD"]["sm3_mean_std"],
        ext["Novartis_OOD"]["chemprop_mean_std"],
        abs_na=True,
    )
    lines.append(
        r" & \textit{Solvmate~1.0 xTB (ref)} & $0.460 \pm 0.005$ & $0.460 \pm 0.005$ & $0.376 \pm 0.004$ & n/a$^{\ddagger}$ & --- & --- \\"
    )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{flushleft}\scriptsize",
        r"$^{\dagger}$All-condition Kendall $\tau_b$ on BigSolDB~2.2 test.\\",
        r"$^{\S}$Zero-shot binary mixtures: standard two-component Chemprop~v2 does not support variable-composition mixtures natively (n/a); Solvmate~3.0 row reports the Experiment~5 seed-42 checkpoint.\\",
        r"$^{*}$RDKit sanitization skips 32 of 2{,}422 raw ONSC solutes (7 CS25 solutes) that pure-Rust Solvmate~3.0 parses; paired Wilcoxon tests strictly compare the shared RDKit-parseable intersection ($n = 139$ CS25 on ONSC, $p = 1.70\times 10^{-4}$; $n = 165$ CS25 on Pooled external pure, $p = 6.28\times 10^{-5}$).\\",
        r"$^{\ddagger}$Novartis OOD records ordinal solubility classes (1--4), so absolute $\log_{10} S$ MAE is not applicable; Solvmate~1.0 xTB reference is taken from \texttt{sm1\_vs\_sm3}.",
        r"\end{flushleft}",
        r"\end{table*}",
        "",
    ])

    tex_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="3-seed Chemprop v2 vs. Solvmate 3.0 benchmark.")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=30, help="Chemprop v2 max_epochs")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--only-train-seed", type=int, default=0, help="Train only one Chemprop seed and exit")
    parser.add_argument("--eval-only", action="store_true", help="Skip Chemprop training (use cached ckpts)")
    parser.add_argument("--tex-only", action="store_true", help="Regenerate results/chemprop_vs_sm3_table.tex from results/summary.json and exit")
    args = parser.parse_args()

    if args.tex_only:
        summary_path = RESULTS_DIR / "summary.json"
        assert summary_path.exists(), f"Missing {summary_path}; run benchmark first."
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tex_path = RESULTS_DIR / "chemprop_vs_sm3_table.tex"
        write_latex_table(summary, tex_path)
        print(f"Saved LaTeX table to {tex_path}")
        return 0

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cli = get_sm3_cli()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if args.only_train_seed:
        ensure_splits(cli, [args.only_train_seed])
        train_chemprop_seed(args.only_train_seed, epochs=args.epochs, batch_size=args.batch_size, threads=args.threads)
        return 0

    ensure_splits(cli, seeds)

    # 1. Train/load Chemprop v2 checkpoints for all seeds
    cp_metas: dict[int, dict] = {}
    for seed in seeds:
        if args.eval_only:
            mf = CKPT_DIR / f"chemprop_seed{seed}" / "meta.json"
            assert mf.exists(), f"Missing cached Chemprop checkpoint metadata: {mf}"
            cp_metas[seed] = json.loads(mf.read_text(encoding="utf-8"))
        else:
            cp_metas[seed] = train_chemprop_seed(seed, epochs=args.epochs, batch_size=args.batch_size, threads=args.threads)

    # 2. Train/load Solvmate 3.0 checkpoints for all seeds (exact matching splits)
    print(f"\nEnsuring 3-seed Solvmate 3.0 checkpoints (epochs=60, hidden=96, layers=3, {SM3_TEMP_HEAD})...")
    sm3_models = ensure_sm3_models(cli, seeds, sm3_epochs=60)

    # 3. Extract external pure-solvent datasets verbatim from validation/ + legacy Novartis
    c0_table = build_solvent_molar_density_table(BIGSOLDB_CSV)
    solprop_exp = extract_solprop(VALIDATION_DIR / "SolProp_v1.2_exp.zip", "SolProp_v1.2/Data/CombiSolu-Exp.csv")
    solprop_hight = extract_solprop(VALIDATION_DIR / "SolProp_v1.2_exp.zip", "SolProp_v1.2/Data/CombiSolu-Exp-HighT.csv")
    ms_pure, _ms_mix, _ = extract_mixturesoldb(VALIDATION_DIR / "MixtureSolDB.csv.zip", c0_table)
    onsc_all, _ = extract_onsc(VALIDATION_DIR / "20150430SolubilitiesSum.xlsx")
    onsc_pure = [r for r in onsc_all if ";" not in r[1]]
    pooled_pure = solprop_exp + solprop_hight + ms_pure + onsc_pure
    nova_rows = extract_novartis_public_domain()

    ext_datasets = [
        ("SolProp_CombiSolu-Exp", solprop_exp),
        ("SolProp_CombiSolu-Exp-HighT", solprop_hight),
        ("MixtureSolDB_PureEndpoints", ms_pure),
        ("ONSC_Solid_Ambient_Pure", onsc_pure),
        ("Pooled_All_External_Pure", pooled_pure),
        ("Novartis_OOD", nova_rows),
    ]

    mg_cache = SharedMolGraphCache()
    torch.set_num_threads(args.threads)

    # 4. Evaluate BigSolDB v2.2 TEST (in-domain, exact per-seed test split)
    print("\n" + "=" * 86)
    print("IN-DOMAIN REFERENCE — BigSolDB v2.2 TEST (3-seed exact parent-grouped splits)")
    print("=" * 86)
    bs_sm3_seeds, bs_cp_seeds = [], []
    for seed in seeds:
        sm3_m = run_sm3_eval_bigsoldb_test(cli, sm3_models[seed][0], seed)
        bs_sm3_seeds.append(sm3_m)

        te_u, te_v, te_t, te_y = load_split_csv(SPLITS_DIR / f"seed{seed}" / "test.csv")
        # Map raw test solute SMILES -> canonical solute_id from exported solutes.csv for exact grouping
        te_pred, te_dt = predict_chemprop(cp_metas[seed], te_u, te_v, te_t, mg_cache)
        # Group by RDKit canonical SMILES (1-to-1 with BigSolDB solutes)
        te_u_can = [rdkit_canon_and_parent(s)[0] or s for s in te_u]
        cp_m, _ = evaluate_predictions_exp5(te_u_can, te_v, te_t, te_y, te_pred)
        cp_m["infer_sec"] = te_dt
        bs_cp_seeds.append(cp_m)
        print(
            f"  seed={seed} | SM3: rho={sm3_m['all_cond_rho']:.3f} cs={sm3_m['cs_rho']:.3f} MAE={sm3_m['abs_mae']:.3f} dT={sm3_m['temp_delta_mae']:.3f} dH={sm3_m['dh_mae_kj']:.1f} "
            f"| Chemprop: rho={cp_m['all_cond_rho']:.3f} cs={cp_m['cs_rho']:.3f} MAE={cp_m['abs_mae']:.3f} dT={cp_m['temp_delta_mae']:.3f} dH={cp_m['dh_mae_kj']:.1f} ({te_dt:.1f}s)"
        )

    # 5. Evaluate ALL external hold-out benchmarks across all 3 seeds
    print("\n" + "=" * 86)
    print("EXTERNAL HOLD-OUT BENCHMARKS — 3-Seed Chemprop v2 vs. Solvmate 3.0")
    print("=" * 86)

    ext_summary: dict[str, dict] = {}
    pooled_tani_table = []
    per_solute_export_rows = []

    for ds_name, raw_rows in ext_datasets:
        sm3_seed_sums, cp_seed_sums = [], []
        sm3_seed_persol, cp_seed_persol = [], []
        ref_sm3_persol = None
        filtered_rows = None

        for seed in seeds:
            sm3_s, sm3_ps, _ = run_sm3_validate_ext_full(cli, sm3_models[seed][0], raw_rows, ds_name, seed)
            sm3_seed_sums.append(sm3_s)
            sm3_seed_persol.append(sm3_ps)
            if ref_sm3_persol is None:
                ref_sm3_persol = sm3_ps
                filtered_rows, _ = filter_external_rows_matching_sm3(raw_rows, ref_sm3_persol)
                print(
                    f"\n[{ds_name}] Unseen solutes={sm3_s['n_solutes']} | SM3 obs={sm3_s['n_obs']} | "
                    f"Chemprop matched obs={len(filtered_rows)}"
                )

            fu = [r[0] for r in filtered_rows]
            fv = [r[1] for r in filtered_rows]
            ft = np.array([r[2] for r in filtered_rows], dtype=np.float64)
            fy = np.array([r[3] for r in filtered_rows], dtype=np.float64)
            fk = [r[4] for r in filtered_rows]

            cp_pred, cp_dt = predict_chemprop(cp_metas[seed], fu, fv, ft, mg_cache)
            cp_s, cp_ps = evaluate_predictions_exp5(fk, fv, ft, fy, cp_pred)
            cp_s["infer_sec"] = cp_dt
            cp_seed_sums.append(cp_s)
            cp_seed_persol.append(cp_ps)

        # Average per-solute metrics across the 3 seeds for paired statistical tests
        avg_sm3_ps, avg_cp_ps = {}, {}
        for sk in sorted(ref_sm3_persol.keys()):
            avg_sm3_ps[sk] = {
                m: float(np.nanmean([ps[sk][m] for ps in sm3_seed_persol if sk in ps]))
                for m in ("all_rho", "all_tau", "cs_rho", "cs_tau", "abs_mae", "abs_rmse")
            }
            if all(sk in ps for ps in cp_seed_persol):
                avg_cp_ps[sk] = {
                    m: float(np.nanmean([ps[sk][m] for ps in cp_seed_persol]))
                    for m in ("all_rho", "all_tau", "cs_rho", "cs_tau", "abs_mae", "abs_rmse")
                }

        paired_cs_rho = paired_stat_test(avg_sm3_ps, avg_cp_ps, "cs_rho")
        paired_all_rho = paired_stat_test(avg_sm3_ps, avg_cp_ps, "all_rho")
        paired_mae = paired_stat_test(avg_sm3_ps, avg_cp_ps, "abs_mae")

        metric_keys = [
            "all_cond_rho", "all_cond_rho_median", "all_cond_tau",
            "cs_rho", "cs_tau", "abs_mae", "abs_rmse", "abs_r2",
            "temp_delta_mae", "dh_mae_kj", "dh_pearson_r", "within_solute_dh_rho",
        ]
        sm3_agg = {k: agg_mean_std([s[k] for s in sm3_seed_sums]) for k in metric_keys}
        cp_agg = {k: agg_mean_std([s[k] for s in cp_seed_sums]) for k in metric_keys}

        ext_summary[ds_name] = {
            "n_solutes": sm3_seed_sums[0]["n_solutes"],
            "n_ranked": sm3_seed_sums[0]["n_ranked"],
            "n_cs25": sm3_seed_sums[0]["n_cs25"],
            "n_obs_sm3": sm3_seed_sums[0]["n_obs"],
            "n_obs_chemprop": cp_seed_sums[0]["n_obs"],
            "sm3_mean_std": {k: {"mean": v[0], "std": v[1]} for k, v in sm3_agg.items()},
            "chemprop_mean_std": {k: {"mean": v[0], "std": v[1]} for k, v in cp_agg.items()},
            "sm3_seeds": sm3_seed_sums,
            "chemprop_seeds": cp_seed_sums,
            "paired_tests": {
                "cs_rho": paired_cs_rho,
                "all_rho": paired_all_rho,
                "abs_mae": paired_mae,
            },
        }

        print(
            f"  SM3      : All-Cond rho={sm3_agg['all_cond_rho'][0]:.3f}±{sm3_agg['all_cond_rho'][1]:.3f} | "
            f"CS25 rho={sm3_agg['cs_rho'][0]:.3f}±{sm3_agg['cs_rho'][1]:.3f} (tau={sm3_agg['cs_tau'][0]:.3f}) | "
            f"MAE={sm3_agg['abs_mae'][0]:.3f}±{sm3_agg['abs_mae'][1]:.3f} | "
            f"dT={sm3_agg['temp_delta_mae'][0]:.3f} | dH={sm3_agg['dh_mae_kj'][0]:.1f}"
        )
        print(
            f"  Chemprop : All-Cond rho={cp_agg['all_cond_rho'][0]:.3f}±{cp_agg['all_cond_rho'][1]:.3f} | "
            f"CS25 rho={cp_agg['cs_rho'][0]:.3f}±{cp_agg['cs_rho'][1]:.3f} (tau={cp_agg['cs_tau'][0]:.3f}) | "
            f"MAE={cp_agg['abs_mae'][0]:.3f}±{cp_agg['abs_mae'][1]:.3f} | "
            f"dT={cp_agg['temp_delta_mae'][0]:.3f} | dH={cp_agg['dh_mae_kj'][0]:.1f}"
        )
        if paired_cs_rho.get("n_paired", 0) >= 2:
            print(
                f"  Paired CS25 rho (SM3 - CP, n={paired_cs_rho['n_paired']}): "
                f"Δ={paired_cs_rho['delta_sm3_minus_cp']:+.3f} "
                f"[{paired_cs_rho['ci95_lo']:+.3f}, {paired_cs_rho['ci95_hi']:+.3f}] "
                f"(p={paired_cs_rho['wilcoxon_p']:.2e}, W/T/L={paired_cs_rho['sm3_wins']}/{paired_cs_rho['ties']}/{paired_cs_rho['cp_wins']})"
            )

        # Save per-solute comparison rows (with public_domain filename)
        for sk in sorted(ref_sm3_persol.keys()):
            if sk not in avg_cp_ps:
                continue
            per_solute_export_rows.append({
                "dataset": ds_name,
                "canonical_smiles": sk,
                "max_tanimoto_train": f"{ref_sm3_persol[sk]['max_tanimoto']:.4f}",
                "n_obs": ref_sm3_persol[sk]["n_obs"],
                "sm3_all_rho": f"{avg_sm3_ps[sk]['all_rho']:.4f}",
                "cp_all_rho": f"{avg_cp_ps[sk]['all_rho']:.4f}",
                "sm3_cs_rho": f"{avg_sm3_ps[sk]['cs_rho']:.4f}",
                "cp_cs_rho": f"{avg_cp_ps[sk]['cs_rho']:.4f}",
                "sm3_cs_tau": f"{avg_sm3_ps[sk]['cs_tau']:.4f}",
                "cp_cs_tau": f"{avg_cp_ps[sk]['cs_tau']:.4f}",
                "sm3_abs_mae": f"{avg_sm3_ps[sk]['abs_mae']:.4f}",
                "cp_abs_mae": f"{avg_cp_ps[sk]['abs_mae']:.4f}",
            })

        # Tanimoto-binned breakdown on Pooled_All_External_Pure
        if ds_name == "Pooled_All_External_Pure":
            bins = [(i / 10.0, (i + 1) / 10.0) for i in range(10)]
            for lo, hi in bins:
                hi_cmp = hi + 0.01 if hi >= 1.0 else hi
                keys_b = [
                    sk for sk in avg_cp_ps.keys()
                    if lo <= ref_sm3_persol[sk]["max_tanimoto"] < hi_cmp
                ]
                if not keys_b:
                    continue
                def mmean(d, m):
                    vs = [d[k][m] for k in keys_b if math.isfinite(d[k][m])]
                    return float(np.mean(vs)) if vs else float("nan")
                pooled_tani_table.append({
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n_solutes": len(keys_b),
                    "n_cs25": sum(1 for k in keys_b if math.isfinite(avg_sm3_ps[k]["cs_rho"])),
                    "sm3_all_rho": mmean(avg_sm3_ps, "all_rho"),
                    "cp_all_rho": mmean(avg_cp_ps, "all_rho"),
                    "sm3_cs_rho": mmean(avg_sm3_ps, "cs_rho"),
                    "cp_cs_rho": mmean(avg_cp_ps, "cs_rho"),
                    "sm3_abs_mae": mmean(avg_sm3_ps, "abs_mae"),
                    "cp_abs_mae": mmean(avg_cp_ps, "abs_mae"),
                })

    # Write per-solute TSV (explicitly includes `public_domain` in filename!)
    per_sol_path = RESULTS_DIR / "chemprop_vs_sm3_public_domain_per_solute.tsv"
    if per_solute_export_rows:
        with per_sol_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_solute_export_rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(per_solute_export_rows)

    # Aggregate BigSolDB TEST summary
    bs_keys = ["all_cond_rho", "cs_rho", "all_cond_tau", "abs_mae", "abs_r2", "temp_delta_mae", "dh_mae_kj", "dh_pearson_r", "within_solute_dh_rho"]
    bs_summary = {
        "sm3_mean_std": {k: {"mean": agg_mean_std([s[k] for s in bs_sm3_seeds])[0], "std": agg_mean_std([s[k] for s in bs_sm3_seeds])[1]} for k in bs_keys},
        "chemprop_mean_std": {k: {"mean": agg_mean_std([s[k] for s in bs_cp_seeds])[0], "std": agg_mean_std([s[k] for s in bs_cp_seeds])[1]} for k in bs_keys},
        "sm3_seeds": bs_sm3_seeds,
        "chemprop_seeds": bs_cp_seeds,
    }

    summary = {
        "seeds": seeds,
        "chemprop_config": {
            "version": "2.3.1",
            "architecture": "MulticomponentMPNN (2x BondMessagePassing d_h=300 depth=3 shared=False + MeanAggregation + BatchNorm + RegressionFFN + x_d=[t_lin, t_vh])",
            "n_params": cp_metas[seeds[0]]["n_params"],
            "epochs": cp_metas[seeds[0]]["epochs"],
            "batch_size": cp_metas[seeds[0]]["batch_size"],
            "mean_train_sec": float(np.mean([cp_metas[s]["train_sec"] for s in seeds])),
            "mean_ckpt_mb": float(np.mean([cp_metas[s]["ckpt_bytes"] for s in seeds]) / 1024 / 1024),
        },
        "sm3_config": {
            "architecture": f"Siamese GINEConv (hidden=96, layers=3, temp_head={SM3_TEMP_HEAD}, joint abs=0.4/pair=1.0)",
            "n_params": SM3_N_PARAMS,
            "epochs": 60,
            "mean_train_sec": float(np.mean([sm3_models[s][1] for s in seeds])),
            "ckpt_kib": float(sm3_models[seeds[0]][0].stat().st_size / 1024),
        },
        "bigsoldb_test": bs_summary,
        "external_benchmarks": ext_summary,
        "pooled_pure_tanimoto_bins": pooled_tani_table,
    }

    summary_path = RESULTS_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tex_path = RESULTS_DIR / "chemprop_vs_sm3_table.tex"
    write_latex_table(summary, tex_path)
    print(f"\nSaved full summary to {summary_path}, per-solute table to {per_sol_path}, and LaTeX table to {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
