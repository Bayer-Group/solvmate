#!/usr/bin/env python3
"""Dataset statistics (temperature resolution, MW distributions) and Fig. 3-style UMAP plot.

Directly addresses the Datasets section checks:
  1. Fraction of unique (solute, solvent) combinations with >1 distinct temperature
     (both exact distinct T rounded to 0.1 K and with temperature span >= 1 K),
     plus median/mean temperatures per curve and observation share.
  2. Unique-solute Molecular Weight (MW, Da) distributions across every dataset
     in Table 1 plus Novartis OOD (drug-like pharmaceutical reference from sm1).
  3. Publication-ready 2-panel figure (PNG + SVG + PDF) analogous to Fig. 3 of
     Solvmate 1.0:
       - Panel A: MW boxplot by dataset source
       - Panel B: 2D-UMAP KDE contour plot on count-ECFP4 (radius=2, 2048-dim)
         showing chemical-space overlap of BigSolDB 2.2, ONSC, and Novartis OOD
         (with SolProp & MixtureSolDB overlaid or plotted cleanly).

Usage (from repo root):
  MPLCONFIGDIR=sm3/experiments/chemprop_vs_sm3/.cache/mpl \\
    sm3/experiments/chemprop_vs_sm3/.cache/env/bin/python \\
    sm3/experiments/analyze_datasets_mw_temp_umap.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

EXPERIMENTS_DIR = Path(__file__).resolve().parent
SM3_DIR = EXPERIMENTS_DIR.parent
REPO_ROOT = SM3_DIR.parent
BIGSOLDB_CSV = SM3_DIR / "public_domain_data" / "BigSolDBv2.2.csv"
VALIDATION_DIR = REPO_ROOT / "validation"
OUT_DIR = EXPERIMENTS_DIR / "dataset_analysis"

sys.path.insert(0, str(EXPERIMENTS_DIR))
from run_external_validation import (  # noqa: E402
    build_solvent_molar_density_table,
    extract_mixturesoldb,
    extract_onsc,
    extract_solprop,
)


def canon_smiles_and_mol(smi: str) -> tuple[str | None, Chem.Mol | None]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, None
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True), mol


def parent_key(mol: Chem.Mol) -> str:
    frags = Chem.GetMolFrags(mol, asMols=True)
    largest = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    return Chem.MolToSmiles(largest, isomericSmiles=False, canonical=True)


def extract_bigsoldb_rows(csv_path: Path) -> list[tuple[str, str, float, float]]:
    """Exact Table 1 valid LogS(mol/L) subset of BigSolDB v2.2."""
    rows: list[tuple[str, str, float, float]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            solu = row.get("SMILES_Solute", "").strip()
            solv = row.get("SMILES_Solvent", "").strip()
            t_raw = row.get("Temperature_K", "").strip()
            ls_raw = row.get("LogS(mol/L)", "").strip()
            if not solu or solu == "-" or not solv or solv == "-" or not t_raw or not ls_raw:
                continue
            try:
                tk = float(t_raw)
                ls = float(ls_raw)
            except ValueError:
                continue
            if math.isfinite(tk) and tk > 0.0 and math.isfinite(ls):
                rows.append((solu, solv, tk, ls))
    return rows


def extract_novartis_rows() -> list[tuple[str, str, float, float]]:
    """Extracts public-domain Novartis OOD rows from legacy commit 990a7c5."""
    cached = REPO_ROOT / "sm3" / "experiments" / "sm1_vs_sm3" / ".cache" / "sm1_legacy" / "data" / "training_data__public_domain.db"
    tmp_dir_obj = None
    if cached.exists():
        db_path = cached
    else:
        tmp_dir_obj = tempfile.TemporaryDirectory(prefix="sm3_nova_")
        tmp_p = Path(tmp_dir_obj.name)
        subprocess.run(
            f"git archive 990a7c5 data/training_data__public_domain.db | tar -x -C {tmp_p}",
            shell=True,
            cwd=str(REPO_ROOT),
            check=True,
        )
        db_path = tmp_p / "data" / "training_data__public_domain.db"

    con = sqlite3.connect(db_path)
    nova_rows = con.execute(
        'SELECT "solute SMILES", "solvent SMILES", conc FROM training_data WHERE source="nova" AND dont_use=0'
    ).fetchall()
    con.close()
    if tmp_dir_obj is not None:
        tmp_dir_obj.cleanup()
    return [(u, v, 298.15, float(c)) for u, v, c in nova_rows]


def analyze_source(
    name: str,
    rows: list[tuple[str, str, float, float]],
    strip_mix_frac: bool = False,
) -> tuple[dict, dict[str, Chem.Mol]]:
    """Computes temperature-resolution stats and unique-solute MW stats."""
    # Group observations by canonical (solute, solvent) pair
    solu_cache: dict[str, tuple[str | None, Chem.Mol | None]] = {}
    solv_cache: dict[str, str] = {}
    pair_temps: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
    unique_mols: dict[str, Chem.Mol] = {}

    n_rows_valid = 0
    for solu, solv, tk, _ls in rows:
        if solu not in solu_cache:
            solu_cache[solu] = canon_smiles_and_mol(solu)
        can_u, mol_u = solu_cache[solu]
        if can_u is None or mol_u is None:
            # Fallback to raw string for temperature pairing if RDKit fails
            can_u = solu
        else:
            unique_mols[can_u] = mol_u

        if solv not in solv_cache:
            if ";" in solv:
                # Binary mixture format: "smi1:frac1;smi2:frac2"
                parts = []
                for part in solv.split(";"):
                    if ":" in part:
                        s_smi, frac = part.rsplit(":", 1)
                        cs, _ = canon_smiles_and_mol(s_smi)
                        cs = cs or s_smi
                        parts.append(cs if strip_mix_frac else f"{cs}:{float(frac):.4f}")
                    else:
                        cs, _ = canon_smiles_and_mol(part)
                        parts.append(cs or part)
                solv_cache[solv] = ";".join(sorted(parts))
            else:
                cs, _ = canon_smiles_and_mol(solv)
                solv_cache[solv] = cs or solv

        if math.isfinite(tk):
            pair_temps[(can_u, solv_cache[solv])].append(tk)
            n_rows_valid += 1

    # Temperature resolution per (solute, solvent) pair
    n_pairs = len(pair_temps)
    n_multi_t_01k = 0  # >= 2 distinct temps rounded to 0.1 K
    n_multi_t_1k = 0   # temperature span >= 1.0 K
    n_obs_in_multi_01k = 0
    n_obs_in_multi_1k = 0
    n_temps_per_pair: list[int] = []
    spans_multi: list[float] = []

    for temps in pair_temps.values():
        distinct_01k = {round(t, 1) for t in temps}
        n_d = len(distinct_01k)
        n_temps_per_pair.append(n_d)
        span = max(temps) - min(temps)
        if n_d >= 2:
            n_multi_t_01k += 1
            n_obs_in_multi_01k += len(temps)
            spans_multi.append(span)
        if span >= 1.0:
            n_multi_t_1k += 1
            n_obs_in_multi_1k += len(temps)

    # Molecular weight stats over unique RDKit-parseable solutes
    mws = np.array([Descriptors.MolWt(m) for m in unique_mols.values()], dtype=np.float64)
    q25, q50, q75 = np.percentile(mws, [25, 50, 75]) if len(mws) else (math.nan, math.nan, math.nan)

    stats = {
        "source": name,
        "n_obs": n_rows_valid,
        "n_unique_solutes_rdkit": len(unique_mols),
        "n_solute_solvent_pairs": n_pairs,
        "n_pairs_gt1_temp_01k": n_multi_t_01k,
        "frac_pairs_gt1_temp_01k": n_multi_t_01k / max(n_pairs, 1),
        "n_pairs_span_ge1k": n_multi_t_1k,
        "frac_pairs_span_ge1k": n_multi_t_1k / max(n_pairs, 1),
        "frac_obs_in_multi_temp_01k": n_obs_in_multi_01k / max(n_rows_valid, 1),
        "frac_obs_in_multi_temp_1k": n_obs_in_multi_1k / max(n_rows_valid, 1),
        "mean_temps_per_pair": float(np.mean(n_temps_per_pair)) if n_temps_per_pair else 0.0,
        "median_temps_per_pair": float(np.median(n_temps_per_pair)) if n_temps_per_pair else 0.0,
        "median_span_k_multi": float(np.median(spans_multi)) if spans_multi else 0.0,
        "mw_mean": float(np.mean(mws)) if len(mws) else math.nan,
        "mw_std": float(np.std(mws, ddof=1)) if len(mws) > 1 else math.nan,
        "mw_median": float(q50),
        "mw_q25": float(q25),
        "mw_q75": float(q75),
        "mw_min": float(np.min(mws)) if len(mws) else math.nan,
        "mw_max": float(np.max(mws)) if len(mws) else math.nan,
        "frac_mw_ge_300": float(np.mean(mws >= 300.0)) if len(mws) else math.nan,
        "frac_mw_300_500": float(np.mean((mws >= 300.0) & (mws <= 500.0))) if len(mws) else math.nan,
        "frac_mw_gt_500": float(np.mean(mws > 500.0)) if len(mws) else math.nan,
    }
    return stats, unique_mols


def compute_count_ecfp(mols: list[Chem.Mol], radius: int = 2, fp_size: int = 2048) -> np.ndarray:
    """Count-ECFP4 (Morgan radius=2, 2048-dim), matching Solvmate 1.0 Fig. 3B."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    arr = np.zeros((len(mols), fp_size), dtype=np.float32)
    for i, m in enumerate(mols):
        arr[i] = gen.GetCountFingerprintAsNumPy(m)
    return arr


def make_figure_3_style(
    source_mols: dict[str, dict[str, Chem.Mol]],
    out_dir: Path,
    umap_seed: int = 42,
) -> dict:
    """Generates a publication-ready 2-panel figure analogous to Fig. 3 of Solvmate 1.0."""
    sns.set_theme(style="darkgrid", context="paper", font_scale=1.15)
    plt.rcParams["svg.fonttype"] = "none"

    # --- Panel A data: MW per unique solute across all sources ---
    order_a = [
        "ONSC",
        "SolProp Exp",
        "SolProp Exp-HighT",
        "MixtureSolDB pure",
        "MixtureSolDB binary",
        "BigSolDB 2.2",
        "Novartis OOD",
    ]
    mw_rows = []
    for src in order_a:
        for mol in source_mols[src].values():
            mw_rows.append({"source": src, "mol_weight": Descriptors.MolWt(mol)})
    df_mw = pd.DataFrame(mw_rows)

    # --- Panel B data: Joint 2D-UMAP on count-ECFP4 (BigSolDB 2.2, ONSC, Novartis OOD) ---
    # Fit UMAP on deduplicated union of unique solutes across all sources so coordinates
    # represent the shared global chemical space, then project each source cleanly.
    all_unique_smiles: dict[str, Chem.Mol] = {}
    for src in order_a:
        for smi, mol in source_mols[src].items():
            if smi not in all_unique_smiles:
                all_unique_smiles[smi] = mol

    smi_list = sorted(all_unique_smiles.keys())
    mol_list = [all_unique_smiles[s] for s in smi_list]
    print(f"Computing count-ECFP4 (2048-dim) for {len(mol_list):,} unique solutes across all datasets...")
    X_fp = compute_count_ecfp(mol_list, radius=2, fp_size=2048)

    print("Running 2D-UMAP projection on count-ECFP4 (metric='cosine', random_state=42)...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric="cosine",
        random_state=umap_seed,
        n_jobs=1,
        compatibility_layout=True,
    )
    coords = reducer.fit_transform(X_fp)
    smi_to_xy = {s: (float(coords[i, 0]), float(coords[i, 1])) for i, s in enumerate(smi_list)}

    # Build Panel B dataframe for the three primary chemical spaces (BigSolDB 2.2, ONSC, Novartis OOD)
    umap_sources = ["ONSC", "BigSolDB 2.2", "Novartis OOD"]
    umap_rows = []
    for src in umap_sources:
        for smi in source_mols[src].keys():
            x, y = smi_to_xy[smi]
            umap_rows.append({"source": src, "UMAP d1": x, "UMAP d2": y})
    df_umap = pd.DataFrame(umap_rows)

    # --- Draw 2-panel vertical figure matching sm1 Fig. 3 layout ---
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7.2, 9.2), gridspec_kw={"height_ratios": [1.0, 1.15]})

    palette_a = {
        "ONSC": "#dd8452",
        "SolProp Exp": "#8172b3",
        "SolProp Exp-HighT": "#937860",
        "MixtureSolDB pure": "#64b5cd",
        "MixtureSolDB binary": "#55a868",
        "BigSolDB 2.2": "#4c72b0",
        "Novartis OOD": "#c44e52",
    }
    sns.boxplot(
        data=df_mw,
        x="source",
        y="mol_weight",
        order=order_a,
        hue="source",
        palette=palette_a,
        legend=False,
        fliersize=2.5,
        linewidth=1.1,
        ax=ax_a,
    )
    ax_a.set_xlabel("")
    ax_a.set_ylabel("Molecular weight (Da)")
    ax_a.set_ylim(0, 1280)
    ax_a.tick_params(axis="x", rotation=22)
    for lbl in ax_a.get_xticklabels():
        lbl.set_ha("right")
    ax_a.text(-0.11, 1.04, "A", transform=ax_a.transAxes, fontsize=18, fontweight="bold", va="bottom")

    palette_b = {
        "ONSC": "#dd8452",
        "BigSolDB 2.2": "#4c72b0",
        "Novartis OOD": "#c44e52",
    }
    # Light background scatter for all other external datasets (SolProp + MixtureSolDB)
    other_smis = set()
    for s in ["SolProp Exp", "SolProp Exp-HighT", "MixtureSolDB pure", "MixtureSolDB binary"]:
        other_smis.update(source_mols[s].keys())
    other_xy = np.array([smi_to_xy[s] for s in other_smis])
    ax_b.scatter(
        other_xy[:, 0],
        other_xy[:, 1],
        s=8,
        alpha=0.25,
        color="#55a868",
        edgecolors="none",
        label="SolProp + MixtureSolDB",
        zorder=1,
    )

    for src, lw in [("ONSC", 1.3), ("BigSolDB 2.2", 1.6), ("Novartis OOD", 1.7)]:
        sub = df_umap[df_umap["source"] == src]
        sns.kdeplot(
            data=sub,
            x="UMAP d1",
            y="UMAP d2",
            levels=6,
            thresh=0.12,
            color=palette_b[src],
            linewidths=lw,
            ax=ax_b,
        )
        # Proxy line for clean legend
        ax_b.plot([], [], color=palette_b[src], lw=2.0, label=f"{src} (n={len(sub):,})")

    ax_b.set_xlabel(r"UMAP $d_1$")
    ax_b.set_ylabel(r"UMAP $d_2$")
    ax_b.legend(title="Source", frameon=True, loc="lower left", fontsize=9.5, title_fontsize=10)
    ax_b.text(-0.11, 1.04, "B", transform=ax_b.transAxes, fontsize=18, fontweight="bold", va="bottom")

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"dataset_mw_and_umap.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    # Also quantify nearest-neighbor Tanimoto / UMAP overlap stats between Novartis OOD and BigSolDB vs. ONSC
    # using binary ECFP4 Tanimoto similarity (matching Experiment 5 definition)
    from rdkit import DataStructs
    gen_bin = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_bs = [gen_bin.GetFingerprint(m) for m in source_mols["BigSolDB 2.2"].values()]
    fp_onsc = [gen_bin.GetFingerprint(m) for m in source_mols["ONSC"].values()]
    fp_nova = [gen_bin.GetFingerprint(m) for m in source_mols["Novartis OOD"].values()]

    nova_max_vs_bs = [max(DataStructs.BulkTanimotoSimilarity(f, fp_bs)) for f in fp_nova]
    nova_max_vs_onsc = [max(DataStructs.BulkTanimotoSimilarity(f, fp_onsc)) for f in fp_nova]
    return {
        "n_union_unique_solutes": len(smi_list),
        "novartis_max_ecfp4_vs_bigsoldb_median": float(np.median(nova_max_vs_bs)),
        "novartis_max_ecfp4_vs_bigsoldb_mean": float(np.mean(nova_max_vs_bs)),
        "novartis_max_ecfp4_vs_onsc_median": float(np.median(nova_max_vs_onsc)),
        "novartis_max_ecfp4_vs_onsc_mean": float(np.mean(nova_max_vs_onsc)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute MW, temperature-resolution stats, and Fig. 3-style UMAP.")
    parser.add_argument("--no-plot", action="store_true", help="Skip UMAP and figure generation")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    c0_table = build_solvent_molar_density_table(BIGSOLDB_CSV)
    bs_rows = extract_bigsoldb_rows(BIGSOLDB_CSV)
    sp_exp_raw = extract_solprop(VALIDATION_DIR / "SolProp_v1.2_exp.zip", "SolProp_v1.2/Data/CombiSolu-Exp.csv")
    sp_ht_raw = extract_solprop(VALIDATION_DIR / "SolProp_v1.2_exp.zip", "SolProp_v1.2/Data/CombiSolu-Exp-HighT.csv")
    ms_pure_raw, ms_mix_raw, _ = extract_mixturesoldb(VALIDATION_DIR / "MixtureSolDB.csv.zip", c0_table)
    onsc_raw, _ = extract_onsc(VALIDATION_DIR / "20150430SolubilitiesSum.xlsx")
    nova_rows = extract_novartis_rows()

    datasets = [
        ("BigSolDB 2.2", bs_rows, False),
        ("SolProp Exp", [(r[0], r[1], r[2], r[3]) for r in sp_exp_raw], False),
        ("SolProp Exp-HighT", [(r[0], r[1], r[2], r[3]) for r in sp_ht_raw], False),
        ("MixtureSolDB pure", [(r[0], r[1], r[2], r[3]) for r in ms_pure_raw], False),
        ("MixtureSolDB binary", [(r[0], r[1], r[2], r[3]) for r in ms_mix_raw], False),
        ("ONSC", [(r[0], r[1], r[2], r[3]) for r in onsc_raw], False),
        ("Novartis OOD", nova_rows, False),
    ]

    all_stats: list[dict] = []
    source_mols: dict[str, dict[str, Chem.Mol]] = {}

    for name, rows, strip_frac in datasets:
        st, mols = analyze_source(name, rows, strip_mix_frac=strip_frac)
        all_stats.append(st)
        source_mols[name] = mols

    # Also compute BigSolDB-disjoint (unseen) MW + temp stats for each external dataset
    bs_can_set = set(source_mols["BigSolDB 2.2"].keys())
    bs_parent_set = {parent_key(m) for m in source_mols["BigSolDB 2.2"].values()}

    unseen_stats: list[dict] = []
    for name, rows, strip_frac in datasets[1:]:
        filt = []
        cache_u: dict[str, bool] = {}
        for r in rows:
            u = r[0]
            if u not in cache_u:
                cu, mu = canon_smiles_and_mol(u)
                if cu is None or mu is None:
                    cache_u[u] = False
                else:
                    cache_u[u] = (cu not in bs_can_set) and (parent_key(mu) not in bs_parent_set)
            if cache_u[u]:
                filt.append(r)
        st_u, _ = analyze_source(f"{name} (unseen)", filt, strip_mix_frac=strip_frac)
        unseen_stats.append(st_u)

    # Print temperature-resolution table
    print("=" * 116)
    print("1. TEMPERATURE RESOLUTION PER (SOLUTE, SOLVENT) COMBINATION — FULL DATASETS")
    print("=" * 116)
    print(
        f"{'Source':22s} | {'N_obs':>8s} | {'Pairs':>7s} | {'>1 T (0.1K)':>18s} | "
        f"{'Span>=1K':>18s} | {'Obs multi-T':>11s} | {'Med T/pair':>10s} | {'Med span(K)':>11s}"
    )
    print("-" * 116)
    for st in all_stats:
        p1 = f"{st['n_pairs_gt1_temp_01k']:,} ({100*st['frac_pairs_gt1_temp_01k']:5.1f}%)"
        p2 = f"{st['n_pairs_span_ge1k']:,} ({100*st['frac_pairs_span_ge1k']:5.1f}%)"
        print(
            f"{st['source']:22s} | {st['n_obs']:8,d} | {st['n_solute_solvent_pairs']:7,d} | "
            f"{p1:>18s} | {p2:>18s} | {100*st['frac_obs_in_multi_temp_01k']:10.1f}% | "
            f"{st['median_temps_per_pair']:10.1f} | {st['median_span_k_multi']:11.1f}"
        )

    # Print MW table (full + unseen)
    print("\n" + "=" * 116)
    print("2. MOLECULAR WEIGHT DISTRIBUTION (UNIQUE SOLUTES, Da)")
    print("=" * 116)
    print(
        f"{'Source':28s} | {'Solutes':>7s} | {'Mean +/- SD':>15s} | {'Median [Q25, Q75]':>22s} | "
        f"{'Min-Max':>14s} | {'>=300 Da':>8s} | {'300-500':>8s} | {'>500 Da':>7s}"
    )
    print("-" * 116)
    for st in all_stats + unseen_stats:
        msd = f"{st['mw_mean']:5.1f} +/- {st['mw_std']:5.1f}"
        iqr = f"{st['mw_median']:5.1f} [{st['mw_q25']:5.1f}, {st['mw_q75']:5.1f}]"
        rng = f"{st['mw_min']:5.1f}-{st['mw_max']:6.1f}"
        print(
            f"{st['source']:28s} | {st['n_unique_solutes_rdkit']:7,d} | {msd:>15s} | "
            f"{iqr:>22s} | {rng:>14s} | {100*st['frac_mw_ge_300']:7.1f}% | "
            f"{100*st['frac_mw_300_500']:7.1f}% | {100*st['frac_mw_gt_500']:6.1f}%"
        )

    umap_meta = {}
    if not args.no_plot:
        print("\n" + "=" * 116)
        print("3. GENERATING FIG. 3-STYLE MW BOXPLOT + COUNT-ECFP4 UMAP KDE PLOT")
        print("=" * 116)
        umap_meta = make_figure_3_style(source_mols, out_dir)
        print(
            f"Novartis OOD Max-ECFP4 Tanimoto vs. BigSolDB 2.2: "
            f"median={umap_meta['novartis_max_ecfp4_vs_bigsoldb_median']:.3f}, "
            f"mean={umap_meta['novartis_max_ecfp4_vs_bigsoldb_mean']:.3f}"
        )
        print(
            f"Novartis OOD Max-ECFP4 Tanimoto vs. ONSC:         "
            f"median={umap_meta['novartis_max_ecfp4_vs_onsc_median']:.3f}, "
            f"mean={umap_meta['novartis_max_ecfp4_vs_onsc_mean']:.3f}"
        )
        print(f"Saved figures to {out_dir}/dataset_mw_and_umap.{{png,pdf,svg}}")

    summary = {
        "full_datasets": all_stats,
        "unseen_external_datasets": unseen_stats,
        "umap_overlap_summary": umap_meta,
    }
    json_path = out_dir / "dataset_stats.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON stats to {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
