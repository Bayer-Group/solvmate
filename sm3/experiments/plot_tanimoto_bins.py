#!/usr/bin/env python3
"""Applicability-domain figure: SM3 performance vs. max ECFP4 Tanimoto similarity to training.

End-to-end from the raw data in the repository (BigSolDB v2.2 + validation/): trains the
released Solvmate 3.0 configuration (seeds 42, 43, 44) and runs `solvmate validate-ext` on the pooled
external hold-out set (SolProp, MixtureSolDB pure + binary, ONSC) in a temporary directory,
then plots the per-bin metrics (Experiment 5) as mean ± SD over the seeds:

  A  all-condition and cross-solvent Spearman rho per bin (numbers: unseen solutes per bin)
  B  absolute log10 S MAE per bin

Usage (from repo root; needs matplotlib, seaborn, pandas; ~2 min):
  python sm3/experiments/plot_tanimoto_bins.py

Writes only external_validation/fig_tanimoto_bins.pdf.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

EXPERIMENTS_DIR = Path(__file__).resolve().parent
SM3_DIR = EXPERIMENTS_DIR.parent
BIGSOLDB_CSV = SM3_DIR / "public_domain_data" / "BigSolDBv2.2.csv"
VALIDATION_DIR = SM3_DIR.parent / "validation"
OUT_PDF = EXPERIMENTS_DIR / "external_validation" / "fig_tanimoto_bins.pdf"
SEEDS = (42, 43, 44)
BLUE, GREEN, GRAY = "#4c72b0", "#55a868", "#8c8c8c"

sys.path.insert(0, str(EXPERIMENTS_DIR))
from run_external_validation import (  # noqa: E402
    build_solvent_molar_density_table, extract_mixturesoldb, extract_onsc, extract_solprop, write_tsv,
)


def tanimoto_bins(tmp: Path) -> pd.DataFrame:
    cli = SM3_DIR / "target" / "release" / "solvmate"
    if not cli.exists():
        env = dict(os.environ, PATH=str(Path.home() / ".cargo" / "bin") + os.pathsep + os.environ["PATH"])
        subprocess.run(["cargo", "build", "--offline", "--release", "-p", "solvmate-cli"],
                       cwd=SM3_DIR, env=env, check=True)
    zip_sp = VALIDATION_DIR / "SolProp_v1.2_exp.zip"
    ms_pure, ms_mix, _ = extract_mixturesoldb(VALIDATION_DIR / "MixtureSolDB.csv.zip",
                                              build_solvent_molar_density_table(BIGSOLDB_CSV))
    pooled = (extract_solprop(zip_sp, "SolProp_v1.2/Data/CombiSolu-Exp.csv")
              + extract_solprop(zip_sp, "SolProp_v1.2/Data/CombiSolu-Exp-HighT.csv")
              + ms_pure + ms_mix + extract_onsc(VALIDATION_DIR / "20150430SolubilitiesSum.xlsx")[0])
    write_tsv(tmp / "pooled.tsv", pooled)
    per_seed = []
    for seed in SEEDS:  # Tanimoto bins are relative to each seed's training split
        subprocess.run([str(cli), "train", "--data", str(BIGSOLDB_CSV), "--out", str(tmp / "sm3.sm3"),
                        "--epochs", "60", "--hidden", "96", "--layers", "3", "--temp-head", "vanthoff", "--eval-every", "10",
                        "--seed", str(seed)], check=True, capture_output=True)
        subprocess.run([str(cli), "validate-ext", "--model", str(tmp / "sm3.sm3"), "--train-data", str(BIGSOLDB_CSV),
                        "--ext-data", str(tmp / "pooled.tsv"), "--name", "Pooled_All_External",
                        "--seed", str(seed), "--out-bins", str(tmp / "bins.csv")], check=True, capture_output=True)
        b = pd.read_csv(tmp / "bins.csv")
        b = b[b.sim_agg == "max"].reset_index(drop=True)
        b.loc[b.num_ranked == 0, "all_cond_rho"] = float("nan")  # CLI reports 0 for empty bins
        b.loc[b.num_cs == 0, "cs_rho"] = float("nan")
        per_seed.append(b)
    agg = pd.concat(per_seed).groupby(["low", "high"], as_index=False)
    cols = ["num_solutes", "all_cond_rho", "cs_rho", "abs_mae"]
    return agg[cols].mean().join(agg[cols[1:]].std(ddof=1)[cols[1:]].add_suffix("_sd"))


def draw(b: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.5, 3.4))
    x = (b.low + b.high) / 2
    for ax, series, ylabel, ylim in [
        (ax_a, [("all_cond_rho", BLUE, "all-condition ρ"), ("cs_rho", GREEN, "cross-solvent ρ")],
         "Spearman's ρ", (0, 1.08)),
        (ax_b, [("abs_mae", GRAY, None)], r"absolute $\log_{10} S$ MAE", (0, 2.4)),
    ]:
        ax.axvspan(0.2, 0.8, color="#eef3fa", zorder=0)  # recommended applicability domain
        for i, (col, color, label) in enumerate(series):
            ok = b[col].notna()
            xs, ys, sd = x[ok].to_numpy(), b[col][ok].to_numpy(), b[col + "_sd"][ok].to_numpy()
            xs = xs + 0.008 * (i - (len(series) - 1) / 2)  # keep overlapping error bars apart
            ax.errorbar(xs, ys, yerr=sd, fmt="none", ecolor=color, elinewidth=1.0, capsize=2.5, zorder=2)
            ax.plot(xs[:-1], ys[:-1], "-o", color=color, ms=5, lw=1.6, label=label, zorder=3)
            ax.plot(xs[-2:], ys[-2:], "--", color=color, lw=1.6, zorder=2)  # 0.9-1.0 bin: ECFP4 artifact
            ax.plot(xs[-1], ys[-1], "o", mfc="white", mec=color, mew=1.4, ms=5, zorder=3)
        ax.set(xlim=(0, 1), ylim=ylim, ylabel=ylabel, xlabel="max ECFP4 Tanimoto similarity to training solutes")
    for xi, n in zip(x, b.num_solutes):
        ax_a.text(xi, 1.035, f"{n:,.0f}", ha="center", fontsize=8, color="#555555")
    ax_a.legend(loc="lower center", ncol=2, frameon=False, fontsize=9)
    for ax, letter in [(ax_a, "A"), (ax_b, "B")]:
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=15, fontweight="bold")
    plt.tight_layout()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="sm3_tanimoto_") as tmp:
        bins = tanimoto_bins(Path(tmp))
    print(bins.round(3).to_string(index=False))
    draw(bins)
    print(f"wrote {OUT_PDF}")
