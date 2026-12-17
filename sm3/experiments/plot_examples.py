#!/usr/bin/env python3
"""Example-output figure: solvent ranking and temperature curves for acetylsalicylic acid.

End-to-end from the raw data in the repository: trains the released Solvmate 3.0
configuration (seed 42) on BigSolDB v2.2 in a temporary directory, runs `solvmate rank`
and `solvmate t-curve` for aspirin, and overlays the experimental BigSolDB v2.2 points:

  A  predicted log10 S at 25 degC per solvent (labels: mg/mL)
  B  predicted log10 S(T) curves (lines) with BigSolDB v2.2 measurements (circles)

Usage (from repo root; needs matplotlib, seaborn, pandas; ~40 s):
  python sm3/experiments/plot_examples.py

Writes only external_validation/fig_aspirin_example.pdf.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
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
OUT_PDF = EXPERIMENTS_DIR / "external_validation" / "fig_aspirin_example.pdf"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
RANK_SOLVENTS = "n-Heptane,Toluene,THF,Acetone,Ethyl acetate,Ethanol,EtOH / Water 1:1,Water,DMSO,DMF"
CURVES = {"ethanol": "#4c72b0", "acetone": "#55a868", "ethyl acetate": "#dd8452",
          "toluene": "#c44e52", "water": "#8172b3"}  # BigSolDB solvent names


def predict() -> tuple[pd.DataFrame, pd.DataFrame]:
    cli = SM3_DIR / "target" / "release" / "solvmate"
    if not cli.exists():
        env = dict(os.environ, PATH=str(Path.home() / ".cargo" / "bin") + os.pathsep + os.environ["PATH"])
        subprocess.run(["cargo", "build", "--offline", "--release", "-p", "solvmate-cli"],
                       cwd=SM3_DIR, env=env, check=True)
    run = lambda *a: subprocess.run([str(cli), *a], check=True, capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory(prefix="sm3_examples_") as tmp:
        model = str(Path(tmp) / "sm3.sm3")
        run("train", "--data", str(BIGSOLDB_CSV), "--out", model, "--epochs", "60", "--hidden", "96",
            "--layers", "3", "--temp-head", "vanthoff", "--seed", "42", "--eval-every", "10")
        ranking = run("rank", "--model", model, "--solute", ASPIRIN, "--solvents", RANK_SOLVENTS)
        curves = run("t-curve", "--model", model, "--solute", ASPIRIN, "--solvents", ",".join(CURVES),
                     "--start", "-10", "--end", "70", "--step", "5")
    rows = [m.groups() for m in re.finditer(
        r"^\s*\d+\s+(.+?)\s+[-\d.]+\s+([-\d.]+)\s+([-\d.]+)\s+[-\d.]+\s*$", ranking, re.M)]
    rank = pd.DataFrame(rows, columns=["solvent", "log_s", "mg_ml"]).astype({"log_s": float, "mg_ml": float})
    return rank, pd.read_csv(io.StringIO(curves))


def draw(rank: pd.DataFrame, curves: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    y = range(len(rank))[::-1]
    ax_a.barh(y, rank.log_s + 3, left=-3, color="#4c72b0", height=0.65)
    for yi, (ls, mg) in zip(y, zip(rank.log_s, rank.mg_ml)):
        ax_a.text(ls + 0.05, yi, f"{mg:.0f} mg/mL" if mg >= 1 else f"{mg:.1f} mg/mL", va="center", fontsize=8.5)
    ax_a.set(yticks=list(y), yticklabels=rank.solvent, xlim=(-3, 1.4),
             xlabel=r"predicted $\log_{10} S$ / mol L$^{-1}$ (25 °C)")
    exp = pd.read_csv(BIGSOLDB_CSV, usecols=["SMILES_Solute", "Solvent", "Temperature_K", "LogS(mol/L)"])
    exp = exp[(exp.SMILES_Solute == ASPIRIN) & exp.Solvent.isin(CURVES)]
    for solvent, color in CURVES.items():
        c = curves[curves.Solvent == solvent]
        ax_b.plot(c.Temp_C, c.LogS_mol_L, color=color, lw=1.6, label=solvent)
        e = exp[exp.Solvent == solvent]
        ax_b.scatter(e.Temperature_K - 273.15, e["LogS(mol/L)"], s=18, facecolors="none", edgecolors=color)
    ax_b.set(xlim=(-10, 70), ylim=(-2.5, 1), xlabel="temperature / °C", ylabel=r"$\log_{10} S$ / mol L$^{-1}$")
    ax_b.legend(loc="upper left", fontsize=8.5, frameon=False)
    for ax, letter in [(ax_a, "A"), (ax_b, "B")]:
        ax.text(-0.12 if ax is ax_b else -0.25, 1.02, letter, transform=ax.transAxes, fontsize=15, fontweight="bold")
    plt.tight_layout()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")


if __name__ == "__main__":
    rank, curves = predict()
    print(rank.to_string(index=False))
    draw(rank, curves)
    print(f"wrote {OUT_PDF}")
