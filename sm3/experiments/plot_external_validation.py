#!/usr/bin/env python3
"""External-validation comparison figure: Solvmate 3.0 vs. Chemprop v2 vs. Solvmate 1.0.

Three-panel, full-width figure (PNG + SVG + PDF) for the manuscript section
"Generalization to external, unseen solutes":

  A  cross-solvent Spearman rho (~25 degC) per benchmark
  B  absolute log10 S MAE (mol/L) per benchmark
  C  within-solvent Delta-T MAE (temperature-slope error) per benchmark

Inputs (all already in the repository):

  chemprop_vs_sm3/results/summary.json  <- run_chemprop_vs_sm3.py (3 seeds, SM3 + Chemprop)
  sm1_vs_sm3/results/summary.json       <- run_sm1_vs_sm3.py      (3 seeds, SM1 xTB on Novartis OOD)
  raw BigSolDB v2.2 + MixtureSolDB       -> zero-shot binary mixtures (not covered by the runners,
                                           as Chemprop cannot represent mixtures): SM3 is trained
                                           for each seed and validated in a temporary directory

Plotted means/standard deviations are computed from the per-seed records (and checked
against the aggregates the runners report). Significance stars (panel A) are the paired
per-solute Wilcoxon tests (SM3 vs. Chemprop) stored by the runner.

Usage (from repo root; needs matplotlib, seaborn, numpy, pandas; ~2 min for the 3 SM3 trainings):
  python sm3/experiments/plot_external_validation.py

Writes only external_validation/fig_external_validation.pdf.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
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

EXPERIMENTS_DIR = Path(__file__).resolve().parent
CHEMPROP_SUMMARY = EXPERIMENTS_DIR / "chemprop_vs_sm3" / "results" / "summary.json"
SM1_SUMMARY = EXPERIMENTS_DIR / "sm1_vs_sm3" / "results" / "summary.json"
OUT_DIR = EXPERIMENTS_DIR / "external_validation"
SM3_DIR = EXPERIMENTS_DIR.parent
BIGSOLDB_CSV = SM3_DIR / "public_domain_data" / "BigSolDBv2.2.csv"
MIXTURESOLDB_ZIP = SM3_DIR.parent / "validation" / "MixtureSolDB.csv.zip"
SEEDS = (42, 43, 44)
BINARY = "MixtureSolDB_BinaryMixtures"

# Benchmarks, top to bottom: (key in summary.json, display label)
BENCHMARKS = [
    ("bigsoldb_test", "BigSolDB 2.2 test\n(in-domain)"),
    ("SolProp_CombiSolu-Exp", "SolProp Exp"),
    ("SolProp_CombiSolu-Exp-HighT", "SolProp Exp-HighT\n(273–593 K)"),
    ("MixtureSolDB_PureEndpoints", "MixtureSolDB pure"),
    (BINARY, "MixtureSolDB binary\n(zero-shot)"),
    ("ONSC_Solid_Ambient_Pure", "ONSC"),
    ("Novartis_OOD", "Novartis OOD"),
    ("Pooled_All_External_Pure", "Pooled external\n(pure)"),
]
MODELS = ["Solvmate 3.0", "Chemprop v2", "Solvmate 1.0 (xTB)"]
COLORS = {"Solvmate 3.0": "#4c72b0", "Chemprop v2": "#8c8c8c", "Solvmate 1.0 (xTB)": "#c8c8c8"}
METRICS = [  # (key, axis label, x-limits)
    ("cs_rho", r"cross-solvent Spearman's $\rho$ (≈25 °C)", (0.0, 1.0)),
    ("abs_mae", r"absolute $\log_{10} S$ MAE", (0.0, 1.9)),
    ("temp_delta_mae", r"within-solvent $\Delta T$ MAE ($\log_{10} S$)", (0.0, 1.0)),
]
MIN_CS25_FOR_RANKING = 3  # benchmarks with fewer cross-solvent ranked solutes are not plotted in A


def mean_std(values: list[float]) -> tuple[float, float]:
    v = np.array([x for x in values if x is not None and not math.isnan(x)], dtype=float)
    if len(v) == 0:
        return math.nan, math.nan
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def sm3_binary_mixtures(seed: int, tmp: Path) -> dict:
    """Train SM3 (released settings) for `seed` and validate it zero-shot on MixtureSolDB binary mixtures."""
    sys.path.insert(0, str(EXPERIMENTS_DIR))
    from run_external_validation import build_solvent_molar_density_table, extract_mixturesoldb, write_tsv

    cli = SM3_DIR / "target" / "release" / "solvmate"
    if not cli.exists():
        env = dict(os.environ, PATH=str(Path.home() / ".cargo" / "bin") + os.pathsep + os.environ["PATH"])
        subprocess.run(["cargo", "build", "--offline", "--release", "-p", "solvmate-cli"],
                       cwd=SM3_DIR, env=env, check=True)
    model, ext = tmp / f"sm3_seed{seed}.sm3", tmp / "binary_mixtures.tsv"
    if not ext.exists():
        _, mixtures, _ = extract_mixturesoldb(MIXTURESOLDB_ZIP, build_solvent_molar_density_table(BIGSOLDB_CSV))
        write_tsv(ext, mixtures)
    subprocess.run([str(cli), "train", "--data", str(BIGSOLDB_CSV), "--out", str(model), "--epochs", "60",
                    "--hidden", "96", "--layers", "3", "--temp-head", "vanthoff", "--seed", str(seed), "--eval-every", "10"],
                   check=True, capture_output=True)
    out = subprocess.run([str(cli), "validate-ext", "--model", str(model), "--train-data", str(BIGSOLDB_CSV),
                          "--ext-data", str(ext), "--name", BINARY, "--seed", str(seed)],
                         check=True, capture_output=True, text=True).stdout
    num = lambda pat: float(re.search(pat, out).group(1))
    return dict(
        cs_rho=num(r"Cross-Solvent\(25C\) rho=([-\d.]+)"),
        abs_mae=num(r"Abs MAE=([-\d.]+)"),
        temp_delta_mae=num(r"dT_MAE=([-\d.]+)"),
        n_cs25=int(num(r"(\d+) cs_25C")),
    )


def collect(cp: dict, sm1: dict) -> pd.DataFrame:
    """One row per (benchmark, model, metric): mean, std, n, p (paired Wilcoxon vs. Chemprop)."""
    rows = []
    for key, label in BENCHMARKS:
        if key == BINARY:  # SM3 only: a two-component Chemprop model cannot represent mixtures
            with tempfile.TemporaryDirectory(prefix="sm3_binary_") as tmp:
                per_seed = [sm3_binary_mixtures(s, Path(tmp)) for s in SEEDS]
            for metric, _, _ in METRICS:
                m, s = mean_std([r[metric] for r in per_seed])
                rows.append(dict(benchmark=key, label=label, model="Solvmate 3.0", metric=metric,
                                 mean=m, std=s, n_cs25=per_seed[0]["n_cs25"], p=math.nan))
            continue
        block = cp["bigsoldb_test"] if key == "bigsoldb_test" else cp["external_benchmarks"][key]
        tests = block.get("paired_tests", {})
        for model, seeds_key, agg_key in [
            ("Solvmate 3.0", "sm3_seeds", "sm3_mean_std"),
            ("Chemprop v2", "chemprop_seeds", "chemprop_mean_std"),
        ]:
            for metric, _, _ in METRICS:
                if key == "Novartis_OOD" and metric != "cs_rho":
                    # ordinal solubility classes (1-4): absolute and temperature errors are undefined
                    m, s = math.nan, math.nan
                    rows.append(dict(benchmark=key, label=label, model=model, metric=metric, mean=m,
                                     std=s, n_cs25=block["n_cs25"], p=math.nan))
                    continue
                m, s = mean_std([seed.get(metric, math.nan) for seed in block[seeds_key]])
                reported = block[agg_key][metric]["mean"]
                if not (math.isnan(m) or reported is None or math.isnan(reported)):
                    assert abs(m - reported) < 5e-3, (key, model, metric, m, reported)
                test = tests.get(metric if metric != "cs_rho" else "cs_rho", {})
                rows.append(dict(
                    benchmark=key, label=label, model=model, metric=metric, mean=m, std=s,
                    n_cs25=block.get("n_cs25", block["sm3_seeds"][0].get("n_ranked")),
                    p=test.get("wilcoxon_p", math.nan) if model == "Solvmate 3.0" else math.nan,
                ))
    # Solvmate 1.0 (xTB pairwise ExtraTrees, the configuration of the 1.0 paper) on Novartis OOD only
    sm1_model = sm1["tier1a_tier2_novartis"]["models"]["SM1_xTB_ET100"]
    m, s = mean_std([seed["mean_rho"] for seed in sm1_model["seed_summaries"]])
    assert abs(m - sm1_model["mean_rho"]) < 5e-3
    rows.append(dict(benchmark="Novartis_OOD", label=dict(BENCHMARKS)["Novartis_OOD"],
                     model="Solvmate 1.0 (xTB)", metric="cs_rho", mean=m, std=s,
                     n_cs25=sm1_model["seed_summaries"][0]["n_solutes"], p=math.nan))
    return pd.DataFrame(rows)


def stars(p: float) -> str:
    if math.isnan(p):
        return ""
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 5e-2 else "n.s."


def draw(df: pd.DataFrame, out_dir: Path) -> None:
    sns.set_theme(style="darkgrid", context="paper", font_scale=1.1)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 6.0), sharey=True)
    y_base = np.arange(len(BENCHMARKS))[::-1].astype(float)
    bar_h = 0.26
    offsets = {"Solvmate 3.0": bar_h, "Chemprop v2": 0.0, "Solvmate 1.0 (xTB)": -bar_h}  # legend order, top to bottom

    for ax, (metric, xlabel, xlim), letter in zip(axes, METRICS, "ABC"):
        sub = df[df.metric == metric]
        for (key, _), y in zip(BENCHMARKS, y_base):
            here = sub[sub.benchmark == key]
            plotted = here.dropna(subset=["mean"])
            note = None
            if metric == "cs_rho" and here.n_cs25.iloc[0] < MIN_CS25_FOR_RANKING:
                plotted, note = plotted.iloc[0:0], f"n = {int(here.n_cs25.iloc[0])} solute"
            elif plotted.empty:
                note = "ordinal labels" if key == "Novartis_OOD" else "single temperature"
            if note:
                ax.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]), y, note, va="center",
                        fontsize=8.5, color="#555555", style="italic")
                continue
            if key == BINARY:
                ax.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]), y + offsets["Chemprop v2"],
                        "Chemprop: no mixtures", va="center", fontsize=8, color="#555555", style="italic")
            for _, r in plotted.iterrows():
                yy = y + offsets[r.model]
                ax.barh(yy, r["mean"], height=bar_h * 0.92, color=COLORS[r.model],
                        xerr=r["std"] if r["std"] > 0 else None, ecolor="#333333",
                        error_kw=dict(lw=0.9, capsize=2), zorder=3)
                # Stars only for ranking: every significant cs_rho difference favours SM3, whereas the
                # direction of the paired abs-MAE differences varies between benchmarks (see text).
                if r.model == "Solvmate 3.0" and metric == "cs_rho":
                    s = stars(r.p)
                    if s:
                        ax.text(r["mean"] + (r["std"] or 0) + 0.015 * (xlim[1] - xlim[0]), yy, s,
                                va="center", fontsize=8, color="#222222")
            if metric == "cs_rho" and key != "bigsoldb_test":  # cs25 count not stored for the test split
                ax.text(xlim[1] * 0.985, y + offsets["Chemprop v2"], f"n={int(here.n_cs25.iloc[0])}",
                        va="center", ha="right", fontsize=7.5, color="#555555")
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.text(-0.02 if letter != "A" else -0.42, 1.02, letter, transform=ax.transAxes,
                fontsize=16, fontweight="bold", va="bottom")
    axes[0].set_yticks(y_base, [lbl for _, lbl in BENCHMARKS])
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in MODELS]
    fig.legend(handles, MODELS, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.55, -0.01), fontsize=10)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_external_validation.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    cp = json.loads(CHEMPROP_SUMMARY.read_text())
    sm1 = json.loads(SM1_SUMMARY.read_text())
    df = collect(cp, sm1)
    out_dir = Path(args.out_dir)
    draw(df, out_dir)
    show = df.pivot_table(index=["benchmark", "model"], columns="metric", values="mean").round(3)
    print(show.to_string())
    print(f"\nwrote {out_dir}/fig_external_validation.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
