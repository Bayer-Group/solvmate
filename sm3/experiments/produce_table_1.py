#!/usr/bin/env python3
"""Reproducibly computes every number in Table 1 directly from the raw datasets.

Reads verbatim from:
  - sm3/public_domain_data/BigSolDBv2.2.csv
  - validation/SolProp_v1.2_exp.zip
  - validation/MixtureSolDB.csv.zip
  - validation/20150430SolubilitiesSum.xlsx

Uses zero third-party Python packages (Python 3 stdlib only) plus the compiled
pure-Rust `solvmate` CLI (`sm3/target/release/solvmate`) for exact SMILES
canonicalization and hard leak-free solute exclusion against BigSolDB v2.2.

Usage (from repo root or sm3/):
  python3 sm3/experiments/produce_table_1.py
  python3 sm3/experiments/produce_table_1.py --latex
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# Reuse verbatim stdlib dataset extractors from run_external_validation.py
EXPERIMENTS_DIR = Path(__file__).resolve().parent
SM3_DIR = EXPERIMENTS_DIR.parent
sys.path.insert(0, str(EXPERIMENTS_DIR))

from run_external_validation import (  # noqa: E402
    build_solvent_molar_density_table,
    extract_mixturesoldb,
    extract_onsc,
    extract_solprop,
    write_tsv,
)


def ensure_cli() -> Path:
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


def inspect_bigsoldb(bigsoldb_csv: Path) -> dict:
    """Computes BigSolDB v2.2 valid observation count, unique solutes, and T range directly from CSV."""
    t_min, t_max = math.inf, -math.inf
    n_obs = 0
    solutes: set[str] = set()
    solvents: set[str] = set()
    with bigsoldb_csv.open("r", encoding="utf-8", errors="replace") as f:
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
                n_obs += 1
                solutes.add(solu)
                solvents.add(solv)
                if tk < t_min:
                    t_min = tk
                if tk > t_max:
                    t_max = tk

    return {
        "dataset": "BigSolDB 2.2",
        "n_obs": n_obs,
        "n_solutes": len(solutes),
        "n_excluded": None,
        "n_solvents": len(solvents),
        "t_min_all": t_min,
        "t_max_all": t_max,
        "t_min_unseen": t_min,
        "t_max_unseen": t_max,
        "use": "train/test",
    }


def inspect_external(
    cli: Path,
    model_path: Path,
    bigsoldb_csv: Path,
    label: str,
    use: str,
    rows: list[tuple[str, str, float, float, str, str, str]],
) -> dict:
    """Runs exact Rust hard solute exclusion and computes counts + both all-row and unseen T ranges."""
    t_all = [r[2] for r in rows if math.isfinite(r[2])]
    t_min_all, t_max_all = (min(t_all), max(t_all)) if t_all else (math.nan, math.nan)

    # Tag each row with its index in compound_name so we can also compute exact unseen-only T range
    tagged_rows = [
        (r[0], r[1], r[2], r[3], r[4], r[5], f"ROW_{i}")
        for i, r in enumerate(rows)
    ]

    with tempfile.TemporaryDirectory(prefix="sm3_table1_") as tmp:
        tmp_p = Path(tmp)
        ext_tsv = tmp_p / "ext.tsv"
        out_sol = tmp_p / "solutes.tsv"
        write_tsv(ext_tsv, tagged_rows)
        res = subprocess.run(
            [
                str(cli),
                "validate-ext",
                "--model", str(model_path),
                "--train-data", str(bigsoldb_csv),
                "--ext-data", str(ext_tsv),
                "--name", label,
                "--seed", "42",
                "--out-solutes", str(out_sol),
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        out = res.stdout

        m_filt = re.search(
            r"Solute filter:\s*(\d+)\s+input\s*->\s*(\d+)\s+excluded\s*\(([^)]*)\)\s*->\s*(\d+)\s+strictly unseen\s*\((\d+)\s+obs",
            out,
        )
        if not m_filt:
            raise RuntimeError(f"Could not parse `solvmate validate-ext` output for {label}:\n{out}")

        n_input = int(m_filt.group(1))
        n_excl = int(m_filt.group(2))
        excl_reasons = m_filt.group(3)
        n_unseen = int(m_filt.group(4))
        n_obs_unseen = int(m_filt.group(5))

        # Collect canonical SMILES of unseen solutes to measure unseen-only T range as well
        unseen_row_solu_smis = set()
        with out_sol.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                # `name` stores the first row tag seen for that canonical solute
                if r["name"].startswith("ROW_"):
                    idx = int(r["name"][4:])
                    unseen_row_solu_smis.add(rows[idx][0])
        t_unseen = [r[2] for r in rows if r[0] in unseen_row_solu_smis and math.isfinite(r[2])]
        t_min_unseen = min(t_unseen) if t_unseen else math.nan
        t_max_unseen = max(t_unseen) if t_unseen else math.nan

    return {
        "dataset": label,
        "n_obs": n_obs_unseen,
        "n_obs_raw": len(rows),
        "n_solutes": n_unseen,
        "n_excluded": n_excl,
        "n_input_solutes": n_input,
        "excl_reasons": excl_reasons,
        "t_min_all": t_min_all,
        "t_max_all": t_max_all,
        "t_min_unseen": t_min_unseen,
        "t_max_unseen": t_max_unseen,
        "use": use,
    }


def fmt_temp_range(r: dict, unseen_only: bool = False) -> str:
    if r["dataset"] == "ONSC":
        return "≈298"
    lo = r["t_min_unseen"] if unseen_only else r["t_min_all"]
    hi = r["t_max_unseen"] if unseen_only else r["t_max_all"]
    return f"{round(lo)}–{round(hi)}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproducibly generate Table 1 statistics from raw datasets.")
    parser.add_argument("--model", default="web/solvmate3.sm3", help="Trained .sm3 checkpoint (relative to sm3/)")
    parser.add_argument("--train-data", default="public_domain_data/BigSolDBv2.2.csv")
    parser.add_argument("--validation-dir", default="../validation")
    parser.add_argument("--latex", action="store_true", help="Also emit copy-pasteable LaTeX booktabs table")
    args = parser.parse_args()

    cli = ensure_cli()
    model_path = (SM3_DIR / args.model).resolve()
    bigsoldb_csv = (SM3_DIR / args.train_data).resolve()
    val_dir = (SM3_DIR / args.validation_dir).resolve()

    c0_table = build_solvent_molar_density_table(bigsoldb_csv)

    # Extract raw external datasets verbatim
    solprop_exp = extract_solprop(val_dir / "SolProp_v1.2_exp.zip", "SolProp_v1.2/Data/CombiSolu-Exp.csv")
    solprop_hight = extract_solprop(val_dir / "SolProp_v1.2_exp.zip", "SolProp_v1.2/Data/CombiSolu-Exp-HighT.csv")
    ms_pure, ms_mix, ms_stats = extract_mixturesoldb(val_dir / "MixtureSolDB.csv.zip", c0_table)
    onsc_rows, onsc_stats = extract_onsc(val_dir / "20150430SolubilitiesSum.xlsx")

    # Compute exact coverage for MixtureSolDB density conversion
    ms_kept = ms_stats.get("kept_pure", 0) + ms_stats.get("kept_mix", 0)
    ms_no_dens = ms_stats.get("skip_no_density", 0)
    ms_cov = 100.0 * ms_kept / max(ms_kept + ms_no_dens, 1)

    table_rows = [
        inspect_bigsoldb(bigsoldb_csv),
        inspect_external(cli, model_path, bigsoldb_csv, "SolProp Exp", "external", solprop_exp),
        inspect_external(cli, model_path, bigsoldb_csv, "SolProp Exp-HighT", "external", solprop_hight),
        inspect_external(cli, model_path, bigsoldb_csv, "MixtureSolDB pure", "external", ms_pure),
        inspect_external(cli, model_path, bigsoldb_csv, "MixtureSolDB binary", "zero-shot", ms_mix),
        inspect_external(cli, model_path, bigsoldb_csv, "ONSC", "external", onsc_rows),
    ]

    # Print formatted comparison table
    print("=" * 102)
    print("TABLE 1 — Recomputed Directly From Raw Datasets")
    print("=" * 102)
    hdr = f"{'dataset':22s} | {'N_obs':>10s} | {'N_solutes (excl)':>16s} | {'T/K (full)':>11s} | {'T/K (unseen)':>12s} | {'use':10s}"
    print(hdr)
    print("-" * len(hdr))
    for r in table_rows:
        sol_str = (
            f"{r['n_solutes']:,}"
            if r["n_excluded"] is None
            else f"{r['n_solutes']:,} ({r['n_excluded']:,})"
        )
        print(
            f"{r['dataset']:22s} | {r['n_obs']:10,d} | {sol_str:>16s} | "
            f"{fmt_temp_range(r, False):>11s} | {fmt_temp_range(r, True):>12s} | {r['use']:10s}"
        )

    print("\nAuxiliary preprocessing checks (for Methods text):")
    print(f"  BigSolDB v2.2 pure-solvent density table: {len(c0_table)} solvents")
    print(f"  MixtureSolDB density-matched row coverage: {ms_kept:,} / {ms_kept + ms_no_dens:,} = {ms_cov:.2f}%")
    print(
        f"  ONSC exclusions: DONOTUSE={onsc_stats.get('skip_donotuse', 0)}, "
        f"reacting={onsc_stats.get('skip_reacts', 0)}, "
        f"liquid_at_RT={onsc_stats.get('skip_liquid_solute', 0)}"
    )
    print("\nHard exclusion breakdown per external dataset:")
    for r in table_rows[1:]:
        print(f"  {r['dataset']:20s}: {r['n_input_solutes']:,} input -> {r['n_excluded']:,} excluded ({r['excl_reasons']})")

    if args.latex:
        print("\n% --- LaTeX Table 1 ---")
        print(r"\begin{tabular}{lrrcl}")
        print(r"\toprule")
        print(r"dataset & $N_{\mathrm{obs}}$ & $N_{\mathrm{solutes}}$ & $T$ / K & use \\")
        print(r"\midrule")
        for r in table_rows:
            sol_str = (
                f"{r['n_solutes']:,}"
                if r["n_excluded"] is None
                else f"{r['n_solutes']:,} ({r['n_excluded']:,})"
            )
            t_str = r"$\approx$298" if r["dataset"] == "ONSC" else fmt_temp_range(r, False).replace("–", "--")
            print(f"{r['dataset']} & {r['n_obs']:,} & {sol_str} & {t_str} & {r['use']} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
