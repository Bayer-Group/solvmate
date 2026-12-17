#!/usr/bin/env python3
"""Reproducible external hold-out validation runner for Solvmate 3.0.

Reads directly from the committed CC-licensed archives in `../../validation/`
(`SolProp_v1.2_exp.zip`, `MixtureSolDB.csv.zip`, `20150430SolubilitiesSum.xlsx`)
without modifying them, standardizes each dataset into unit-consistent
`LogS(mol/L)` TSVs in a temporary directory, and invokes `solvmate validate-ext`
(pure Rust) to perform:

  1. Hard leak-free solute removal against ALL of BigSolDB v2.2
     (canonical SMILES, stereo/salt-stripped parent connectivity key,
     PubChem CID, and CAS).
  2. ECFP4 (2048-bit Morgan r=2) Tanimoto similarity against the exact
     BigSolDB v2.2 training split (`seed=42`).
  3. Stratified evaluation across Tanimoto similarity bins
     `0.0-0.1, 0.1-0.2, ..., 0.9-1.0` (comparing max, top-5 mean, and global mean).

Zero third-party Python packages required (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import math
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


# Atomic weights for converting MixtureSolDB mass fractions -> mole fractions
ATOMIC_WEIGHTS = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45,
    "Br": 79.904, "I": 126.904,
}

# Standard ambient molar densities c0 = 1000 * rho / M (mol/L) for pure solvents
# derived directly from BigSolDBv2.2.csv's own (mole_fraction, mol/L, T) rows.
def build_solvent_molar_density_table(bigsoldb_csv: Path) -> dict[str, list[tuple[float, float]]]:
    """Extracts temperature-dependent pure-solvent molar density c0(T) [mol/L] from BigSolDB v2.2."""
    by_solv: dict[str, dict[float, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    with bigsoldb_csv.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            smi = row["SMILES_Solvent"].strip()
            if not smi or smi == "-":
                continue
            try:
                x = float(row["Solubility(mole_fraction)"])
                s = float(row["Solubility(mol/L)"])
                t = float(row["Temperature_K"])
            except (ValueError, KeyError):
                continue
            if 1e-12 < x < 0.98 and s > 0.0 and t > 0.0:
                c0 = s / (x / (1.0 - x))
                if 0.5 < c0 < 100.0:
                    by_solv[smi][round(t, 1)].append(c0)

    table: dict[str, list[tuple[float, float]]] = {}
    for smi, t_map in by_solv.items():
        pts = sorted((t, sorted(vals)[len(vals) // 2]) for t, vals in t_map.items())
        table[smi] = pts
    return table


def lookup_c0(table: dict[str, list[tuple[float, float]]], smi: str, temp_k: float) -> float | None:
    pts = table.get(smi)
    if not pts:
        return None
    if len(pts) == 1 or temp_k <= pts[0][0]:
        return pts[0][1]
    if temp_k >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        t0, c0 = pts[i]
        t1, c1 = pts[i + 1]
        if t0 <= temp_k <= t1:
            if t1 == t0:
                return c0
            w = (temp_k - t0) / (t1 - t0)
            return c0 + w * (c1 - c0)
    return pts[-1][1]


def approx_solvent_mw(smi: str) -> float | None:
    """Computes approximate molar mass of common organic solvents from SMILES (for mass->mole fraction)."""
    # Exact overrides for common solvents (including implicit H counts)
    known = {
        "O": 18.015, "CO": 32.042, "CCO": 46.069, "CCCO": 60.096, "CC(C)O": 60.096,
        "CCCCO": 74.123, "CC(C)CO": 74.123, "CCC(C)O": 74.123, "CC(C)(C)O": 74.123,
        "CCCCCO": 88.150, "CCCCCCO": 102.177, "CCCCCCCCO": 130.231,
        "CC(=O)C": 58.080, "CCC(=O)C": 72.107, "CC(C)CC(=O)C": 100.161,
        "CC#N": 41.053, "CS(=O)C": 78.134, "CN(C)C=O": 73.095, "CC(=O)N(C)C": 87.122,
        "CN1CCCC1=O": 99.133, "C1CCOC1": 72.107, "C1COCCO1": 88.106,
        "CCOC(=O)C": 88.106, "COC(=O)C": 74.079, "CCCOC(=O)C": 102.133,
        "CCCCOC(=O)C": 116.160, "CC(C)OC(=O)C": 102.133,
        "CC(=O)O": 60.052, "C(=O)O": 46.025,
        "ClCCl": 84.933, "ClC(Cl)Cl": 119.378, "ClC(Cl)(Cl)Cl": 153.823, "ClCCCl": 98.960,
        "c1ccccc1": 78.114, "Cc1ccccc1": 92.141, "Cc1ccccc1C": 106.167,
        "Cc1cccc(C)c1": 106.167, "Cc1ccc(C)cc1": 106.167, "Clc1ccccc1": 112.559,
        "CCCCC": 72.151, "CCCCCC": 86.178, "CCCCCCC": 100.205, "CCCCCCCC": 114.232,
        "C1CCCCC1": 84.162, "CCOCC": 74.123, "COC(C)(C)C": 88.150,
        "OCCO": 62.068, "OCC(O)CO": 92.094, "CC(O)CO": 76.095,
        "COCCO": 76.095, "CCOCCO": 90.122, "CCCCOCCO": 118.176,
        "c1ccncc1": 79.101, "CCN(CC)CC": 101.193, "O=C1OCCO1": 88.062,
        "CC1COC(=O)O1": 102.089, "COC(=O)OC": 90.078, "CCOC(=O)OCC": 118.132,
        "CC1=CC(=O)CC(C)(C)C1": 138.210, "C1CCC(=O)CC1": 98.145,
        "OCCOCCO": 106.121, "OCCOCCOCCO": 150.174, "OCc1ccccc1": 108.140,
        "CCC(=O)O": 74.079, "CCC#N": 55.080, "CCCC(=O)C": 86.134,
        "O=[N+]([O-])C": 61.040, "O=[N+]([O-])c1ccccc1": 123.111,
    }
    if smi in known:
        return known[smi]
    # Fallback heavy-atom estimate (plus rough H count for saturated C/N/O)
    tokens = re.findall(r"Cl|Br|Si|[BCNOPSFIbcnops]", smi)
    if not tokens:
        return None
    mw = 0.0
    for tok in tokens:
        el = tok[0].upper() + tok[1:]
        mw += ATOMIC_WEIGHTS.get(el, 12.0)
        if tok == "C":
            mw += 2.0 * 1.008
        elif tok == "c":
            mw += 1.008
    return mw


def write_tsv(path: Path, rows: list[tuple[str, str, float, float, str, str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("solute_smiles\tsolvent_components\ttemp_k\tlog_s\tpubchem_cid\tcas\tcompound_name\n")
        for r in rows:
            name = r[6].replace("\t", " ").replace("\n", " ").replace("\r", " ")
            f.write(f"{r[0]}\t{r[1]}\t{r[2]:.4f}\t{r[3]:.6f}\t{r[4]}\t{r[5]}\t{name}\n")


def extract_solprop(zip_path: Path, member: str) -> list[tuple[str, str, float, float, str, str, str]]:
    out = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(member) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
            for r in reader:
                solu = r.get("solute_smiles", "").strip()
                solv = r.get("solvent_smiles", "").strip()
                t_raw = r.get("temperature", "").strip()
                t_unit = r.get("temperature_units", "").strip().upper()
                ls_raw = r.get("experimental_logS [mol/L]", "").strip()
                name = r.get("solute_name", "").strip()
                if not solu or not solv or not t_raw or not ls_raw:
                    continue
                try:
                    t = float(t_raw)
                    ls = float(ls_raw)
                except ValueError:
                    continue
                if not (math.isfinite(t) and math.isfinite(ls)):
                    continue
                if t_unit == "C" or (t_unit == "" and t < 150.0):
                    t += 273.15
                if t <= 0.0:
                    continue
                out.append((solu, solv, t, ls, "", "", name))
    return out


def extract_mixturesoldb(
    zip_path: Path,
    c0_table: dict[str, list[tuple[float, float]]],
) -> tuple[
    list[tuple[str, str, float, float, str, str, str]],
    list[tuple[str, str, float, float, str, str, str]],
    dict[str, int],
]:
    pure_rows = []
    mix_rows = []
    stats = collections.Counter()

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("MixtureSolDB.csv") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
            for r in reader:
                solu = r["SMILES_Solute"].strip()
                s1 = r["SMILES_Solvent1"].strip()
                s2 = r["SMILES_Solvent2"].strip()
                cid = r["PubChem_CID"].strip()
                cas = r["CAS"].strip()
                name = r["Compound_Name"].strip()
                is_pure = r["IsPureSolventEndpoint"].strip().lower() == "true"
                ftype = r["Fraction_Type"].strip().lower()
                if not solu or solu == "-":
                    stats["skip_solu"] += 1
                    continue
                try:
                    t = float(r["Temperature_K"])
                    x = float(r["Solubility(mole_fraction)"])
                    f1_raw = float(r["Fraction_Solvent1"])
                    f2_raw = float(r["Fraction_Solvent2"])
                except ValueError:
                    stats["skip_parse"] += 1
                    continue
                if not (math.isfinite(t) and t > 0.0 and 0.0 < x < 0.99):
                    stats["skip_range"] += 1
                    continue

                if is_pure:
                    # Pick the active pure solvent component
                    active_smi = s1 if f1_raw >= f2_raw else s2
                    if not active_smi or active_smi == "-":
                        stats["skip_missing_solv"] += 1
                        continue
                    c0 = lookup_c0(c0_table, active_smi, t)
                    if c0 is None:
                        stats["skip_no_density"] += 1
                        continue
                    s_mol_l = (x / (1.0 - x)) * c0
                    if s_mol_l <= 0.0:
                        continue
                    pure_rows.append((solu, active_smi, t, math.log10(s_mol_l), cid, cas, name))
                    stats["kept_pure"] += 1
                else:
                    if not s1 or not s2 or s1 == "-" or s2 == "-" or f1_raw <= 0.0 or f2_raw <= 0.0:
                        stats["skip_missing_solv"] += 1
                        continue
                    c01 = lookup_c0(c0_table, s1, t)
                    c02 = lookup_c0(c0_table, s2, t)
                    if c01 is None or c02 is None:
                        stats["skip_no_density"] += 1
                        continue
                    if ftype == "mass":
                        mw1 = approx_solvent_mw(s1)
                        mw2 = approx_solvent_mw(s2)
                        if mw1 is None or mw2 is None:
                            stats["skip_no_mw"] += 1
                            continue
                        n1 = f1_raw / mw1
                        n2 = f2_raw / mw2
                        m1 = n1 / (n1 + n2)
                        m2 = n2 / (n1 + n2)
                    else:
                        tot = f1_raw + f2_raw
                        m1 = f1_raw / tot
                        m2 = f2_raw / tot
                    # Ideal-volume binary mixture molar density [mol solvent / L solvent]
                    v_mix = (m1 / c01) + (m2 / c02)
                    c0_mix = 1.0 / v_mix
                    s_mol_l = (x / (1.0 - x)) * c0_mix
                    if s_mol_l <= 0.0:
                        continue
                    solv_spec = f"{s1}={m1:.6f};{s2}={m2:.6f}"
                    mix_rows.append((solu, solv_spec, t, math.log10(s_mol_l), cid, cas, name))
                    stats["kept_mix"] += 1

    return pure_rows, mix_rows, dict(stats)


def extract_onsc(xlsx_path: Path) -> tuple[list[tuple[str, str, float, float, str, str, str]], dict[str, int]]:
    """Extracts clean solid-solute, non-reacting pure-solvent rows from ONSC Sheet1 (ambient 298.15 K)."""
    out = []
    stats = collections.Counter()

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        ss_xml = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        shared = [
            "".join(t.text or "" for t in si.findall(".//m:t", ns))
            for si in ss_xml.findall("m:si", ns)
        ]
        root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows_el = root.findall(".//m:sheetData/m:row", ns)

        def parse_row(row_el: ET.Element) -> dict[str, str]:
            vals: dict[str, str] = {}
            for c in row_el.findall("m:c", ns):
                ref = c.attrib.get("r", "")
                col = "".join(ch for ch in ref if ch.isalpha())
                t = c.attrib.get("t", "")
                v = c.find("m:v", ns)
                if v is None:
                    is_el = c.find("m:is", ns)
                    val = "".join(x.text or "" for x in is_el.findall(".//m:t", ns)) if is_el is not None else ""
                elif t == "s":
                    val = shared[int(v.text)]
                else:
                    val = v.text or ""
                vals[col] = val
            return vals

        for row_el in rows_el[1:]:
            r = parse_row(row_el)
            if "DONOTUSE" in " ".join(r.values()).upper():
                stats["skip_donotuse"] += 1
                continue
            if r.get("Z", "").strip().lower() == "y":
                stats["skip_reacts"] += 1
                continue
            if r.get("Y", "").strip().lower() == "y":
                stats["skip_liquid_solute"] += 1
                continue

            solu = r.get("E", "").strip()
            solv_smi = r.get("G", "").strip()
            solv_name = r.get("F", "").strip()
            conc_raw = r.get("H", "").strip()
            solu_name = r.get("D", "").strip()
            if not solu or not solv_smi or not conc_raw:
                stats["skip_missing"] += 1
                continue
            try:
                conc = float(conc_raw)
            except ValueError:
                stats["skip_parse"] += 1
                continue
            if not math.isfinite(conc) or conc <= 0.0:
                stats["skip_nonpos"] += 1
                continue

            # Handle dot-separated cosolvent SMILES (e.g., "ethanol/water(70:30)vol" -> "CCO.O")
            if "." in solv_smi:
                m = re.search(r"\((\d+(?:\.\d+)?):(\d+(?:\.\d+)?)\)", solv_name)
                parts = solv_smi.split(".")
                if m and len(parts) == 2:
                    a, b = float(m.group(1)), float(m.group(2))
                    if a > 0 and b > 0:
                        solv_spec = f"{parts[0]}={a/(a+b):.6f};{parts[1]}={b/(a+b):.6f}"
                        out.append((solu, solv_spec, 298.15, math.log10(conc), "", "", solu_name))
                        stats["kept_mix"] += 1
                        continue
                stats["skip_ambiguous_mix"] += 1
                continue

            out.append((solu, solv_smi, 298.15, math.log10(conc), "", "", solu_name))
            stats["kept_pure"] += 1

    return out, dict(stats)


def run_cli(
    cli_bin: Path,
    model_path: Path,
    train_data: Path,
    ext_tsv: Path,
    name: str,
    seed: int,
    out_bins: Path | None = None,
    out_solutes: Path | None = None,
) -> str:
    cmd = [
        str(cli_bin),
        "validate-ext",
        "--model", str(model_path),
        "--train-data", str(train_data),
        "--ext-data", str(ext_tsv),
        "--name", name,
        "--seed", str(seed),
    ]
    if out_bins is not None:
        cmd.extend(["--out-bins", str(out_bins)])
    if out_solutes is not None:
        cmd.extend(["--out-solutes", str(out_solutes)])
    res = subprocess.run(cmd, check=True, text=True, capture_output=True)
    return res.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Solvmate 3.0 external hold-out validation.")
    parser.add_argument("--model", default="web/solvmate3.sm3", help="Trained .sm3 checkpoint (relative to sm3/)")
    parser.add_argument("--train-data", default="public_domain_data/BigSolDBv2.2.csv")
    parser.add_argument("--validation-dir", default="../validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="", help="Optional directory to save per-solute TSVs and bin CSVs")
    args = parser.parse_args()

    sm3_dir = Path(__file__).resolve().parents[1]
    model_path = (sm3_dir / args.model).resolve()
    train_data = (sm3_dir / args.train_data).resolve()
    val_dir = (sm3_dir / args.validation_dir).resolve()
    cli_bin = sm3_dir / "target" / "release" / "solvmate"

    if not cli_bin.exists():
        print("Building release solvmate-cli...", file=sys.stderr)
        env = os.environ.copy()
        cargo_bin = str(Path.home() / ".cargo" / "bin")
        env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
        subprocess.run(
            ["cargo", "build", "--offline", "--release", "-p", "solvmate-cli"],
            cwd=str(sm3_dir),
            env=env,
            check=True,
        )

    c0_table = build_solvent_molar_density_table(train_data)
    print(f"Built BigSolDB v2.2 pure-solvent molar density table ({len(c0_table)} solvents).\n")

    solprop_exp = extract_solprop(val_dir / "SolProp_v1.2_exp.zip", "SolProp_v1.2/Data/CombiSolu-Exp.csv")
    solprop_hight = extract_solprop(val_dir / "SolProp_v1.2_exp.zip", "SolProp_v1.2/Data/CombiSolu-Exp-HighT.csv")
    ms_pure, ms_mix, ms_stats = extract_mixturesoldb(val_dir / "MixtureSolDB.csv.zip", c0_table)
    onsc_rows, onsc_stats = extract_onsc(val_dir / "20150430SolubilitiesSum.xlsx")

    print("Extraction summary:")
    print(f"  SolProp CombiSolu-Exp:       {len(solprop_exp)} rows")
    print(f"  SolProp CombiSolu-Exp-HighT: {len(solprop_hight)} rows")
    print(f"  MixtureSolDB:                {ms_stats}")
    print(f"  ONSC (solid, non-reacting):  {onsc_stats}\n")

    datasets = [
        ("SolProp_CombiSolu-Exp", solprop_exp),
        ("SolProp_CombiSolu-Exp-HighT", solprop_hight),
        ("MixtureSolDB_PureEndpoints", ms_pure),
        ("MixtureSolDB_BinaryMixtures", ms_mix),
        ("ONSC_Solid_Ambient", onsc_rows),
        ("Pooled_All_External_Pure", solprop_exp + solprop_hight + ms_pure + [r for r in onsc_rows if ";" not in r[1]]),
        ("Pooled_All_External", solprop_exp + solprop_hight + ms_pure + ms_mix + onsc_rows),
    ]

    out_dir = Path(args.out_dir).resolve() if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sm3_ext_val_") as tmp:
        tmp_path = Path(tmp)
        for name, rows in datasets:
            tsv_path = tmp_path / f"{name}.tsv"
            write_tsv(tsv_path, rows)
            out_bins = (out_dir / f"{name}_bins.csv") if out_dir else None
            out_sols = (out_dir / f"{name}_solutes.tsv") if out_dir else None
            output = run_cli(cli_bin, model_path, train_data, tsv_path, name, args.seed, out_bins, out_sols)
            print(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
