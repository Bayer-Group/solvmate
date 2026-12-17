#!/usr/bin/env python3
"""Re-scores the Solvmate 3.0 side of the Chemprop comparison for a given temperature head.

`run_chemprop_vs_sm3.py` trains and evaluates both models, which needs the Chemprop/PyTorch
environment and about 40 minutes of Chemprop training per seed. When only the Solvmate 3.0
configuration changes (here: the temperature head of the released model), the Chemprop results
stored in `results/` stay valid. This script

  1. trains Solvmate 3.0 for seeds 42, 43, 44 with the released protocol and the given head,
  2. evaluates it exactly as the runner does (`solvmate eval` / `solvmate validate-ext`),
  3. recomputes the paired per-solute tests against the stored Chemprop per-solute values
     (`results/chemprop_vs_sm3_public_domain_per_solute.tsv`, 3-seed means per solute) with
     the runner's statistics (5,000-sample paired bootstrap, two-sided Wilcoxon),
  4. writes `results/summary.json` and the per-solute TSV with the Chemprop entries unchanged.

The paired tests compare at the precision of the stored Chemprop values (4 decimals); `--check` re-scores
into a temporary file instead, which with `--temp-head apelblat` reproduces the stored statistics.
`results/chemprop_vs_sm3_table.tex` is not rewritten (that needs the Chemprop environment:
`run_chemprop_vs_sm3.py --tex-only`).

Usage (from repo root; stdlib + numpy + scipy; ~4 min):
  python sm3/experiments/chemprop_vs_sm3/rescore_sm3.py --temp-head vanthoff
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
EXPERIMENTS_DIR = HERE.parent
SM3_DIR = EXPERIMENTS_DIR.parent
REPO_ROOT = SM3_DIR.parent
CKPT_DIR = HERE / ".cache" / "checkpoints"
RESULTS_DIR = HERE / "results"
BIGSOLDB_CSV = SM3_DIR / "public_domain_data" / "BigSolDBv2.2.csv"
VALIDATION_DIR = REPO_ROOT / "validation"
CLI = SM3_DIR / "target" / "release" / "solvmate"
N_PARAMS = {"vanthoff": 198_629, "apelblat": 198_726}
DEFAULT_TEMP_K = 298.15

sys.path.insert(0, str(EXPERIMENTS_DIR))
from run_external_validation import (  # noqa: E402
    build_solvent_molar_density_table,
    extract_mixturesoldb,
    extract_onsc,
    extract_solprop,
    write_tsv,
)


# --- identical to run_chemprop_vs_sm3.py -------------------------------------------------

def extract_novartis_public_domain() -> list[tuple[str, str, float, float, str, str, str]]:
    legacy_db = EXPERIMENTS_DIR / "sm1_vs_sm3" / ".cache" / "sm1_legacy" / "data" / "training_data__public_domain.db"
    if not legacy_db.exists():
        tmp_dir = HERE / ".cache" / "sm1_db"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(f"git archive 990a7c5 data/training_data__public_domain.db | tar -x -C {tmp_dir}",
                       shell=True, cwd=str(REPO_ROOT), check=True)
        legacy_db = tmp_dir / "data" / "training_data__public_domain.db"
    con = sqlite3.connect(legacy_db)
    nova_rows = con.execute(
        'SELECT "solute SMILES", "solvent SMILES", conc FROM training_data WHERE source="nova" AND dont_use=0'
    ).fetchall()
    onsc_smis = {r[0] for r in con.execute(
        'SELECT DISTINCT "solute SMILES" FROM training_data WHERE source="open_notebook" AND dont_use=0')}
    con.close()
    return [(u, v, DEFAULT_TEMP_K, float(c), "", "", "") for u, v, c in nova_rows if u not in onsc_smis]


def paired_stat_test(sm3_by_sol, cp_by_sol, metric, n_boot=5000, seed=42):
    shared = [
        k for k in sorted(set(sm3_by_sol) & set(cp_by_sol))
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
    ci_lo, ci_hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    nz = diff[np.abs(diff) > 1e-12]
    p_val = float(wilcoxon(nz).pvalue) if len(nz) >= 10 else float("nan")
    wins, losses = int(np.sum(diff > 1e-9)), int(np.sum(diff < -1e-9))
    return {"n_paired": len(diff), "mean_chemprop": float(x_cp.mean()), "mean_sm3": float(x_sm3.mean()),
            "delta_sm3_minus_cp": float(diff.mean()), "ci95_lo": float(ci_lo), "ci95_hi": float(ci_hi),
            "wilcoxon_p": p_val, "sm3_wins": wins, "ties": int(len(diff) - wins - losses), "cp_wins": losses}


def agg_mean_std(vals):
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return float("nan"), float("nan")
    return float(np.mean(clean)), (float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0)


def pf(x: str) -> float:
    v = float(x)
    return v if math.isfinite(v) else float("nan")


def validate_ext(model: Path, rows, name: str, seed: int):
    with tempfile.TemporaryDirectory(prefix="sm3_rescore_") as tmp:
        ext, sol = Path(tmp) / "ext.tsv", Path(tmp) / "solutes.tsv"
        write_tsv(ext, rows)
        out = subprocess.run([str(CLI), "validate-ext", "--model", str(model), "--train-data", str(BIGSOLDB_CSV),
                              "--ext-data", str(ext), "--name", name, "--seed", str(seed), "--out-solutes", str(sol)],
                             check=True, text=True, capture_output=True).stdout
        num = lambda r, k: float(r[k]) if r[k] else float("nan")
        per_sol = {}
        with sol.open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                per_sol[r["canonical_smiles"]] = {
                    "n_obs": int(r["num_obs"]), "max_tanimoto": float(r["max_tanimoto"]),
                    "all_rho": num(r, "all_cond_rho"), "all_tau": num(r, "all_cond_tau"),
                    "cs_rho": num(r, "cs_rho"), "cs_tau": num(r, "cs_tau"),
                    "abs_mae": num(r, "abs_mae"), "abs_rmse": num(r, "abs_rmse"),
                }
    m_ov = re.search(r"OVERALL \((\d+) unseen, (\d+) ranked, (\d+) cs_25C, (\d+) obs, (\d+) T-curves\):", out)
    m_r = re.search(r"All-Cond rho=([-\d.nan]+) \(median=([-\d.nan]+), pair=[-\d.nan]+, abs=[-\d.nan]+, "
                    r"tau=([-\d.nan]+)\) \| Cross-Solvent\(25C\) rho=([-\d.nan]+) \(tau=([-\d.nan]+)\)", out)
    m_a = re.search(r"Abs MAE=([-\d.nan]+) RMSE=([-\d.nan]+) R2=([-\d.nan]+) \| Within-Solvent dT_MAE=([-\d.nan]+) "
                    r"\| dH_MAE=([-\d.nan]+) kJ/mol dH_r=([-\d.nan]+) within_dH_rho=([-\d.nan]+)", out)
    n_t = int(m_ov.group(5))
    summ = {
        "n_solutes": int(m_ov.group(1)), "n_ranked": int(m_ov.group(2)), "n_cs25": int(m_ov.group(3)),
        "n_obs": int(m_ov.group(4)), "n_temp_curves": n_t,
        "all_cond_rho": pf(m_r.group(1)), "all_cond_rho_median": pf(m_r.group(2)), "all_cond_tau": pf(m_r.group(3)),
        "cs_rho": pf(m_r.group(4)), "cs_tau": pf(m_r.group(5)),
        "abs_mae": pf(m_a.group(1)), "abs_rmse": pf(m_a.group(2)), "abs_r2": pf(m_a.group(3)),
        "temp_delta_mae": pf(m_a.group(4)) if pf(m_a.group(4)) > 0 else float("nan"),
        "dh_mae_kj": pf(m_a.group(5)) if n_t > 0 else float("nan"),
        "dh_pearson_r": pf(m_a.group(6)) if n_t > 0 else float("nan"),
        "within_solute_dh_rho": pf(m_a.group(7)) if n_t > 0 else float("nan"),
    }
    return summ, per_sol


def eval_bigsoldb_test(model: Path, seed: int) -> dict:
    out = subprocess.run([str(CLI), "eval", "--data", str(BIGSOLDB_CSV), "--model", str(model), "--seed", str(seed)],
                         check=True, text=True, capture_output=True).stdout
    m = re.search(r"TEST \((\d+) solutes, (\d+) obs\): rho=([-\d.]+) \(cs=([-\d.]+), tau=([-\d.]+)\) \| "
                  r"MAE=([-\d.]+) R2=([-\d.]+) \| dT_MAE=([-\d.]+) dH_MAE=([-\d.]+) kJ/mol dH_r=([-\d.]+) "
                  r"within_dH_rho=([-\d.]+)", out)
    keys = ["n_ranked", "n_obs", "all_cond_rho", "cs_rho", "all_cond_tau", "abs_mae", "abs_r2",
            "temp_delta_mae", "dh_mae_kj", "dh_pearson_r", "within_solute_dh_rho"]
    return {k: (int(m.group(i + 1)) if i < 2 else float(m.group(i + 1))) for i, k in enumerate(keys)}


# --- re-scoring ---------------------------------------------------------------------------

def train(head: str, seed: int) -> tuple[Path, float]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    mpath, tpath = CKPT_DIR / f"sm3_{head}_seed{seed}.sm3", CKPT_DIR / f"sm3_{head}_seed{seed}_train_sec.txt"
    if not (mpath.exists() and tpath.exists()):
        t0 = time.perf_counter()
        subprocess.run([str(CLI), "train", "--data", str(BIGSOLDB_CSV), "--out", str(mpath), "--epochs", "60",
                        "--hidden", "96", "--layers", "3", "--temp-head", head, "--seed", str(seed),
                        "--eval-every", "10"], check=True, capture_output=True, text=True)
        tpath.write_text(f"{time.perf_counter() - t0:.4f}\n")
    return mpath, float(tpath.read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--temp-head", default="vanthoff", choices=sorted(N_PARAMS))
    ap.add_argument("--check", action="store_true", help="write to a temporary file and compare with the stored summary")
    args = ap.parse_args()

    summary = json.loads((RESULTS_DIR / "summary.json").read_text())
    seeds = summary["seeds"]
    per_sol_path = RESULTS_DIR / "chemprop_vs_sm3_public_domain_per_solute.tsv"
    with per_sol_path.open(encoding="utf-8") as f:
        stored_rows = list(csv.DictReader(f, delimiter="\t"))
    cp_by_ds: dict[str, dict[str, dict[str, float]]] = {}
    for r in stored_rows:
        cp_by_ds.setdefault(r["dataset"], {})[r["canonical_smiles"]] = {
            "all_rho": pf(r["cp_all_rho"]), "cs_rho": pf(r["cp_cs_rho"]),
            "cs_tau": pf(r["cp_cs_tau"]), "abs_mae": pf(r["cp_abs_mae"])}

    subprocess.run(["cargo", "build", "--offline", "--release", "-p", "solvmate-cli"], cwd=SM3_DIR, check=True,
                   capture_output=True)
    models = {s: train(args.temp_head, s) for s in seeds}
    print(f"trained {args.temp_head} seeds {seeds}")

    # In-domain BigSolDB TEST (Chemprop side unchanged)
    bs = [eval_bigsoldb_test(models[s][0], s) for s in seeds]
    bs_keys = ["all_cond_rho", "cs_rho", "all_cond_tau", "abs_mae", "abs_r2", "temp_delta_mae", "dh_mae_kj",
               "dh_pearson_r", "within_solute_dh_rho"]
    summary["bigsoldb_test"]["sm3_seeds"] = bs
    summary["bigsoldb_test"]["sm3_mean_std"] = {
        k: dict(zip(("mean", "std"), agg_mean_std([s[k] for s in bs]))) for k in bs_keys}

    c0 = build_solvent_molar_density_table(BIGSOLDB_CSV)
    zip_sp = VALIDATION_DIR / "SolProp_v1.2_exp.zip"
    solprop_exp = extract_solprop(zip_sp, "SolProp_v1.2/Data/CombiSolu-Exp.csv")
    solprop_hight = extract_solprop(zip_sp, "SolProp_v1.2/Data/CombiSolu-Exp-HighT.csv")
    ms_pure, _, _ = extract_mixturesoldb(VALIDATION_DIR / "MixtureSolDB.csv.zip", c0)
    onsc_pure = [r for r in extract_onsc(VALIDATION_DIR / "20150430SolubilitiesSum.xlsx")[0] if ";" not in r[1]]
    datasets = {
        "SolProp_CombiSolu-Exp": solprop_exp,
        "SolProp_CombiSolu-Exp-HighT": solprop_hight,
        "MixtureSolDB_PureEndpoints": ms_pure,
        "ONSC_Solid_Ambient_Pure": onsc_pure,
        "Pooled_All_External_Pure": solprop_exp + solprop_hight + ms_pure + onsc_pure,
        "Novartis_OOD": extract_novartis_public_domain(),
    }
    metric_keys = ["all_cond_rho", "all_cond_rho_median", "all_cond_tau", "cs_rho", "cs_tau", "abs_mae",
                   "abs_rmse", "abs_r2", "temp_delta_mae", "dh_mae_kj", "dh_pearson_r", "within_solute_dh_rho"]
    new_rows, tani = [], []
    for ds, rows in datasets.items():
        res = [validate_ext(models[s][0], rows, ds, s) for s in seeds]
        sums, pss = [r[0] for r in res], [r[1] for r in res]
        ref = pss[0]
        nanmean = lambda v: float(np.mean([x for x in v if math.isfinite(x)])) if any(map(math.isfinite, v)) else float("nan")
        avg = {k: {m: nanmean([ps[k][m] for ps in pss if k in ps])
                   for m in ("all_rho", "all_tau", "cs_rho", "cs_tau", "abs_mae", "abs_rmse")} for k in sorted(ref)}
        cp = cp_by_ds[ds]
        entry = summary["external_benchmarks"][ds]
        entry.update({
            "n_solutes": sums[0]["n_solutes"], "n_ranked": sums[0]["n_ranked"], "n_cs25": sums[0]["n_cs25"],
            "n_obs_sm3": sums[0]["n_obs"], "sm3_seeds": sums,
            "sm3_mean_std": {k: dict(zip(("mean", "std"), agg_mean_std([s[k] for s in sums]))) for k in metric_keys},
        })
        # compare at the precision of the stored Chemprop values, so that exact ties stay ties
        avg4 = {k: {m: (round(v, 4) if math.isfinite(v) else v) for m, v in d.items()} for k, d in avg.items()}
        entry["paired_tests"] = {m: paired_stat_test(avg4, cp, k)
                                 for m, k in (("cs_rho", "cs_rho"), ("all_rho", "all_rho"), ("abs_mae", "abs_mae"))}
        for k in sorted(ref):
            if k not in cp:
                continue
            new_rows.append({
                "dataset": ds, "canonical_smiles": k, "max_tanimoto_train": f"{ref[k]['max_tanimoto']:.4f}",
                "n_obs": ref[k]["n_obs"],
                "sm3_all_rho": f"{avg[k]['all_rho']:.4f}", "cp_all_rho": f"{cp[k]['all_rho']:.4f}",
                "sm3_cs_rho": f"{avg[k]['cs_rho']:.4f}", "cp_cs_rho": f"{cp[k]['cs_rho']:.4f}",
                "sm3_cs_tau": f"{avg[k]['cs_tau']:.4f}", "cp_cs_tau": f"{cp[k]['cs_tau']:.4f}",
                "sm3_abs_mae": f"{avg[k]['abs_mae']:.4f}", "cp_abs_mae": f"{cp[k]['abs_mae']:.4f}",
            })
        if ds == "Pooled_All_External_Pure":
            for lo10 in range(10):
                lo, hi = lo10 / 10, (lo10 + 1) / 10
                hi_cmp = hi + 0.01 if hi >= 1.0 else hi
                keys_b = [k for k in cp if k in ref and lo <= ref[k]["max_tanimoto"] < hi_cmp]
                if not keys_b:
                    continue
                def mmean(d, m):
                    vs = [d[k][m] for k in keys_b if math.isfinite(d[k][m])]
                    return float(np.mean(vs)) if vs else float("nan")
                tani.append({"bin": f"{lo:.1f}-{hi:.1f}", "n_solutes": len(keys_b),
                             "n_cs25": sum(1 for k in keys_b if math.isfinite(avg[k]["cs_rho"])),
                             "sm3_all_rho": mmean(avg, "all_rho"), "cp_all_rho": mmean(cp, "all_rho"),
                             "sm3_cs_rho": mmean(avg, "cs_rho"), "cp_cs_rho": mmean(cp, "cs_rho"),
                             "sm3_abs_mae": mmean(avg, "abs_mae"), "cp_abs_mae": mmean(cp, "abs_mae")})
        pt = entry["paired_tests"]["cs_rho"]
        print(f"{ds:30s} cs_rho={entry['sm3_mean_std']['cs_rho']['mean']:.3f}±{entry['sm3_mean_std']['cs_rho']['std']:.3f} "
              f"MAE={entry['sm3_mean_std']['abs_mae']['mean']:.3f} paired dcs={pt.get('delta_sm3_minus_cp', float('nan')):+.3f} "
              f"p={pt.get('wilcoxon_p', float('nan')):.2e} n={pt['n_paired']}")
    summary["pooled_pure_tanimoto_bins"] = tani
    summary["sm3_config"] = {
        "architecture": f"Siamese GINEConv (hidden=96, layers=3, temp_head={args.temp_head}, joint abs=0.4/pair=1.0)",
        "n_params": N_PARAMS[args.temp_head], "epochs": 60,
        "mean_train_sec": float(np.mean([models[s][1] for s in seeds])),
        "ckpt_kib": float(models[seeds[0]][0].stat().st_size / 1024),
    }

    if args.check:
        stored = json.loads((RESULTS_DIR / "summary.json").read_text())
        worst = 0.0
        for ds, e in summary["external_benchmarks"].items():
            for m, t in e["paired_tests"].items():
                for k in ("delta_sm3_minus_cp", "wilcoxon_p", "mean_sm3"):
                    if k in t:
                        d = abs(t[k] - stored["external_benchmarks"][ds]["paired_tests"][m][k])
                        worst = max(worst, d / max(1e-12, abs(stored["external_benchmarks"][ds]["paired_tests"][m][k])))
        print(f"--check: largest relative deviation from the stored paired tests: {worst:.2e}")
        for ds, e in summary["external_benchmarks"].items():
            for m, t in e["paired_tests"].items():
                st = stored["external_benchmarks"][ds]["paired_tests"][m]
                if "wilcoxon_p" in t:
                    print(f"  {ds:28s} {m:8s} delta {t['delta_sm3_minus_cp']:+.4f} / {st['delta_sm3_minus_cp']:+.4f}"
                          f"  p {t['wilcoxon_p']:.3e} / {st['wilcoxon_p']:.3e}")
        return 0

    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with per_sol_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(new_rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(new_rows)
    print(f"wrote {RESULTS_DIR / 'summary.json'} and {per_sol_path.name} ({args.temp_head})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
