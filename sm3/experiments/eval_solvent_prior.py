#!/usr/bin/env python3
"""Reproducibly evaluates the solvent-only `prior` control on BigSolDB v2.2.

For each parent-grouped split (`sm3/experiments/splits/seed{42,43,44}/rows.csv`),
predicts each solvent's training-set mean `LogS(mol/L)` (falling back to the
global training mean for any solvent absent from training) — using zero solute
and zero temperature information.

Metrics mirror `solvmate-nn/src/dataset.rs::evaluate_model` line-for-line
(evenly spaced <=48-point subsampling for `all-cond`, 1 observation per distinct
solvent closest to 298.15 K within +/-10 K with >=3 distinct solvents for
`cross-solvent`, tie-aware Spearman rho and Kendall tau-b, and observation-
weighted absolute MAE).

Zero third-party dependencies (Python 3 standard library only).

Usage (from repo root):
  python3 sm3/experiments/eval_solvent_prior.py
  python3 sm3/experiments/eval_solvent_prior.py --ambient-train
"""

from __future__ import annotations

import argparse
import collections
import csv
import math
import statistics
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent
SM3_DIR = EXPERIMENTS_DIR.parent
BIGSOLDB_CSV = SM3_DIR / "public_domain_data" / "BigSolDBv2.2.csv"
SPLITS_DIR = EXPERIMENTS_DIR / "splits"


def evenly_spaced_indices(n: int, max_n: int) -> list[int]:
    if n <= max_n:
        return list(range(n))
    return [int(round(i * (n - 1) / (max_n - 1))) for i in range(max_n)]


def average_ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and abs(xs[order[j]] - xs[order[i]]) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return ranks


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(sxx * syy)
    if not math.isfinite(denom) or denom < 1e-12:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / denom


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return pearson_r(average_ranks(xs), average_ranks(ys))


def kendall_tau_b(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n != len(ys) or n < 2:
        return None
    conc = disc = ties_x = ties_y = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            dy = ys[j] - ys[i]
            tx = abs(dx) < 1e-12
            ty = abs(dy) < 1e-12
            if tx and ty:
                continue
            if tx:
                ties_x += 1.0
            elif ty:
                ties_y += 1.0
            elif dx * dy > 0.0:
                conc += 1.0
            else:
                disc += 1.0
    denom = math.sqrt((conc + disc + ties_x) * (conc + disc + ties_y))
    if not math.isfinite(denom) or denom < 1e-12:
        return None
    return (conc - disc) / denom


def load_raw_bigsoldb(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def eval_seed(
    raw_rows: list[dict[str, str]],
    seed: int,
    ambient_train: bool = False,
) -> dict[str, float]:
    split_file = SPLITS_DIR / f"seed{seed}" / "rows.csv"
    if not split_file.exists():
        raise FileNotFoundError(f"Missing split file: {split_file}")

    train_by_solv: dict[str, list[float]] = collections.defaultdict(list)
    train_all: list[float] = []
    test_by_solu: dict[str, list[tuple[str, float, float]]] = collections.defaultdict(list)

    with split_file.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sp = r["split"]
            if sp not in ("train", "test"):
                continue
            row = raw_rows[int(r["source_row"])]
            u = row.get("SMILES_Solute", "").strip()
            v = row.get("SMILES_Solvent", "").strip()
            t_raw = row.get("Temperature_K", "").strip()
            ls_raw = row.get("LogS(mol/L)", "").strip()
            if not u or u == "-" or not v or v == "-" or not t_raw or not ls_raw:
                continue
            try:
                tk = float(t_raw)
                ls = float(ls_raw)
            except ValueError:
                continue
            if not (math.isfinite(tk) and tk > 0.0 and math.isfinite(ls)):
                continue

            if sp == "train":
                train_all.append(ls)
                if not ambient_train or abs(tk - 298.15) <= 10.0:
                    train_by_solv[v].append(ls)
            else:
                test_by_solu[u].append((v, tk, ls))

    global_mean = sum(train_all) / len(train_all)
    solv_prior = {v: sum(vals) / len(vals) for v, vals in train_by_solv.items()}

    all_rhos: list[float] = []
    all_rhos_zero: list[float] = []
    cs_rhos: list[float] = []
    cs_taus: list[float] = []
    abs_errs: list[float] = []
    n_const_all = 0
    n_unseen_solv_obs = 0

    for obs in test_by_solu.values():
        ys = [o[2] for o in obs]
        ps = []
        for v, _tk, ls in obs:
            if v not in solv_prior:
                n_unseen_solv_obs += 1
            p = solv_prior.get(v, global_mean)
            ps.append(p)
            abs_errs.append(abs(p - ls))

        # 1) All-condition ranking (evenly subsampled to <=48 points, matching dataset.rs)
        n = len(obs)
        if n >= 3:
            sub = evenly_spaced_indices(n, 48)
            st = [ys[i] for i in sub]
            sp_ = [ps[i] for i in sub]
            rho = spearman_rho(st, sp_)
            if rho is not None:
                all_rhos.append(rho)
                all_rhos_zero.append(rho)
            else:
                n_const_all += 1
                all_rhos_zero.append(0.0)

        # 2) Cross-solvent ranking (~25 C within +/-10 K, >=3 distinct solvents)
        best: dict[str, tuple[int, float]] = {}
        for i, (v, tk, _ls) in enumerate(obs):
            dt = abs(tk - 298.15)
            if dt <= 10.0 and (v not in best or dt < best[v][1]):
                best[v] = (i, dt)
        if len(best) >= 3:
            cs_idx = sorted(i for i, _ in best.values())
            if len(cs_idx) > 48:
                pick = evenly_spaced_indices(len(cs_idx), 48)
                cs_idx = [cs_idx[p] for p in pick]
            st = [ys[i] for i in cs_idx]
            sp_ = [ps[i] for i in cs_idx]
            rho = spearman_rho(st, sp_)
            tau = kendall_tau_b(st, sp_)
            if rho is not None:
                cs_rhos.append(rho)
            if tau is not None:
                cs_taus.append(tau)

    return {
        "seed": seed,
        "n_solutes": len(test_by_solu),
        "n_obs": len(abs_errs),
        "n_ranked_all": len(all_rhos),
        "n_const_all": n_const_all,
        "n_cs25": len(cs_rhos),
        "n_unseen_solv_obs": n_unseen_solv_obs,
        "all_cond_rho": sum(all_rhos) / len(all_rhos),
        "all_cond_rho_const0": sum(all_rhos_zero) / len(all_rhos_zero),
        "cs_rho": sum(cs_rhos) / len(cs_rhos),
        "cs_tau": sum(cs_taus) / len(cs_taus),
        "abs_mae": sum(abs_errs) / len(abs_errs),
    }


def fmt_pm(vals: list[float]) -> str:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.3f} ± {s:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate solvent-only prior control on BigSolDB v2.2 splits.")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument(
        "--ambient-train",
        action="store_true",
        help="Compute training solvent mean strictly over ambient (298.15 +/- 10 K) rows",
    )
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    raw_rows = load_raw_bigsoldb(BIGSOLDB_CSV)

    mode_lbl = "ambient training rows (298.15 +/- 10 K)" if args.ambient_train else "all training rows"
    print(f"Solvent-only `prior` control on BigSolDB v2.2 ({mode_lbl})")
    print("-" * 102)
    print(
        f"{'seed':>4s} | {'solu':>4s} | {'obs':>6s} | {'all_n(const)':>12s} | {'cs_n':>4s} | "
        f"{'all_rho':>7s} | {'all_rho(0)':>10s} | {'cs_rho':>7s} | {'cs_tau':>7s} | {'abs_mae':>7s}"
    )
    print("-" * 102)

    results = []
    for s in seeds:
        r = eval_seed(raw_rows, s, ambient_train=args.ambient_train)
        results.append(r)
        print(
            f"{s:4d} | {r['n_solutes']:4d} | {r['n_obs']:6d} | "
            f"{r['n_ranked_all']:4d} ({r['n_const_all']:2d})    | {r['n_cs25']:4d} | "
            f"{r['all_cond_rho']:7.4f} | {r['all_cond_rho_const0']:10.4f} | "
            f"{r['cs_rho']:7.4f} | {r['cs_tau']:7.4f} | {r['abs_mae']:7.4f}"
        )

    print("-" * 102)
    print("3-seed mean ± std:")
    print(f"  All-Cond Spearman rho (dataset.rs parity): {fmt_pm([r['all_cond_rho'] for r in results])}")
    print(f"  All-Cond Spearman rho (single-solv -> 0):  {fmt_pm([r['all_cond_rho_const0'] for r in results])}")
    print(f"  Cross-Solvent Spearman rho (~25 C):        {fmt_pm([r['cs_rho'] for r in results])}")
    print(f"  Cross-Solvent Kendall tau_b (~25 C):       {fmt_pm([r['cs_tau'] for r in results])}")
    print(f"  Abs logS MAE (mol/L):                      {fmt_pm([r['abs_mae'] for r in results])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
