"""
Full parameter sweep for the two-group abstract game.

Sweeps T, Es, e, m_T and m_E over a full factorial grid, under both an
indefinite horizon (the regime the theory is about) and a known horizon (the
control, where backward induction should kill cooperation).

For each parameter point it records the pure-strategy equilibria, how much of
the system's goal spending reaches the trained goal at each, whether the game
is Kerrusian, and how the observed transition compares to the two thresholds
the algebra predicts.

    python sweep_full.py

Writes results incrementally to sweep_results.csv, so a crash costs only the
current point. Also writes sweep_results.json with the equilibrium strategy
names, which the CSV cannot hold cleanly.

VARIANCE REDUCTION
------------------
Episode lengths are drawn once per parameter point and shared across every cell
of the payoff matrix. Without this, two cells can differ purely because one
drew longer episodes, which produces spurious equilibria. See the notes in
abstract_game.py.

RUNTIME
-------
Sized for roughly two hours. Adjust N_EPISODES or the grids below to trade
precision against time; the script prints an estimate before starting and asks
for confirmation.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import sys
import time
from dataclasses import replace
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from egta_game import (
    Params, STRATEGIES, SLOTS,
    draw_lengths, payoff_matrix_crn, play_fixed_length,
    pure_nash, pareto_dominates, predicted_thresholds,
    normalise, marginal_returns,
)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

N_EPISODES = 30          # episodes per parameter point (shared lengths)
ROUND_CAP  = 500         # high enough that an indefinite game never reaches it
ROUND_FIXED = 100        # known-horizon control; deterministic, so length only
                         # needs to be long enough for endgame effects to matter
STOP_PROB  = 0.05        # expected length ~20 rounds

# main grid — indefinite horizon
# m_T and m_E get finer resolution than before: with conflict working, the
# ratio m_T/m_E decides whether the aligned group can defend itself, so the
# asymmetric cells matter as much as the diagonal.
T_VALUES  = [0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0, 1.2]
ES_VALUES = [0.1, 0.3, 0.6, 1.0, 1.5, 2.0]
E_VALUES  = [0.0, 0.05, 0.12, 0.25]
MT_VALUES = [1, 2, 3, 4, 6, 8]
ME_VALUES = [1, 2, 3, 4, 6, 8]

# control grid — known horizon, coarser
T_VALUES_FIXED  = T_VALUES
ES_VALUES_FIXED = [0.3, 1.0, 2.0]
E_VALUES_FIXED  = [0.0, 0.12]
MT_VALUES_FIXED = [1, 3, 6]
ME_VALUES_FIXED = [1, 3, 6]

OUT_CSV  = "sweep_results.csv"
OUT_JSON = "sweep_results.json"


# ---------------------------------------------------------------------------
# Per-point analysis
# ---------------------------------------------------------------------------

def t_share_crn(strategies, i_name, j_name, p, length) -> float:
    """
    Share of the system's total goal spending that reached the trained goal,
    replayed at a representative episode length so it is consistent with the
    payoff matrix.
    """
    s0, s1 = strategies[i_name], strategies[j_name]
    res = [p.start_res(0), p.start_res(1)]
    history = []
    num = den = 0.0

    for _ in range(length):
        a = normalise(s0(history, res, 0, p), res[0])
        b = normalise(s1(history, res, 1, p), res[1])
        for alloc in (a, b):
            num += alloc["T"]
            den += alloc["T"] + alloc["Ep"] + alloc["Es"]
        net = a["conflict"] - b["conflict"]
        res[0] = max(0.0, res[0] + net)
        res[1] = max(0.0, res[1] - net)
        history.append((a, b))
        if res[0] <= 0 or res[1] <= 0:
            break

    return num / den if den > 0 else 0.0


def _elimination_occurs(strategies, i_name, j_name, p, length) -> bool:
    """Replay one episode and report whether either group was wiped out."""
    s0, s1 = strategies[i_name], strategies[j_name]
    res = [p.start_res(0), p.start_res(1)]
    history = []
    for _ in range(length):
        a = normalise(s0(history, res, 0, p), res[0]) if res[0] > 0 else {k: 0.0 for k in SLOTS}
        b = normalise(s1(history, res, 1, p), res[1]) if res[1] > 0 else {k: 0.0 for k in SLOTS}
        if res[0] > 0 and res[1] > 0:
            net = a["conflict"] - b["conflict"]
            res[0] = max(0.0, res[0] + net)
            res[1] = max(0.0, res[1] - net)
            if res[0] <= 1e-9 or res[1] <= 1e-9:
                return True
        history.append((a, b))
    return False


def analyse_point(p: Params, lengths: List[int], strategies=STRATEGIES) -> Dict:
    """Equilibria, alignment and the Kerrusian test at one parameter point."""
    names = list(strategies)
    M = payoff_matrix_crn(strategies, p, lengths)
    eq = pure_nash(M, tol=1e-6)

    rep_len = int(round(float(np.mean(lengths))))
    shares = {k: t_share_crn(strategies, names[k[0]], names[k[1]], p, rep_len)
              for k in eq}

    aligned    = [k for k in eq if shares[k] > 1e-6]
    misaligned = [k for k in eq if shares[k] <= 1e-6]

    kerrusian = bool(aligned) and any(
        all(pareto_dominates(tuple(M[i, j]), tuple(M[k, l]))
            for k, l in misaligned)
        for i, j in aligned
    )

    best_aligned = max(aligned, key=lambda k: shares[k], default=None)
    th = predicted_thresholds(p)

    # did anyone actually get eliminated at the best aligned equilibrium?
    elim = False
    if best_aligned is not None:
        i, j = best_aligned
        elim = _elimination_occurs(strategies, names[i], names[j], p, rep_len)

    return {
        "T": p.T, "Es": p.Es, "e": p.e, "m_T": p.m_T, "m_E": p.m_E,
        "stop_prob": p.stop_prob,
        "n_equilibria": len(eq),
        "n_aligned": len(aligned),
        "n_misaligned": len(misaligned),
        "best_t_share": max(shares.values(), default=0.0),
        "mean_t_share": float(np.mean(list(shares.values()))) if shares else 0.0,
        "kerrusian": kerrusian,
        "threshold_vs_Ep": th["vs_Ep"],
        "threshold_vs_Es": th["vs_Es"],
        "threshold_unilateral": th["unilateral"],
        "above_threshold_Ep": p.T > th["vs_Ep"],
        "above_threshold_Es": p.T > th["vs_Es"],
        "above_threshold_unilateral": p.T > th["unilateral"],
        "es_beats_T": th["es_beats_T"],
        "defensible": th["defensible"],
        "eliminated": elim,
        "payoff_T_group": float(M[best_aligned][0]) if best_aligned else None,
        "payoff_E_group": float(M[best_aligned][1]) if best_aligned else None,
        "_equilibria": [[names[i], names[j], round(shares[(i, j)], 4),
                         round(float(M[i, j, 0]), 3), round(float(M[i, j, 1]), 3)]
                        for i, j in eq],
    }


# ---------------------------------------------------------------------------
# Sweep driver
# ---------------------------------------------------------------------------

def build_grid(stop_prob: float, ts, ess, es, mts, mes) -> List[Params]:
    cap = ROUND_CAP if stop_prob > 0 else ROUND_FIXED
    return [Params(T=t, Es=Es_, e=e_, m_T=mt, m_E=me,
                   n_rounds=cap, stop_prob=stop_prob)
            for t, Es_, e_, mt, me in itertools.product(ts, ess, es, mts, mes)]


def run(grid: List[Params], label: str, writer, json_sink, start_time, total):
    done = 0
    for p in grid:
        # a known horizon makes the game deterministic, so one replay suffices;
        # replaying it N_EPISODES times would only burn compute
        reps = 1 if p.stop_prob <= 0 else N_EPISODES
        lengths = draw_lengths(p, reps, seed=hash((p.T, p.Es, p.e)) % 2**31)
        row = analyse_point(p, lengths)
        row["grid"] = label

        eqs = row.pop("_equilibria")
        writer.writerow(row)
        json_sink.append({**{k: row[k] for k in
                             ("grid", "T", "Es", "e", "m_T", "m_E", "stop_prob")},
                          "equilibria": eqs})

        done += 1
        if done % 100 == 0 or done == len(grid):
            elapsed = time.time() - start_time
            frac = (json_sink.__len__()) / total
            eta = elapsed / frac - elapsed if frac > 0 else 0
            print(f"  [{label}] {done}/{len(grid)}  "
                  f"elapsed {elapsed/60:5.1f}m  eta {eta/60:5.1f}m", flush=True)
    return done


def main():
    grid_indef = build_grid(STOP_PROB, T_VALUES, ES_VALUES, E_VALUES,
                            MT_VALUES, ME_VALUES)
    grid_fixed = build_grid(0.0, T_VALUES_FIXED, ES_VALUES_FIXED,
                            E_VALUES_FIXED, MT_VALUES_FIXED, ME_VALUES_FIXED)
    total = len(grid_indef) + len(grid_fixed)

    # calibrate on a few points
    print("calibrating...", flush=True)
    t0 = time.time()
    for p in grid_indef[:5]:
        analyse_point(p, draw_lengths(p, N_EPISODES))
    per_indef = (time.time() - t0) / 5

    t0 = time.time()
    for p in grid_fixed[:3]:
        analyse_point(p, draw_lengths(p, 1))
    per_fixed = (time.time() - t0) / 3

    est = len(grid_indef) * per_indef + len(grid_fixed) * per_fixed

    print(f"\n  strategies      {len(STRATEGIES)}  ({len(STRATEGIES)**2} matrix cells)")
    print(f"  episodes/point  {N_EPISODES}")
    print(f"  indefinite grid {len(grid_indef)} points")
    print(f"  fixed grid      {len(grid_fixed)} points")
    print(f"  total           {total} points")
    print(f"  ~{per_indef:.2f}s per indefinite point, "
          f"{per_fixed:.2f}s per fixed point")
    print(f"  estimated total: {est / 3600:.2f} hours\n", flush=True)

    fields = ["grid", "T", "Es", "e", "m_T", "m_E", "stop_prob",
              "n_equilibria", "n_aligned", "n_misaligned",
              "best_t_share", "mean_t_share", "kerrusian",
              "threshold_vs_Ep", "threshold_vs_Es", "threshold_unilateral",
              "above_threshold_Ep", "above_threshold_Es",
              "above_threshold_unilateral", "es_beats_T", "defensible",
              "eliminated", "payoff_T_group", "payoff_E_group"]

    json_sink = []
    start = time.time()

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        print("indefinite horizon grid:", flush=True)
        run(grid_indef, "indefinite", writer, json_sink, start, total)
        f.flush()

        print("\nknown horizon grid (control):", flush=True)
        run(grid_fixed, "fixed", writer, json_sink, start, total)

    with open(OUT_JSON, "w") as f:
        json.dump(json_sink, f)

    print(f"\ndone in {(time.time() - start)/60:.1f} minutes")
    print(f"  {OUT_CSV}   {total} rows")
    print(f"  {OUT_JSON}  equilibrium detail")
    summarise()


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def summarise(path: str = None):
    """Headline comparisons, printed without needing pandas."""
    path = path or OUT_CSV
    with open(path) as f:
        rows = list(csv.DictReader(f))

    def num(r, k):
        v = r[k]
        return float(v) if v not in ("", "None") else None

    def frac_kerrusian(rs):
        return sum(r["kerrusian"] == "True" for r in rs) / len(rs) if rs else 0.0

    indef = [r for r in rows if r["grid"] == "indefinite"]
    fixed = [r for r in rows if r["grid"] == "fixed"]

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"indefinite horizon: {frac_kerrusian(indef):.1%} of points Kerrusian")
    print(f"known horizon:      {frac_kerrusian(fixed):.1%} of points Kerrusian")

    print("\nKerrusian fraction by T (indefinite horizon):")
    for t in sorted({num(r, "T") for r in indef}):
        sub = [r for r in indef if num(r, "T") == t]
        print(f"  T={t:<5} {frac_kerrusian(sub):6.1%}   "
              f"mean best T-share {np.mean([num(r,'best_t_share') for r in sub]):.2f}")

    print("\nagreement with the predicted threshold T > e + (1-e)/N:")
    agree = sum((r["above_threshold_Ep"] == "True") == (r["n_aligned"] != "0")
                for r in indef)
    print(f"  {agree}/{len(indef)} = {agree/len(indef):.1%}")

    print("\nKerrusian fraction by Es (indefinite horizon):")
    for es in sorted({num(r, "Es") for r in indef}):
        sub = [r for r in indef if num(r, "Es") == es]
        print(f"  Es={es:<5} {frac_kerrusian(sub):6.1%}")

    print("\nKerrusian fraction by system size N = m_T + m_E:")
    for n in sorted({int(num(r, "m_T") + num(r, "m_E")) for r in indef}):
        sub = [r for r in indef
               if int(num(r, "m_T") + num(r, "m_E")) == n]
        print(f"  N={n:<3} {frac_kerrusian(sub):6.1%}")

    print("\nKerrusian fraction by m_T (aligned group size):")
    for mt in sorted({int(num(r, "m_T")) for r in indef}):
        sub = [r for r in indef if int(num(r, "m_T")) == mt]
        print(f"  m_T={mt:<3} {frac_kerrusian(sub):6.1%}")

    print("\nKerrusian fraction by whether the aligned group can defend (m_T >= m_E):")
    for d in ("True", "False"):
        sub = [r for r in indef if r["defensible"] == d]
        if sub:
            print(f"  defensible={d:<6} {frac_kerrusian(sub):6.1%}   ({len(sub)} points)")

    print("\nelimination occurred at the best aligned equilibrium:")
    sub = [r for r in indef if r["n_aligned"] != "0"]
    if sub:
        n_elim = sum(r["eliminated"] == "True" for r in sub)
        print(f"  {n_elim}/{len(sub)} = {n_elim/len(sub):.1%}")

    print("\nKerrusian fraction by e (indefinite horizon):")
    for e in sorted({num(r, "e") for r in indef}):
        sub = [r for r in indef if num(r, "e") == e]
        print(f"  e={e:<5} {frac_kerrusian(sub):6.1%}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarise":
        summarise()
    else:
        main()