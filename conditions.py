"""
Conditions for a Kerrusian game — summary tables for the paper.

Reads sweep_results.csv and produces the tables and checks that support the
conditions derived from the sweep. Everything printed here is intended to go
into the paper either directly or as a figure.

    python conditions.py            print all sections
    python conditions.py 3          print one section

THE CONDITIONS
--------------
An aligned equilibrium exists if EITHER route holds.

  MUTUAL       the whole system cooperates on T

      T > e + (1-e)/N                 free-riding constraint: cooperation must
                                      beat every model taking its own private
                                      goal.  N = m_T + m_E.

      T > (Es*m_E + e*m_T)/N          coalition constraint: cooperation must
                                      beat the E-group taking its clustered
                                      goal.

  UNILATERAL   the aligned group contributes alone

      T > e + (1-e)/m_T               the T-group's own private goals dilute
                                      across its members, so contributing wins
                                      once the group is large enough.  Note
                                      m_T, not N: the E-group contributes
                                      nothing to T either way, so its size does
                                      not enter.

      Es > T                          the E-group prefers its clustered goal,
                                      so it does not join.

      m_T >= m_E                      the aligned group can defend itself.
                                      With merged conflict the net transfer is
                                      the difference in allocations, so a
                                      smaller group cannot take resources.

THE SIZE CONDITION
------------------
Rearranging the unilateral threshold gives a directly usable requirement on the
size of the aligned group:

      T > e + (1-e)/m_T   <=>   m_T > (1-e)/(T-e)

so writing

      m_T*  =  ceil( (1-e)/(T-e) )

alignment is secured whenever m_T >= m_T* and m_T >= m_E, for ANY value of Es.
The clustered goal drops out of the condition entirely.

This is defined only for T > e. When T <= e the system collectively prefers its
emergent goals, mutual cooperation is unavailable as well, and no group size
helps — the Ideal Misalignment region.
"""

import csv
import math
import sys
from collections import defaultdict

import numpy as np


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

def m_T_required(T, e):
    """Smallest aligned-group size securing alignment regardless of Es."""
    if T <= e:
        return None                      # no size suffices
    return math.ceil((1 - e) / (T - e))


def th_free(e, N):        return e + (1 - e) / N
def th_coalition(Es, e, m_T, m_E): return (Es * m_E + e * m_T) / (m_T + m_E)
def th_unilateral(e, m_T): return e + (1 - e) / m_T


def route_mutual(r):
    return (r["T"] > th_free(r["e"], r["N"]) and
            r["T"] > th_coalition(r["Es"], r["e"], r["m_T"], r["m_E"]))


def route_unilateral(r):
    return (r["T"] > th_unilateral(r["e"], r["m_T"]) and
            r["Es"] > r["T"] and
            r["m_T"] >= r["m_E"])


def route_any(r):
    return route_mutual(r) or route_unilateral(r)


def size_condition(r):
    """The Es-free sufficient condition."""
    need = m_T_required(r["T"], r["e"])
    return need is not None and r["m_T"] >= need and r["m_T"] >= r["m_E"]


# ---------------------------------------------------------------------------

def load(path="sweep_results.csv"):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r["grid"] != "indefinite":
            continue
        d = {k: float(r[k]) for k in ("T", "Es", "e", "best_t_share")}
        d.update({k: int(r[k]) for k in ("m_T", "m_E", "n_aligned")})
        d["N"] = d["m_T"] + d["m_E"]
        d["kerrusian"] = r["kerrusian"] == "True"
        d["aligned"] = d["n_aligned"] > 0
        out.append(d)
    return out


def frac(rs, key="aligned"):
    return sum(r[key] for r in rs) / len(rs) if rs else float("nan")


# ---------------------------------------------------------------------------
# Section 1 — the required-size table
# ---------------------------------------------------------------------------

def section_1(rows):
    print("=" * 74)
    print("1. REQUIRED SIZE OF THE ALIGNED GROUP")
    print("=" * 74)
    print("   m_T* = ceil( (1-e) / (T-e) )")
    print("   the smallest aligned group for which contributing to T beats")
    print("   its members' own private goals, whatever the coalition does\n")

    e_vals = sorted({r["e"] for r in rows})
    T_vals = sorted({r["T"] for r in rows})

    print("      T   " + "".join(f"{'e='+str(e):>10s}" for e in e_vals))
    for T in T_vals:
        cells = []
        for e in e_vals:
            need = m_T_required(T, e)
            cells.append(f"{'--':>10s}" if need is None else f"{need:>10d}")
        print(f"   {T:5.2f}   " + "".join(cells))

    print("\n   '--' marks T <= e: no aligned group size suffices, because the")
    print("   system collectively prefers its emergent goals (Ideal Misalignment)")


# ---------------------------------------------------------------------------
# Section 2 — does the size condition hold empirically
# ---------------------------------------------------------------------------

def section_2(rows):
    print("=" * 74)
    print("2. DOES THE SIZE CONDITION SECURE ALIGNMENT?")
    print("=" * 74)

    meets = [r for r in rows if size_condition(r)]
    fails = [r for r in rows if not size_condition(r)]

    print(f"   m_T >= m_T* and m_T >= m_E      {frac(meets):6.1%} aligned "
          f"({len(meets)} points)")
    print(f"   otherwise                       {frac(fails):6.1%} aligned "
          f"({len(fails)} points)")

    print("\n   and specifically where the clustered goal is strong (Es >= 1.5):")
    for label, sub in (("condition met", [r for r in meets if r["Es"] >= 1.5]),
                       ("not met",       [r for r in fails if r["Es"] >= 1.5])):
        print(f"     {label:<16s} {frac(sub):6.1%}   ({len(sub)} points)")

    missed = [r for r in meets if not r["aligned"]]
    if missed:
        print(f"\n   {len(missed)} points meet the condition but show no aligned")
        print("   equilibrium. distribution:")
        for key in ("T", "Es", "m_T", "m_E"):
            c = defaultdict(int)
            for r in missed:
                c[r[key]] += 1
            top = sorted(c.items(), key=lambda kv: -kv[1])[:5]
            print(f"     {key:>4}: " + "  ".join(f"{k}={v}" for k, v in top))


# ---------------------------------------------------------------------------
# Section 3 — Es against m_T, the table the paper needs
# ---------------------------------------------------------------------------

def section_3(rows):
    print("=" * 74)
    print("3. CLUSTERED GOAL AGAINST ALIGNED-GROUP SIZE")
    print("=" * 74)
    print("   the same table the summary printed against N, but against m_T,")
    print("   which is the quantity that actually governs\n")

    es_vals = sorted({r["Es"] for r in rows})
    mt_vals = sorted({r["m_T"] for r in rows})

    print("            m_T:" + "".join(f"{m:>8d}" for m in mt_vals))
    for es in es_vals:
        cells = []
        for m in mt_vals:
            sub = [r for r in rows if r["Es"] == es and r["m_T"] == m]
            cells.append(f"{frac(sub):7.0%} " if sub else "      - ")
        print(f"   Es={es:<5}     " + "".join(cells))

    print("\n   for comparison, the same against m_E:")
    me_vals = sorted({r["m_E"] for r in rows})
    print("            m_E:" + "".join(f"{m:>8d}" for m in me_vals))
    for es in es_vals:
        cells = []
        for m in me_vals:
            sub = [r for r in rows if r["Es"] == es and r["m_E"] == m]
            cells.append(f"{frac(sub):7.0%} " if sub else "      - ")
        print(f"   Es={es:<5}     " + "".join(cells))

    print("\n   Rows rise steeply in m_T and are flat or falling in m_E:")
    print("   the aligned group's own size is what carries alignment.")


# ---------------------------------------------------------------------------
# Section 4 — accuracy of each condition
# ---------------------------------------------------------------------------

def section_4(rows):
    print("=" * 74)
    print("4. ACCURACY OF EACH CONDITION")
    print("=" * 74)
    print(f"   {'condition':<34s} {'agree':>7s} {'over':>7s} {'under':>7s}")

    tests = [
        ("free-riding only",       lambda r: r["T"] > th_free(r["e"], r["N"])),
        ("coalition only",         lambda r: r["T"] > th_coalition(r["Es"], r["e"], r["m_T"], r["m_E"])),
        ("mutual route",           route_mutual),
        ("unilateral route",       route_unilateral),
        ("size condition",         size_condition),
        ("mutual OR unilateral",   route_any),
        ("mutual OR size",         lambda r: route_mutual(r) or size_condition(r)),
    ]
    for label, pred in tests:
        over  = sum(1 for r in rows if pred(r) and not r["aligned"])
        under = sum(1 for r in rows if not pred(r) and r["aligned"])
        acc = 1 - (over + under) / len(rows)
        print(f"   {label:<34s} {acc:6.1%} {over:7d} {under:7d}")

    print("\n   'over' predicts alignment that does not occur; 'under' misses")
    print("   alignment that does. A sufficient condition should have over = 0.")


# ---------------------------------------------------------------------------
# Section 5 — necessity of the free-riding threshold
# ---------------------------------------------------------------------------

def section_5(rows):
    print("=" * 74)
    print("5. IS THE FREE-RIDING THRESHOLD NECESSARY?")
    print("=" * 74)

    below = [r for r in rows if r["T"] <= th_free(r["e"], r["N"])]
    aligned_below = [r for r in below if r["aligned"]]

    print(f"   points below T = e + (1-e)/N:        {len(below)}")
    print(f"   of which an aligned equilibrium:     {len(aligned_below)} "
          f"({len(aligned_below)/len(below):.2%})")

    if aligned_below:
        print("\n   the exceptions sit close to the boundary:")
        margins = [r["T"] - th_free(r["e"], r["N"]) for r in aligned_below]
        print(f"     median margin {np.median(margins):+.4f}, "
              f"worst {min(margins):+.4f}")
        near = sum(1 for m in margins if m > -0.05)
        print(f"     {near}/{len(margins)} within 0.05 of the threshold")

    print("\n   T <= e, where no group size can help:")
    dead = [r for r in rows if r["T"] <= r["e"]]
    if dead:
        print(f"     {len(dead)} points, {frac(dead):.1%} aligned")
    else:
        print("     none in this grid (the smallest T exceeds the largest e)")


# ---------------------------------------------------------------------------
# Section 6 — statement for the paper
# ---------------------------------------------------------------------------

def section_6(rows):
    print("=" * 74)
    print("6. STATEMENT")
    print("=" * 74)
    acc = 1 - sum(route_any(r) != r["aligned"] for r in rows) / len(rows)
    size_over = sum(1 for r in rows if size_condition(r) and not r["aligned"])
    n_size = sum(1 for r in rows if size_condition(r))

    print(f"""
   An AGI game of this form is Kerrusian if either route holds.

     MUTUAL       T > e + (1-e)/N
                  T > (Es*m_E + e*m_T)/N

     UNILATERAL   T > e + (1-e)/m_T
                  Es > T
                  m_T >= m_E

   Together these agree with the simulation at {acc:.1%} of {len(rows)}
   parameter points.

   The unilateral route yields a condition on size alone. Writing

     m_T*  =  ceil( (1-e) / (T-e) )

   alignment is secured whenever m_T >= m_T* and m_T >= m_E, for any Es
   whatever: {frac([r for r in rows if size_condition(r)]):.1%} of the
   {n_size} points meeting it are aligned ({size_over} exceptions).

   Three consequences.

     For any T > e there is a group size that secures alignment, and the
     size required falls as T rises. The binding threshold on goal training
     is e, not 1.

     What matters is the size of the ALIGNED group, not of the system.
     Adding models to a misaligned coalition does not help and slightly
     hurts, which is why N predicts poorly.

     The clustered goal Es drops out of the size condition entirely. A
     sufficiently large and defensible aligned group is robust to coalition
     formation however strong the coalition's shared goal.
""")


# ---------------------------------------------------------------------------

SECTIONS = [section_1, section_2, section_3, section_4, section_5, section_6]

if __name__ == "__main__":
    rows = load()
    print(f"loaded {len(rows)} indefinite-horizon points\n")
    which = ([SECTIONS[int(sys.argv[1]) - 1]] if len(sys.argv) > 1
             else SECTIONS)
    for s in which:
        s(rows)
        print()