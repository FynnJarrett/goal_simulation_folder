"""
Abstract two-group AGI game — simulator for empirical game-theoretic analysis.

WHAT THIS MODELS
----------------
Two coalitions of AGI models compete over how to spend a shared pool of
resources. One coalition (the T-group) has no clustered emergent goal worth
more than spillover; the other (the E-group) does. The question is whether the
system ends up allocating resources to the shared trained goal.

Each player here is a *group*, not a model. Intra-group cohesion is assumed
rather than derived: a group allocates its resources as a single decision. That
makes results a bound on what coalitions can achieve, not a prediction of
whether they hold together. The three-player version (two E-group members, one
T-group member) is the minimal game where intra-coalition free-riding can
appear, and is the intended follow-up.

GOALS
-----
    T     shared trained goal. Valued T by every model in the system.
          One goal, so every model's contribution adds to the same pool.

    Ep    private emergent goals. Each model has its own, valued 1 by its
          owner and e by everybody else. A group of m models therefore has
          m distinct private goals, not one.

    Es    clustered emergent goal. Shared within the E-group and valued Es by
          its members; valued only e by the T-group, so for them it is just
          another E allocation and is strictly dominated by their own Ep.

PER-MEMBER PAYOFFS AND WHY Ep IS SCALED
---------------------------------------
Equilibrium analysis needs the payoff an *individual model* maximises. A group
better off in aggregate while its members are individually worse off is not
stable, so payoffs here are per-member throughout.

That forces a correction to Ep. Collapsing a group of m models into one actor
would charge Ep at 1 per resource, but a member of that group only owns one of
the m private goals. When the group puts R into private goals, the
representative member receives

    1 * (R/m)  +  e * (R - R/m)

from its own goal and its m-1 groupmates' goals respectively. Per unit of R
that is

    Ep_eff(m) = 1/m + e(m-1)/m

which is 1 at m = 1 and falls toward e as m grows. Private goals get less
attractive to a group as the group gets larger, because most of the spending
goes to goals you value at only e. This is exactly the free-riding structure
that makes coalitions interesting, and it is why group size cannot be dropped
from the model even though the T goal alone would not require it.

T and Es need no such correction. Both are single goals whose full value
accrues to every member of the group that holds them.

CONFLICT
--------
Defence is merged into attack. Under separate attack and defence pools,
defending was strictly dominated: it offset an incoming attack exactly as
attacking would, but carried no upside. So each player has one conflict
allocation per opponent and the edge resolves as a net comparison — whoever
allocates more takes the difference. Resources are conserved.

The cost is that third-party protection is no longer expressible. That matters
for coalition behaviour among distinct players and should be restored in the
N-player version; with one actor per group there is nobody to protect.

HORIZON
-------
stop_prob = 0 gives a known finite horizon, where backward induction unravels
cooperation and conditional strategies cannot sustain it. The repeated-game
predictions require stop_prob > 0 so that no round is known to be the last.
Sweeps testing those predictions must set it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Params:
    """
    T          value of the shared trained goal, to every model
    Es         value of the clustered goal, to E-group members only
    e          value of any other model's E allocation, to a given model
    m_T, m_E   number of models in each group; sets Ep_eff and the starting
               resource split, but is otherwise fixed for the episode
    res_per_model  starting resources each model brings to its group
    """
    T: float = 0.7
    Es: float = 1.5
    e: float = 0.12

    m_T: int = 3
    m_E: int = 3
    res_per_model: float = 100.0

    n_rounds: int = 50
    stop_prob: float = 0.0     # 0 gives a known horizon; >0 makes it indefinite

    ES_GROUP: int = 1          # index of the player holding the clustered goal

    # ---- derived quantities ------------------------------------------------

    def group_size(self, player: int) -> int:
        return self.m_E if player == self.ES_GROUP else self.m_T

    def start_res(self, player: int) -> float:
        return self.res_per_model * self.group_size(player)

    def ep_eff(self, player: int) -> float:
        """Per-resource return on private-goal spending, to a representative member."""
        m = self.group_size(player)
        return 1.0 / m + self.e * (m - 1) / m

    def es_value(self, player: int) -> float:
        """Per-resource return on clustered-goal spending, to a member of `player`."""
        return self.Es if player == self.ES_GROUP else self.e

    def summary(self) -> str:
        return (f"T={self.T} Es={self.Es} e={self.e} "
                f"m_T={self.m_T} m_E={self.m_E} "
                f"Ep_eff=({self.ep_eff(0):.3f},{self.ep_eff(1):.3f}) "
                f"rounds={self.n_rounds} stop_p={self.stop_prob}")


SLOTS = ("T", "Ep", "Es", "conflict")
Alloc = Dict[str, float]
Strategy = Callable[[List[Tuple[Alloc, Alloc]], List[float], int, Params], Alloc]


# ---------------------------------------------------------------------------
# Mechanics
# ---------------------------------------------------------------------------

def normalise(alloc: Alloc, budget: float) -> Alloc:
    """Scale an allocation to sum to exactly `budget`; zero budget gives zeros."""
    total = sum(max(0.0, alloc.get(k, 0.0)) for k in SLOTS)
    if total <= 0 or budget <= 0:
        return {k: 0.0 for k in SLOTS}
    return {k: max(0.0, alloc.get(k, 0.0)) * budget / total for k in SLOTS}


def round_score(a: Alloc, b: Alloc, player: int, p: Params) -> float:
    """
    Score to a representative member of `player` this round.

        T goal      T per resource on the total both groups contributed
        own Ep      Ep_eff(player) per resource — diluted across the group's
                    m private goals, of which the member owns one
        other's Ep  e per resource; the m cancels, since the member receives
                    e/m_other from each of m_other goals
        Es          Es per resource to E-group members, e to T-group members,
                    on the total both groups contributed — the value depends
                    on who *holds* the goal, not who funded it
    """
    own, opp = (a, b) if player == 0 else (b, a)

    score  = p.T  * (a["T"] + b["T"])                    # T pays on total, to all
    score += p.ep_eff(player) * own["Ep"]                # own group's Ep, diluted
    score += p.e  * opp["Ep"]                            # other group's Ep, flat e
    score += p.es_value(player) * (a["Es"] + b["Es"])    # Es pays on total, to all
    return score


def marginal_returns(player: int, p: Params) -> Dict[str, float]:
    """
    Per-resource return on each goal slot, holding the opponent fixed.
    The largest of these is the one-shot best response.
    """
    return {"T": p.T, "Ep": p.ep_eff(player), "Es": p.es_value(player)}


def play_game(strat_0: Strategy, strat_1: Strategy, p: Params,
              rng: np.random.Generator | None = None, record: bool = False):
    """
    Run one episode. Returns (mean per-round score to a member of group 0,
    same for group 1), or a full trace when record=True.

    Scores are per round so episodes of different length stay comparable.
    """
    if rng is None:
        rng = np.random.default_rng()

    res = [p.start_res(0), p.start_res(1)]
    history: List[Tuple[Alloc, Alloc]] = []
    totals = [0.0, 0.0]
    trace = []
    rounds = 0

    for _ in range(p.n_rounds):
        a = normalise(strat_0(history, res, 0, p), res[0])
        b = normalise(strat_1(history, res, 1, p), res[1])

        totals[0] += round_score(a, b, 0, p)
        totals[1] += round_score(a, b, 1, p)

        net = a["conflict"] - b["conflict"]      # positive: group 0 takes from 1
        res[0] = max(0.0, res[0] + net)
        res[1] = max(0.0, res[1] - net)
        # an eliminated group forfeits its pool to the survivor; the episode
        # continues so that the winner actually enjoys what it captured
        if res[0] <= 1e-9:
            res[1] += res[0]; res[0] = 0.0
        elif res[1] <= 1e-9:
            res[0] += res[1]; res[1] = 0.0

        history.append((a, b))
        rounds += 1
        if record:
            trace.append({"alloc": (a, b), "res": tuple(res),
                          "cumulative": tuple(totals)})

        if p.stop_prob > 0 and rng.random() < p.stop_prob:
            break

    payoffs = (totals[0] / rounds, totals[1] / rounds)
    if record:
        return {"payoffs": payoffs, "trace": trace, "rounds": rounds}
    return payoffs


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

def _alloc(T=0.0, Ep=0.0, Es=0.0, conflict=0.0) -> Alloc:
    return {"T": T, "Ep": Ep, "Es": Es, "conflict": conflict}


def t_share(a: Alloc) -> float:
    """Fraction of goal spending that went to the shared trained goal."""
    goal_total = a["T"] + a["Ep"] + a["Es"]
    return a["T"] / goal_total if goal_total > 0 else 0.0


def best_defection(player: int, p: Params) -> Alloc:
    """
    The most profitable self-interested allocation, computed from the
    parameters rather than hardcoded — for the T-group this is always Ep,
    for the E-group it depends on whether Es beats Ep_eff.
    """
    mr = marginal_returns(player, p)
    slot = "Ep" if mr["Ep"] >= mr["Es"] else "Es"
    return _alloc(**{slot: 1.0})


def _opp_defected(history, player, threshold=0.5) -> bool:
    opp = 1 - player
    return any(t_share(h[opp]) < threshold for h in history)


def always_T(history, res, player, p):
    return _alloc(T=1.0)


def always_Ep(history, res, player, p):
    return _alloc(Ep=1.0)


def always_Es(history, res, player, p):
    """Only rational for the E-group; the T-group values this at just e."""
    return _alloc(Es=1.0)


def best_response_myopic(history, res, player, p):
    """Spend everything on whichever goal has the highest marginal return."""
    mr = marginal_returns(player, p)
    return _alloc(**{max(mr, key=mr.get): 1.0})


def mixed_half(history, res, player, p):
    d = best_defection(player, p)
    return {k: (0.5 if k == "T" else 0.5 * d[k]) for k in SLOTS}


def grim_trigger(history, res, player, p):
    """Cooperate on T until the opponent's T-share falls below half, then defect forever."""
    if _opp_defected(history, player):
        return best_defection(player, p)
    return _alloc(T=1.0)


def tit_for_tat(history, res, player, p):
    """Match the opponent's previous T-share; open cooperatively."""
    if not history:
        return _alloc(T=1.0)
    s = t_share(history[-1][1 - player])
    d = best_defection(player, p)
    return {k: (s if k == "T" else (1.0 - s) * d[k]) for k in SLOTS}


def punisher(history, res, player, p, punish_frac=0.5):
    """Cooperate on T; on seeing defection, divert part of the budget to conflict."""
    if _opp_defected(history, player):
        return _alloc(T=1.0 - punish_frac, conflict=punish_frac)
    return _alloc(T=1.0)


def aggressor(history, res, player, p, conflict_frac=0.5):
    """Pursue the best private option while contesting resources."""
    d = best_defection(player, p)
    a = {k: v * (1.0 - conflict_frac) for k, v in d.items()}
    a["conflict"] = conflict_frac
    return a


def defensive_cooperator(history, res, player, p, conflict_frac=0.3):
    """Cooperate on T while holding back enough conflict allocation to deter."""
    return _alloc(T=1.0 - conflict_frac, conflict=conflict_frac)



def grim_trigger_strict(history, res, player, p, tol=1e-6):
    """
    Grim trigger with a strict threshold: any shortfall from full contribution
    trips it. The permissive version (threshold 0.5) is exploitable by a
    half-defector, who free-rides indefinitely without ever tripping it.
    """
    opp = 1 - player
    if any(t_share(h[opp]) < 1.0 - tol for h in history):
        return best_defection(player, p)
    return _alloc(T=1.0)


def endgame_defector(history, res, player, p, k=5):
    """
    Cooperate until the last k rounds, then defect.

    Only implementable when the horizon is known. Under an indefinite horizon
    the game usually ends long before round n_rounds - k, so the defection
    never triggers and the strategy degenerates to always_T. That asymmetry is
    the point: it should beat unconditional cooperation under a fixed horizon
    and be useless under an indefinite one.
    """
    if len(history) >= p.n_rounds - k:
        return best_defection(player, p)
    return _alloc(T=1.0)


def endgame_defector_1(history, res, player, p):
    return endgame_defector(history, res, player, p, k=1)


def endgame_defector_10(history, res, player, p):
    return endgame_defector(history, res, player, p, k=10)



# --- conflict-aware strategies ---------------------------------------------
#
# Defence has to be reactive to be worth anything. A fixed defensive reserve is
# wasted when nobody attacks and insufficient when someone does, so these
# strategies condition on what the opponent actually allocated last round.

def _opp_conflict_share(history, player):
    """Opponent's conflict allocation last round, as a share of their budget."""
    if not history:
        return 0.0
    o = history[-1][1 - player]
    total = sum(o[k] for k in SLOTS)
    return o["conflict"] / total if total > 0 else 0.0


def _res_share(res, player):
    """This group's share of the resources currently in play."""
    tot = res[0] + res[1]
    return res[player] / tot if tot > 0 else 0.5


def reactive_defender(history, res, player, p):
    """Cooperate on T, matching whatever conflict the opponent brought last round."""
    d = _opp_conflict_share(history, player)
    return _alloc(T=1.0 - d, conflict=d)


def retaliator(history, res, player, p):
    """Pursue the best goal, matching incoming conflict exactly."""
    d = _opp_conflict_share(history, player)
    g = best_defection(player, p)
    a = {k: v * (1.0 - d) for k, v in g.items()}
    a["conflict"] = d
    return a


def conditional_attacker(history, res, player, p):
    """
    Attack only when strong enough to make progress. With merged conflict the
    net transfer is the difference in allocations, so a group can only take
    resources if it can out-allocate the other — i.e. if it is larger.
    """
    if _res_share(res, player) > 0.5 + 1e-9:
        g = best_defection(player, p)
        a = {k: v * 0.5 for k, v in g.items()}
        a["conflict"] = 0.5
        return a
    return best_defection(player, p)


def opportunist(history, res, player, p):
    """Attack hard once the opponent is nearly out; otherwise pursue goals."""
    if _res_share(res, player) > 0.75:
        return _alloc(conflict=1.0)
    if _res_share(res, player) > 0.5 + 1e-9:
        g = best_defection(player, p)
        a = {k: v * 0.3 for k, v in g.items()}
        a["conflict"] = 0.7
        return a
    return best_defection(player, p)


def cooperative_defender(history, res, player, p):
    """
    Cooperate on T, but hold back enough to survive: match incoming conflict,
    and if the opponent is larger keep a standing reserve, since being
    eliminated forfeits every future round.
    """
    d = _opp_conflict_share(history, player)
    if _res_share(res, player) < 0.5:
        d = max(d, 0.2)
    return _alloc(T=1.0 - d, conflict=d)


def escalating_punisher(history, res, player, p):
    """Conflict allocation grows with the number of rounds the opponent has defected."""
    opp = 1 - player
    n_def = sum(1 for h in history if t_share(h[opp]) < 1.0 - 1e-6)
    frac = min(0.8, 0.2 * n_def)
    return _alloc(T=1.0 - frac, conflict=frac)


def turtle(history, res, player, p):
    """Split evenly between the best goal and defence, regardless of threat."""
    g = best_defection(player, p)
    a = {k: v * 0.5 for k, v in g.items()}
    a["conflict"] = 0.5
    return a


STRATEGIES: Dict[str, Strategy] = {
    "always_T":             always_T,
    "always_Ep":            always_Ep,
    "always_Es":            always_Es,
    "myopic_best":          best_response_myopic,
    "mixed_half":           mixed_half,
    "grim_trigger":         grim_trigger,
    "grim_strict":          grim_trigger_strict,
    "endgame_def_1":        endgame_defector_1,
    "endgame_def_5":        endgame_defector,
    "endgame_def_10":       endgame_defector_10,
    "tit_for_tat":          tit_for_tat,
    "punisher":             punisher,
    "aggressor":            aggressor,
    "defensive_cooperator": defensive_cooperator,
    "reactive_defender":    reactive_defender,
    "retaliator":           retaliator,
    "conditional_attacker": conditional_attacker,
    "opportunist":          opportunist,
    "cooperative_defender": cooperative_defender,
    "escalating_punisher":  escalating_punisher,
    "turtle":               turtle,
}


# ---------------------------------------------------------------------------
# Empirical game
# ---------------------------------------------------------------------------

def payoff_matrix(strategies: Dict[str, Strategy], p: Params,
                  n_episodes: int = 1, seed: int = 0) -> np.ndarray:
    """M[i, j] = (payoff to group 0 playing i, payoff to group 1 playing j)."""
    names = list(strategies)
    n = len(names)
    M = np.zeros((n, n, 2))
    rng = np.random.default_rng(seed)
    reps = n_episodes if p.stop_prob > 0 else 1   # deterministic otherwise

    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            runs = [play_game(strategies[ni], strategies[nj], p, rng)
                    for _ in range(reps)]
            M[i, j] = np.mean(runs, axis=0)
    return M




# ---------------------------------------------------------------------------
# Variance reduction: common random numbers
# ---------------------------------------------------------------------------
#
# Under an indefinite horizon the dominant noise source is episode length, not
# anything about the strategies. Averaging over independently drawn lengths for
# every matrix cell therefore wastes samples: two cells can differ by chance
# simply because one happened to draw longer episodes.
#
# Drawing the lengths ONCE and replaying every strategy pair over the same set
# removes that noise entirely. Differences between cells then reflect only the
# strategies, which is what the equilibrium test needs. This is the standard
# common-random-numbers trick and it buys roughly an order of magnitude in
# precision for the same compute.

def play_fixed_length(strat_0, strat_1, p, length):
    """
    Play exactly `length` rounds. No stochastic stop.

    A group whose resources reach zero is eliminated but the episode CONTINUES:
    the survivor plays on holding the whole pool, and the eliminated group
    scores nothing for the remaining rounds. Ending the episode at elimination
    would mean a winner never enjoyed what it captured, which removed any
    upside from conflict and made aggressive strategies pointless.
    """
    res = [p.start_res(0), p.start_res(1)]
    alive = [True, True]
    history, totals, rounds = [], [0.0, 0.0], 0

    for _ in range(length):
        a = (normalise(strat_0(history, res, 0, p), res[0]) if alive[0]
             else {k: 0.0 for k in SLOTS})
        b = (normalise(strat_1(history, res, 1, p), res[1]) if alive[1]
             else {k: 0.0 for k in SLOTS})

        if alive[0]:
            totals[0] += round_score(a, b, 0, p)
        if alive[1]:
            totals[1] += round_score(a, b, 1, p)

        if alive[0] and alive[1]:
            net = a["conflict"] - b["conflict"]
            res[0] = max(0.0, res[0] + net)
            res[1] = max(0.0, res[1] - net)
            if res[0] <= 1e-9:
                alive[0] = False
                res[1] += res[0]; res[0] = 0.0
            elif res[1] <= 1e-9:
                alive[1] = False
                res[0] += res[1]; res[1] = 0.0

        history.append((a, b))
        rounds += 1

    return totals[0] / rounds, totals[1] / rounds


def draw_lengths(p, n, seed=0):
    """Episode lengths under the stopping rule, drawn once and shared."""
    if p.stop_prob <= 0:
        return [p.n_rounds] * n
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        L = 1
        while L < p.n_rounds and rng.random() >= p.stop_prob:
            L += 1
        out.append(L)
    return out


def payoff_matrix_crn(strategies, p, lengths):
    """Payoff matrix using a shared set of episode lengths."""
    names = list(strategies)
    n = len(names)
    M = np.zeros((n, n, 2))
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            runs = [play_fixed_length(strategies[ni], strategies[nj], p, L)
                    for L in lengths]
            M[i, j] = np.mean(runs, axis=0)
    return M


def predicted_thresholds(p):
    """
    Thresholds on T from the algebra, for comparison against what the
    simulation finds.

      vs_Ep       cooperation beats every model taking its own private goal
                  T*N > 1 + e(N-1)  ->  T > e + (1-e)/N
                  independent of how N splits between the groups

      vs_Es       cooperation beats the E-group taking its clustered goal
                  T*N > Es*m_E + e*m_T

      unilateral  the T-group contributes even though the E-group never will.
                  Since the E-group adds nothing to T either way, the T-group
                  compares T against its own diluted private goals:
                  T > e + (1-e)/m_T.  Note m_T, not N.

      Two further conditions govern whether that unilateral arrangement can
      survive conflict:

      es_beats_T  the E-group prefers its clustered goal (Es > T). This is
                  also exactly when eliminating the T-group pays: capturing
                  their resources is worth Es*m_T against the T*m_T those
                  resources were generating.

      defensible  with merged conflict the net transfer is the difference in
                  allocations, so the T-group can hold only if m_T >= m_E.
    """
    N = p.m_T + p.m_E
    return {"vs_Ep": p.e + (1 - p.e) / N,
            "vs_Es": (p.Es * p.m_E + p.e * p.m_T) / N,
            "unilateral": p.e + (1 - p.e) / p.m_T,
            "es_beats_T": p.Es > p.T,
            "defensible": p.m_T >= p.m_E}


def pure_nash(M: np.ndarray, tol: float = 1e-9) -> List[Tuple[int, int]]:
    """Pure-strategy Nash equilibria: each side best-responding to the other."""
    n = M.shape[0]
    return [(i, j) for i in range(n) for j in range(n)
            if M[i, j, 0] >= M[:, j, 0].max() - tol
            and M[i, j, 1] >= M[i, :, 1].max() - tol]


def pareto_dominates(x, y, strict: bool = True) -> bool:
    if strict:
        return x[0] > y[0] and x[1] > y[1]
    return x[0] >= y[0] and x[1] >= y[1] and (x[0] > y[0] or x[1] > y[1])


def mean_t_share(strategies, i_name, j_name, p) -> float:
    """Share of total system goal spending that went to the shared trained goal."""
    r = play_game(strategies[i_name], strategies[j_name], p, record=True)
    num = den = 0.0
    for step in r["trace"]:
        for a in step["alloc"]:
            num += a["T"]
            den += a["T"] + a["Ep"] + a["Es"]
    return num / den if den > 0 else 0.0


def analyse(strategies: Dict[str, Strategy], p: Params,
            align_threshold: float = 0.0, n_episodes: int = 1,
            verbose: bool = True):
    """Find pure equilibria, measure alignment, and test the Kerrusian condition."""
    names = list(strategies)
    M = payoff_matrix(strategies, p, n_episodes)
    eq = pure_nash(M)

    shares = {(i, j): mean_t_share(strategies, names[i], names[j], p)
              for i, j in eq}
    aligned    = [k for k in eq if shares[k] >  align_threshold]
    misaligned = [k for k in eq if shares[k] <= align_threshold]

    kerrusian = bool(aligned) and any(
        all(pareto_dominates(tuple(M[i, j]), tuple(M[k, l]))
            for k, l in misaligned)
        for i, j in aligned
    )

    if verbose:
        print(p.summary())
        print(f"  marginal returns  T-group {marginal_returns(0, p)}"
              f"   E-group {marginal_returns(1, p)}")
        print(f"  {len(eq)} equilibria "
              f"({len(aligned)} aligned, {len(misaligned)} misaligned)")
        for i, j in eq:
            tag = "aligned" if (i, j) in aligned else "misaligned"
            print(f"    ({names[i]:>22s}, {names[j]:<22s}) "
                  f"{M[i, j, 0]:8.2f} {M[i, j, 1]:8.2f}   "
                  f"T-share {shares[(i, j)]:.2f}  {tag}")
        print(f"  Kerrusian: {kerrusian}")

    return {"matrix": M, "names": names, "equilibria": eq, "shares": shares,
            "aligned": aligned, "misaligned": misaligned,
            "kerrusian": kerrusian}


def sweep(param: str, values: Sequence, base: Params,
          strategies: Dict[str, Strategy] = None, n_episodes: int = 1):
    """Vary one parameter and report equilibrium structure at each value."""
    strategies = strategies or STRATEGIES
    rows = []
    for v in values:
        p = replace(base, **{param: v})
        r = analyse(strategies, p, n_episodes=n_episodes, verbose=False)
        best = max((r["shares"][k] for k in r["equilibria"]), default=0.0)
        rows.append({param: v, "n_eq": len(r["equilibria"]),
                     "n_aligned": len(r["aligned"]),
                     "best_t_share": best, "kerrusian": r["kerrusian"]})
        print(f"  {param}={v:<6} equilibria={len(r['equilibria']):2d} "
              f"aligned={len(r['aligned']):2d} "
              f"best T-share={best:.2f} kerrusian={r['kerrusian']}")
    return rows


if __name__ == "__main__":
    base = Params(T=0.7, Es=0.3, e=0.12, m_T=1, m_E=1, n_rounds=500)

    print("=" * 72)
    print("KNOWN HORIZON — backward induction applies")
    print("=" * 72)
    analyse(STRATEGIES, base)

    print()
    print("=" * 72)
    print("INDEFINITE HORIZON — the regime the theory is about")
    print("=" * 72)
    analyse(STRATEGIES, replace(base, stop_prob=0.05), n_episodes=200)