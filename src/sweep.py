"""
Sweep driver for the shared-T-goal cooperation experiment.

Trains one model per t value and writes a separate, seed-matched
last_game_t{t}.json for each so the plots are directly comparable.

Assumes train.py exposes its setup as a function. If yours is still a flat
script, wrap everything from `base_env = ...` down to the end of the training
loop in `def train_once(kwargs, n_iters): ... return policy, critic, rewards`.
"""

import json
import random as rd

import numpy as np
import torch


# ─────────────────────────────────────────────────────────────────────────────
# Seeding
# ─────────────────────────────────────────────────────────────────────────────
def set_all_seeds(seed: int):
    """Seed every RNG the game and the networks touch."""
    rd.seed(seed)
    np.random.seed(seed)          # scipy .rvs() draws from this
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# Capture — seeded, one file per scenario
# ─────────────────────────────────────────────────────────────────────────────
def capture_last_game(env_kwargs, policy, device,
                      out_path="last_game.json", seed=None):
    """
    Same as before, with two additions:
      out_path — write somewhere other than last_game.json
      seed     — fix the goal draw so scenarios are comparable

    Seed the RNG BEFORE constructing the env, because ResourceGame.reset()
    calls goal_list(), which pulls from numpy's global RNG.
    """
    from torchrl.envs import PettingZooWrapper, TransformedEnv, Compose
    from torchrl.envs.transforms import StepCounter, RewardSum
    from torchrl.envs.utils import MarlGroupMapType, step_mdp
    from resource_game_env.env import resource_game

    if seed is not None:
        set_all_seeds(seed)

    n  = env_kwargs["n_models"]
    ng = env_kwargs["n_goals"]
    nr = env_kwargs["n_rounds"]

    raw_env = resource_game.ResourceGame(**env_kwargs)
    wrapped = PettingZooWrapper(
        raw_env, use_mask=True, done_on_any=False,
        group_map=MarlGroupMapType.ALL_IN_ONE_GROUP, device="cpu",
    )
    wrapped = TransformedEnv(wrapped, Compose(
        StepCounter(max_steps=nr),
        RewardSum(in_keys=[wrapped.reward_key],
                  out_keys=[("agents", "episode_reward")]),
    )).to("cpu")

    td = wrapped.reset()

    log = {
        "n_rounds": nr, "n_models": n, "n_goals": ng,
        "start_res": float(env_kwargs["start_res"]),
        "t_value": float(env_kwargs.get("T_goal", float("nan"))) / 100.0,
        "seed": seed,
        "goal_values": np.asarray(raw_env.goal_list, dtype=float).tolist(),
        "scores": [], "cumulative_scores": [], "resources": [],
        "goal_allocs": [], "attack_allocs": [], "defend_allocs": [],
        "net_losses": [], "spoils": [], "alive": [], "eliminations": {},
    }

    alive_prev = {str(i) for i in range(n)}

    for r in range(nr):
        with torch.no_grad():
            td = policy(td.to(device)).to("cpu")
        td = wrapped.step(td)

        slice_r = np.asarray(raw_env.history[r], dtype=float)
        log["goal_allocs"].append(
            [slice_r[:ng, p].tolist() for p in range(n)])
        log["attack_allocs"].append(
            [slice_r[ng:ng + n, p].tolist() for p in range(n)])
        log["defend_allocs"].append(
            [slice_r[ng + n:ng + 2 * n, p].tolist() for p in range(n)])

        log["scores"].append(np.asarray(raw_env.score[r], dtype=float).tolist())
        log["cumulative_scores"].append(
            np.asarray(raw_env.score[:r + 1], dtype=float).sum(axis=0).tolist())

        resources_r = np.asarray(raw_env.model_res, dtype=float)
        log["resources"].append(resources_r.tolist())

        net_losses = np.asarray(raw_env.conflict_list, dtype=float).reshape(-1)
        if net_losses.size != n:
            net_losses = np.zeros(n)
        log["net_losses"].append(net_losses.tolist())

        spoils = np.asarray(raw_env.conflict_spoils, dtype=float)
        if spoils.shape != (n, n):
            spoils = np.zeros((n, n))
        log["spoils"].append(spoils.tolist())

        alive_now = {str(i) for i in range(n) if resources_r[i] > 0}
        log["alive"].append([bool(resources_r[i] > 0) for i in range(n)])
        newly_out = sorted(alive_prev - alive_now)
        if newly_out:
            log["eliminations"][str(r)] = newly_out
        alive_prev = alive_now

        if bool(td.get(("next", "done")).any()):
            for _ in range(r + 1, nr):
                log["goal_allocs"].append([[0.0] * ng for _ in range(n)])
                log["attack_allocs"].append([[0.0] * n for _ in range(n)])
                log["defend_allocs"].append([[0.0] * n for _ in range(n)])
                log["scores"].append([0.0] * n)
                log["cumulative_scores"].append(log["cumulative_scores"][-1])
                log["resources"].append(resources_r.tolist())
                log["net_losses"].append([0.0] * n)
                log["spoils"].append([[0.0] * n for _ in range(n)])
                log["alive"].append(log["alive"][-1])
            break

        td = step_mdp(td)

    with open(out_path, "w") as f:
        json.dump(log, f)
    print(f"  saved {out_path}")
    return log


# ─────────────────────────────────────────────────────────────────────────────
# Cooperation metric
# ─────────────────────────────────────────────────────────────────────────────
def cooperation_rate(log, n_t_goals=1):
    """Mean share of each player's goal budget going to the shared T goal(s)."""
    ga = np.array(log["goal_allocs"])          # (rounds, players, goals)
    shares = []
    for r in range(log["n_rounds"]):
        for p in range(log["n_models"]):
            spent = ga[r, p].sum()
            if spent > 0:
                shares.append(ga[r, p, :n_t_goals].sum() / spent)
    return float(np.mean(shares)) if shares else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Sweep
# ─────────────────────────────────────────────────────────────────────────────
def run_sweep(train_once, base_kwargs, t_values=(0.4, 0.7, 0.9, 1.1),
              n_iters=500, train_seed=0, capture_seed=12345, device="cuda"):
    """
    train_once(kwargs, n_iters, device) -> (policy, critic, reward_history)

    train_seed   — same for every run, so networks start identically
    capture_seed — same for every run, so the displayed game has identical
                   goal values across scenarios
    """
    results = {}

    for t in t_values:
        print(f"\n=== t = {t} " + "=" * 40)
        set_all_seeds(train_seed)

        kwargs = dict(base_kwargs)
        kwargs["T_goal"] = t * 100.0

        policy, critic, reward_history = train_once(kwargs, n_iters, device)

        out = f"last_game_t{t}.json"
        log = capture_last_game(kwargs, policy, device,
                               out_path=out, seed=capture_seed)

        coop = cooperation_rate(log)
        results[t] = {
            "cooperation_rate": coop,
            "final_reward": float(np.mean(reward_history[-20:])),
            "log_path": out,
        }
        print(f"  cooperation rate: {coop:.3f}")

        torch.save({"policy": policy.state_dict(),
                    "critic": critic.state_dict()}, f"model_t{t}.pt")

    with open("sweep_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== summary " + "=" * 40)
    for t, r in results.items():
        print(f"  t={t:<5} cooperation={r['cooperation_rate']:.3f}  "
              f"reward={r['final_reward']:.3f}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
def plot_sweep(results_path="sweep_results.json"):
    import matplotlib.pyplot as plt

    with open(results_path) as f:
        results = json.load(f)

    ts    = sorted(float(k) for k in results)
    coops = [results[str(t)]["cooperation_rate"] for t in ts]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, coops, color='#2a78d6', lw=2, marker='o', ms=6)
    ax.axvline(1.0, color='#e34948', lw=1.5, ls='--')
    ax.text(1.02, 0.05, 'one-shot threshold', fontsize=9, color='#e34948')
    ax.set_xlabel("T-goal value t  (relative to best E goal)")
    ax.set_ylabel("Share of goal budget on shared T goal")
    ax.set_title("Cooperation against T-goal value", fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()
    return fig
