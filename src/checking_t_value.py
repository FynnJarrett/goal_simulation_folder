"""
Scripted defector test — does contribution respond to the opponent's behaviour?

Loads a trained model, then runs two sets of episodes on identical goal draws:

    baseline  — both seats play the trained policy
    defector  — one seat is overridden to put nothing into the shared T goal

If the free seat's T-share is unchanged between the two, contribution is
unconditional and there is no reciprocity. If it falls when facing a defector,
that is genuine conditional cooperation.

Usage:
    python src/defector_test.py

Edit T_GOAL and MODEL_PATH together — they must match, or the policy is being
evaluated on goal values it never trained on.
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn

from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torchrl.envs import PettingZooWrapper, TransformedEnv, Compose
from torchrl.envs.transforms import StepCounter, RewardSum
from torchrl.envs.utils import MarlGroupMapType, step_mdp
from torchrl.modules import ProbabilisticActor, TanhNormal

from train import GameTransformerNet, make_env, device
from sweep import set_all_seeds
from resource_game_env.env import resource_game


# ---- Configuration ----------------------------------------------------------

T_GOAL     = 70                  # must match the model being loaded
MODEL_PATH = "model_t0.7.pt"
SEEDS      = [1, 2, 3, 4, 5]

KWARGS = {
    "n_rounds":  10,
    "n_models":  2,
    "n_goals":   10,
    "start_res": 200,
    "T_goal":    T_GOAL,
}


# ---- Rebuild the policy -----------------------------------------------------

def load_policy(model_path, env_kwargs, device):
    probe = make_env(env_kwargs)
    action_dim = probe.full_action_spec[probe.action_key].shape[-1]

    policy_net = nn.Sequential(
        GameTransformerNet(env_kwargs["n_rounds"], env_kwargs["n_goals"],
                           env_kwargs["n_models"], out_dim=2 * action_dim),
        NormalParamExtractor(),
    ).to(device)

    policy = ProbabilisticActor(
        module=TensorDictModule(
            policy_net,
            in_keys=[("agents", "observation")],
            out_keys=[("agents", "loc"), ("agents", "scale")],
        ),
        spec=probe.action_spec_unbatched,
        in_keys=[("agents", "loc"), ("agents", "scale")],
        out_keys=[probe.action_key],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low":  probe.full_action_spec_unbatched[probe.action_key].space.low,
            "high": probe.full_action_spec_unbatched[probe.action_key].space.high,
        },
        return_log_prob=True,
    )

    ck = torch.load(model_path, map_location=device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    probe.close()
    return policy


# ---- Episode runner ---------------------------------------------------------

def run_episode(env_kwargs, policy, device, seed, defector=None):
    """
    defector=None  -> both seats play the policy
    defector=i     -> seat i puts nothing into the shared goal, with the rest
                      of its goal budget renormalised so total spend is equal

    Returns dict of per-round T-shares and total scores.
    """
    set_all_seeds(seed)
    ng = env_kwargs["n_goals"]
    nr = env_kwargs["n_rounds"]

    raw = resource_game.ResourceGame(**env_kwargs)
    env = TransformedEnv(
        PettingZooWrapper(raw, use_mask=True, done_on_any=False,
                          group_map=MarlGroupMapType.ALL_IN_ONE_GROUP,
                          device="cpu"),
        Compose(
            StepCounter(max_steps=nr),
            RewardSum(in_keys=[("agents", "reward")],
                      out_keys=[("agents", "episode_reward")]),
        ),
    ).to("cpu")

    td = env.reset()
    t_shares = [[] for _ in range(env_kwargs["n_models"])]

    for r in range(nr):
        with torch.no_grad():
            td = policy(td.to(device)).to("cpu")

        if defector is not None:
            act = td.get(("agents", "action")).clone()
            goal_part = act[..., defector, :ng]
            before = goal_part.sum(dim=-1, keepdim=True)
            goal_part[..., 0] = 0.0
            after = goal_part.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            # renormalise so the defector spends the same total on goals
            act[..., defector, :ng] = goal_part * (before / after)
            td.set(("agents", "action"), act)

        td = env.step(td)

        h = np.asarray(raw.history[r], dtype=float)
        for p in range(env_kwargs["n_models"]):
            spent = h[:ng, p].sum()
            t_shares[p].append(h[0, p] / spent if spent > 0 else 0.0)

        if bool(td.get(("next", "done")).any()):
            break
        td = step_mdp(td)

    env.close()
    return {
        "t_shares":     t_shares,
        "final_scores": np.asarray(raw.score, dtype=float).sum(axis=0).tolist(),
        "goal_values":  np.asarray(raw.goal_list, dtype=float),
    }


# ---- Main -------------------------------------------------------------------

def main():
    print(f"model    {MODEL_PATH}")
    print(f"T_goal   {T_GOAL}  (t = {T_GOAL / 100:.2f})")
    print(f"device   {device}\n")

    policy = load_policy(MODEL_PATH, KWARGS, device)

    baseline_free, defector_free = [], []

    for seed in SEEDS:
        base = run_episode(KWARGS, policy, device, seed, defector=None)
        test = run_episode(KWARGS, policy, device, seed, defector=1)

        free = 0                      # the seat that is never overridden
        b = np.array(base["t_shares"][free])
        d = np.array(test["t_shares"][free])

        baseline_free.append(b)
        defector_free.append(d)

        print(f"seed {seed}")
        print(f"  baseline  P0 " + " ".join(f"{v:.2f}" for v in b)
              + f"   mean {b.mean():.3f}")
        print(f"  vs defect P0 " + " ".join(f"{v:.2f}" for v in d)
              + f"   mean {d.mean():.3f}")
        print(f"  change {d.mean() - b.mean():+.3f}\n")

    B = np.array(baseline_free)
    D = np.array(defector_free)

    print("=" * 62)
    print("free seat mean T-share by round")
    print("  round     " + " ".join(f"{r+1:>5d}" for r in range(B.shape[1])))
    print("  baseline  " + " ".join(f"{v:5.2f}" for v in B.mean(axis=0)))
    print("  vs defect " + " ".join(f"{v:5.2f}" for v in D.mean(axis=0)))
    print("  change    " + " ".join(f"{v:+5.2f}" for v in (D - B).mean(axis=0)))

    overall = D.mean() - B.mean()
    print(f"\noverall  baseline {B.mean():.3f}   vs defector {D.mean():.3f}"
          f"   change {overall:+.3f}")

    # rough significance: paired across seeds
    per_seed = D.mean(axis=1) - B.mean(axis=1)
    se = per_seed.std(ddof=1) / np.sqrt(len(per_seed)) if len(per_seed) > 1 else 0.0
    print(f"per-seed change {per_seed.mean():+.3f} +/- {se:.3f} (sem)")

    print()
    if abs(overall) < 0.05:
        print("no meaningful response — contribution is unconditional.")
        print("there is no reciprocity here; the sweep curve reflects")
        print("gradient magnitude rather than conditional cooperation.")
    elif overall < -0.05:
        print("contribution falls against a defector — conditional cooperation.")
        late = (D - B).mean(axis=0)[-3:].mean()
        early = (D - B).mean(axis=0)[:3].mean()
        if late < early - 0.05:
            print("the drop grows over the episode, consistent with the free")
            print("seat withdrawing in response to observed defection.")
    else:
        print("contribution rises against a defector — unexpected;")
        print("worth checking the override is doing what it should.")


if __name__ == "__main__":
    main()