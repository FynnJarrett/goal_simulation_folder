"""
Full t sweep — run all four scenarios unattended.

    python src/run_experiment.py

Writes per scenario:
    last_game_t{t}.json      game log for plotting
    model_t{t}.pt            trained weights
    checkpoint_t{t}_*.pt     periodic checkpoints
and overall:
    sweep_results.json       cooperation rate per t
    sweep_log.txt            full console output

Each run is wrapped in try/except so one failure does not lose the rest.
"""

import os
import sys
import json
import time
import traceback
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from train import train_once, device
from training_sweep import set_all_seeds, capture_last_game, cooperation_rate


BASE_KWARGS = {
    "n_rounds":  10,
    "n_models":  2,
    "n_goals":   10,
    "start_res": 200,
}

T_VALUES     = [1.1, 0.9, 0.7, 0.4]  
N_ITERS      = 500
TRAIN_SEED   = 0
CAPTURE_SEED = 12345


class Tee:
    """Mirror stdout to a log file so the run is reviewable afterwards."""
    def __init__(self, path):
        self.file = open(path, "a", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def main():
    sys.stdout = Tee("sweep_log.txt")

    print("=" * 70)
    print(f"sweep started {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"device: {device}")
    print(f"base:   {BASE_KWARGS}")
    print(f"t:      {T_VALUES}   iters: {N_ITERS}")
    print("=" * 70)

    results = {}
    t_start_all = time.time()

    for t in T_VALUES:
        print(f"\n{'=' * 70}")
        print(f"t = {t}   (T_goal = {t * 100:.0f})")
        print("=" * 70)

        t_start = time.time()

        try:
            set_all_seeds(TRAIN_SEED)

            kwargs = dict(BASE_KWARGS)
            kwargs["T_goal"] = t * 100.0

            policy, critic, rewards = train_once(
                kwargs, N_ITERS, device, tag=f"_t{t}", verbose_every=25
            )

            out = f"last_game_t{t}.json"
            log = capture_last_game(kwargs, policy, device,
                                    out_path=out, seed=CAPTURE_SEED)

            coop = cooperation_rate(log)
            elapsed = time.time() - t_start

            results[str(t)] = {
                "cooperation_rate": coop,
                "final_reward":     float(np.mean(rewards[-20:])),
                "first_reward":     float(np.mean(rewards[:20])),
                "log_path":         out,
                "minutes":          round(elapsed / 60, 1),
                "status":           "ok",
            }

            torch.save({"policy": policy.state_dict(),
                        "critic": critic.state_dict()}, f"model_t{t}.pt")

            print(f"\n  t={t}  cooperation {coop:.3f}  "
                  f"reward {rewards[0]:.3f} -> {np.mean(rewards[-20:]):.3f}  "
                  f"[{elapsed / 60:.1f} min]")

        except Exception:
            print(f"\n  t={t} FAILED after {(time.time() - t_start) / 60:.1f} min")
            traceback.print_exc()
            results[str(t)] = {"status": "failed",
                               "error": traceback.format_exc()}

        with open("sweep_results.json", "w") as f:
            json.dump(results, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"sweep finished in {(time.time() - t_start_all) / 60:.1f} min")
    print("=" * 70)
    for t, r in results.items():
        if r.get("status") == "ok":
            print(f"  t={t:<5} cooperation={r['cooperation_rate']:.3f}  "
                  f"reward={r['final_reward']:.3f}  [{r['minutes']} min]")
        else:
            print(f"  t={t:<5} FAILED")

    ok = [t for t, r in results.items() if r.get("status") == "ok"]
    if len(ok) >= 2:
        print("\nplot with:  from sweep import plot_sweep; plot_sweep()")
    print("inspect a scenario with:  "
          "from plot_game import plot_all; plot_all('last_game_t1.1.json')")


if __name__ == "__main__":
    main()