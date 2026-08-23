import os
import sys
import json

import torch
import torch.nn as nn
import numpy as np
from functools import partial

from tensordict.nn import set_composite_lp_aggregate, TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor

from torchrl.collectors import Collector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import TransformedEnv, PettingZooWrapper, Compose, ParallelEnv
from torchrl.envs.utils import MarlGroupMapType, step_mdp
from torchrl.envs.transforms import StepCounter, RewardSum
from torchrl.modules import ProbabilisticActor, TanhNormal
from torchrl.objectives import ClipPPOLoss, ValueEstimators

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resource_game_env.env import resource_game

from matplotlib import pyplot as plt
from tqdm import tqdm

torch.set_default_device('cpu')
set_composite_lp_aggregate(False).set()

# ---- Devices ----------------------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# ---- Hyperparameters --------------------------------------------------------

FRAMES_PER_BATCH = 1600
NUM_EPOCHS       = 10
MINIBATCH_SIZE   = 320
LR               = 2e-5
MAX_GRAD_NORM    = 1.0

CLIP_EPSILON = 0.2
GAMMA        = 0.99
LMBDA        = 0.7
ENTROPY_EPS  = 1e-4

N_PARALLEL_ENVS = 12

EMBED_DIM = 64
NUM_CELLS = 128
N_HEADS   = 4
N_LAYERS  = 2
CTX_DIM   = 64


# ---- Environment factory ----------------------------------------------------
# Must be module-level and take kwargs explicitly: ParallelEnv pickles this to
# send to worker processes, and closures are not picklable on Windows spawn.

def make_env(env_kwargs):
    base = PettingZooWrapper(
        resource_game.ResourceGame(**env_kwargs),
        use_mask=True,
        done_on_any=False,
        group_map=MarlGroupMapType.ALL_IN_ONE_GROUP,
        device='cpu',
    )
    return TransformedEnv(
        base,
        Compose(
            StepCounter(max_steps=env_kwargs['n_rounds']),
            RewardSum(in_keys=[base.reward_key],
                      out_keys=[('agents', 'episode_reward')]),
        ),
    ).to('cpu')


# ---- Architecture -----------------------------------------------------------

class BlockMLPEncoder(nn.Module):
    def __init__(self, n_goals, n_models, embed_dim=64):
        super().__init__()
        self.n_goals   = n_goals
        self.n_models  = n_models
        self.embed_dim = embed_dim

        t_goals = n_goals // 10
        e_goals = n_goals - t_goals

        self.t_goal_encoder = nn.Linear(t_goals,  16)
        self.e_goal_encoder = nn.Linear(e_goals,  32)
        self.attack_encoder = nn.Linear(n_models, 16)
        self.defend_encoder = nn.Linear(n_models, 16)

        self.round_encoder = nn.Sequential(
            nn.Linear(16 + 32 + 16 + 16, embed_dim),
            nn.Tanh(),
        )

    def forward(self, x):
        t_goals = self.n_goals // 10

        t_block   = x[..., :t_goals]
        e_block   = x[..., t_goals:self.n_goals]
        atk_block = x[..., self.n_goals:self.n_goals + self.n_models]
        def_block = x[..., self.n_goals + self.n_models:]

        combined = torch.cat([
            torch.tanh(self.t_goal_encoder(t_block)),
            torch.tanh(self.e_goal_encoder(e_block)),
            torch.tanh(self.attack_encoder(atk_block)),
            torch.tanh(self.defend_encoder(def_block)),
        ], dim=-1)
        return self.round_encoder(combined)


class GameTransformerNet(nn.Module):
    def __init__(self, n_rounds, n_goals, n_models, out_dim,
                 embed_dim=EMBED_DIM, num_cells=NUM_CELLS,
                 n_heads=N_HEADS, n_layers=N_LAYERS, ctx_dim=CTX_DIM):
        super().__init__()

        self.n_rounds  = n_rounds
        self.n_goals   = n_goals
        self.n_models  = n_models
        self.embed_dim = embed_dim
        self.slice_len = n_goals + n_models * 2

        self.block_encoder = BlockMLPEncoder(n_goals, n_models, embed_dim)
        self.round_pos     = nn.Embedding(n_rounds, embed_dim)
        self.player_pos    = nn.Embedding(n_models, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=num_cells,
            dropout=0.0, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.context_encoder = nn.Sequential(
            nn.Linear(n_goals + 2, ctx_dim), nn.Tanh(),
            nn.Linear(ctx_dim, ctx_dim),     nn.Tanh(),
        )

        self.head = nn.Sequential(
            nn.Linear(embed_dim + ctx_dim, num_cells), nn.Tanh(),
            nn.Linear(num_cells, out_dim),
        )

    def forward(self, observation):
        batch_dims = list(observation.shape[:-1])
        B = int(np.prod(batch_dims)) if batch_dims else 1
        obs = observation.reshape(B, -1)

        hist_len     = self.n_rounds * self.slice_len * self.n_models
        history_flat = obs[:, :hist_len]
        rest         = obs[:, hist_len:]
        goal_values  = rest[:, :self.n_goals]
        round_frac   = rest[:, self.n_goals:self.n_goals + 1]
        resources    = rest[:, self.n_goals + 1:self.n_goals + 2]

        history = history_flat.reshape(B, self.n_rounds, self.slice_len, self.n_models)
        hist    = history.permute(0, 1, 3, 2)
        tokens  = self.block_encoder(hist)

        round_idx  = torch.arange(self.n_rounds, device=obs.device)
        player_idx = torch.arange(self.n_models, device=obs.device)
        tokens = tokens + self.round_pos(round_idx)[None, :, None, :]
        tokens = tokens + self.player_pos(player_idx)[None, None, :, :]

        seq_len = self.n_rounds * self.n_models
        seq     = tokens.reshape(B, seq_len, self.embed_dim)

        alloc_sums = hist.reshape(B, seq_len, self.slice_len).abs().sum(-1)
        pad_mask   = alloc_sums == 0

        encoded = self.transformer(seq, src_key_padding_mask=pad_mask)

        valid  = (~pad_mask).float().unsqueeze(-1)
        pooled = (encoded * valid).sum(1) / valid.sum(1).clamp(min=1.0)

        ctx      = self.context_encoder(
            torch.cat([goal_values, round_frac, resources], dim=-1))
        combined = torch.cat([pooled, ctx], dim=-1)

        out = self.head(combined)
        if batch_dims:
            out = out.reshape(*batch_dims, -1)
        return out


# ---- Training ---------------------------------------------------------------

def train_once(env_kwargs, n_iters, device, tag="", verbose_every=10):
    """
    Returns (policy, critic, episode_reward_mean_list).
    tag is appended to checkpoint filenames so sweep runs do not overwrite.
    """
    env = ParallelEnv(N_PARALLEL_ENVS, partial(make_env, env_kwargs), device='cpu')

    n_rounds   = env_kwargs['n_rounds']
    n_models   = env_kwargs['n_models']
    n_goals    = env_kwargs['n_goals']
    action_dim = env.full_action_spec[env.action_key].shape[-1]

    policy_net = nn.Sequential(
        GameTransformerNet(n_rounds, n_goals, n_models, out_dim=2 * action_dim),
        NormalParamExtractor(),
    ).to(device)

    policy = ProbabilisticActor(
        module=TensorDictModule(
            policy_net,
            in_keys=[("agents", "observation")],
            out_keys=[("agents", "loc"), ("agents", "scale")],
        ),
        spec=env.action_spec_unbatched,
        in_keys=[("agents", "loc"), ("agents", "scale")],
        out_keys=[env.action_key],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low":  env.full_action_spec_unbatched[env.action_key].space.low,
            "high": env.full_action_spec_unbatched[env.action_key].space.high,
        },
        return_log_prob=True,
    )

    critic_net = GameTransformerNet(n_rounds, n_goals, n_models, out_dim=1).to(device)
    critic = TensorDictModule(
        critic_net,
        in_keys=[("agents", "observation")],
        out_keys=[("agents", "state_value")],
    )

    collector = Collector(
        env, policy,
        device=device, storing_device=device, env_device='cpu',
        frames_per_batch=FRAMES_PER_BATCH,
        total_frames=FRAMES_PER_BATCH * n_iters,
    )

    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(FRAMES_PER_BATCH, device=device),
        sampler=SamplerWithoutReplacement(),
        batch_size=MINIBATCH_SIZE,
    )

    loss_module = ClipPPOLoss(
        actor_network=policy,
        critic_network=critic,
        clip_epsilon=CLIP_EPSILON,
        entropy_coeff=ENTROPY_EPS,
        critic_coeff=1.0,
        normalize_advantage=True,
    )
    loss_module.set_keys(
        reward=env.reward_key,
        action=env.action_key,
        value=("agents", "state_value"),
        done=("agents", "done"),
        terminated=("agents", "terminated"),
    )
    loss_module.make_value_estimator(ValueEstimators.GAE, gamma=GAMMA, lmbda=LMBDA)
    GAE = loss_module.value_estimator

    optim = torch.optim.Adam(loss_module.parameters(), LR)

    pbar = tqdm(total=n_iters, desc="episode_reward_mean = 0")
    episode_reward_mean_list = []
    it = 0

    for tensordict_data in collector:
        tensordict_data.set(
            ("next", "agents", "done"),
            tensordict_data.get(("next", "done")).unsqueeze(-1)
            .expand(tensordict_data.get_item_shape(("next", env.reward_key))),
        )
        tensordict_data.set(
            ("next", "agents", "terminated"),
            tensordict_data.get(("next", "terminated")).unsqueeze(-1)
            .expand(tensordict_data.get_item_shape(("next", env.reward_key))),
        )

        with torch.no_grad():
            GAE(tensordict_data,
                params=loss_module.critic_network_params,
                target_params=loss_module.target_critic_network_params)

        replay_buffer.extend(tensordict_data.reshape(-1))

        for _ in range(NUM_EPOCHS):
            for _ in range(FRAMES_PER_BATCH // MINIBATCH_SIZE):
                subdata   = replay_buffer.sample()
                loss_vals = loss_module(subdata)

                loss_value = (loss_vals["loss_objective"]
                              + loss_vals["loss_critic"]
                              + loss_vals["loss_entropy"])
                loss_value.backward()

                torch.nn.utils.clip_grad_norm_(policy_net[0].block_encoder.parameters(),   MAX_GRAD_NORM)
                torch.nn.utils.clip_grad_norm_(policy_net[0].transformer.parameters(),     MAX_GRAD_NORM)
                torch.nn.utils.clip_grad_norm_(policy_net[0].context_encoder.parameters(), MAX_GRAD_NORM)
                torch.nn.utils.clip_grad_norm_(policy_net[0].head.parameters(),            MAX_GRAD_NORM)
                torch.nn.utils.clip_grad_norm_(critic_net.parameters(),                    MAX_GRAD_NORM)

                optim.step()
                optim.zero_grad()

        collector.update_policy_weights_()

        done = tensordict_data.get(("next", "agents", "done"))
        episode_reward_mean = (
            tensordict_data.get(("next", "agents", "episode_reward"))[done].mean().item()
        )
        episode_reward_mean_list.append(episode_reward_mean)

        if verbose_every and (it % verbose_every == 0):
            reward = tensordict_data.get(("next", "agents", "reward"))
            print(f"  it {it:4d}  reward mean {reward.mean():.4f}  "
                  f"std {reward.std():.4f}  episode {episode_reward_mean:.3f}")

        if (it + 1) % 100 == 0:
            torch.save({
                'policy': policy.state_dict(),
                'critic': critic.state_dict(),
                'optim':  optim.state_dict(),
                'rewards': episode_reward_mean_list,
                'iteration': it + 1,
            }, f'checkpoint{tag}_{it+1}.pt')

        pbar.set_description(f"episode_reward_mean = {episode_reward_mean:.3f}", refresh=False)
        pbar.update()
        it += 1

    pbar.close()
    collector.shutdown()
    if not env.is_closed:
        env.close()

    return policy, critic, episode_reward_mean_list


# ---- Standalone single run --------------------------------------------------

if __name__ == '__main__':
    print(f"Using device: {device}")


    kwargs = {"n_rounds": 10, "n_models": 2, "n_goals": 10,
              "start_res": 200, "T_goal": 90}

    policy, critic, rewards = train_once(kwargs, n_iters=1500, device=device)

    from training_sweep import capture_last_game, cooperation_rate
    log = capture_last_game(kwargs, policy, device,
                            out_path="last_game.json", seed=12345)
    print(f"cooperation rate: {cooperation_rate(log):.3f}")

    plt.plot(rewards)
    plt.xlabel("Training iterations")
    plt.ylabel("Reward")
    plt.title("Episode reward mean")
    plt.show()