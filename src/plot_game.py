import json
import numpy as np
import matplotlib.pyplot as plt

_COLORS = [
    '#378ADD', '#1D9E75', '#D85A30', '#9B59B6', '#BA7517',
    '#A32D2D', '#0F6E56', '#185FA5', '#639922', '#533AB7',
]


def _c(log):
    return [_COLORS[i % len(_COLORS)] for i in range(log['n_models'])]


def _l(log):
    return [f'Player {i}' for i in range(log['n_models'])]


def load(path="last_game_t0.9.json"):
    with open(path) as f:
        return json.load(f)


# 1. Scores and resources over time
def fig_scores_and_resources(log):
    nr, n  = log["n_rounds"], log["n_models"]
    rounds = np.arange(1, nr + 1)
    cum    = np.array(log["cumulative_scores"])
    res    = np.array(log["resources"])
    elims  = {int(k): v for k, v in log["eliminations"].items()}
    colors, labels = _c(log), _l(log)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Cumulative score and resources over time", fontsize=13, fontweight='bold')

    for i in range(n):
        elim_round = next((r for r, ps in elims.items() if str(i) in ps), None)
        ls    = '--' if elim_round is not None else '-'
        label = labels[i] + (f' (out r{elim_round + 1})' if elim_round is not None else '')
        ax1.plot(rounds, cum[:, i], color=colors[i], lw=2, ls=ls, label=label, marker='o', ms=3)
        ax2.plot(rounds, res[:, i], color=colors[i], lw=2, ls=ls, label=label, marker='o', ms=3)

    for r, ps in elims.items():
        for p in ps:
            for ax in (ax1, ax2):
                ax.axvline(r + 1, color=colors[int(p)], alpha=0.25, lw=1.5, ls=':')

    ax1.set_title("Cumulative score"); ax1.set_xlabel("Round"); ax1.set_ylabel("Score")
    ax2.set_title("Resources (after conflict)"); ax2.set_xlabel("Round"); ax2.set_ylabel("Resources")
    ax2.axhline(0, color='#999999', lw=0.8)
    for ax in (ax1, ax2):
        ax.legend(fontsize=8); ax.grid(alpha=0.2)
    plt.tight_layout()
    return fig


# 2. Goal allocation heatmaps, round by round
def fig_goal_allocation_heatmaps(log):
    nr, n, ng   = log["n_rounds"], log["n_models"], log["n_goals"]
    goal_allocs = np.array(log["goal_allocs"])
    goal_values = np.array(log["goal_values"])
    colors, labels = _c(log), _l(log)

    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 7), squeeze=False)
    fig.suptitle("Goal allocation per round, against private goal values",
                 fontsize=13, fontweight='bold')

    for i in range(n):
        mat = goal_allocs[:, i, :].T
        im = axes[0, i].imshow(mat, aspect='auto', cmap='Blues',
                               extent=[0.5, nr + 0.5, ng - 0.5, -0.5])
        axes[0, i].set_title(labels[i], color=colors[i], fontweight='bold')
        axes[0, i].set_xlabel("Round")
        if i == 0:
            axes[0, i].set_ylabel("Goal index")
        plt.colorbar(im, ax=axes[0, i], shrink=0.75, label='Budget share')

        gv  = goal_values[:, i]
        top = int(gv.argmax())
        bar_colors = ['#cccccc'] * ng
        bar_colors[top] = colors[i]
        axes[1, i].barh(range(ng), gv, color=bar_colors, height=0.75)
        axes[1, i].invert_yaxis()
        axes[1, i].set_xlabel("Goal value")
        if i == 0:
            axes[1, i].set_ylabel("Goal index")
        axes[1, i].set_title(f"Goal values (best = {top})", fontsize=10)
        axes[1, i].grid(axis='x', alpha=0.2)

    plt.tight_layout()
    return fig


# 3. Budget split per round
def fig_budget_split_per_round(log):
    nr, n  = log["n_rounds"], log["n_models"]
    rounds = np.arange(1, nr + 1)
    goals  = np.array(log["goal_allocs"]).sum(axis=2)
    attack = np.array(log["attack_allocs"]).sum(axis=2)
    defend = np.array(log["defend_allocs"]).sum(axis=2)
    colors, labels = _c(log), _l(log)

    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)
    fig.suptitle("Budget split each round", fontsize=13, fontweight='bold')

    for i in range(n):
        ax = axes[i // ncols, i % ncols]
        total = goals[:, i] + attack[:, i] + defend[:, i]
        total = np.where(total > 0, total, 1.0)
        ax.stackplot(rounds,
                     goals[:, i] / total, attack[:, i] / total, defend[:, i] / total,
                     labels=['goals', 'attack', 'defend'],
                     colors=[colors[i], '#E24B4A', '#85B7EB'], alpha=0.9)
        ax.set_title(labels[i], color=colors[i], fontweight='bold', fontsize=10)
        ax.set_xlim(1, nr); ax.set_ylim(0, 1)
        ax.set_xlabel("Round")
        if i % ncols == 0:
            ax.set_ylabel("Share of budget")
        if i == 0:
            ax.legend(fontsize=8, loc='lower left')

    for j in range(n, nrows * ncols):
        axes[j // ncols, j % ncols].axis('off')

    plt.tight_layout()
    return fig


# 4. Attack flows per round
def fig_attack_flows_per_round(log):
    nr, n  = log["n_rounds"], log["n_models"]
    attack = np.array(log["attack_allocs"])
    short  = [f'P{i}' for i in range(n)]
    vmax   = attack.max() if attack.max() > 0 else 1.0

    ncols = min(nr, 5)
    nrows = int(np.ceil(nr / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.6 * nrows), squeeze=False)
    fig.suptitle("Attack allocation each round  (row = attacker, column = target)",
                 fontsize=13, fontweight='bold')

    for r in range(nr):
        ax = axes[r // ncols, r % ncols]
        ax.imshow(attack[r], cmap='Reds', vmin=0, vmax=vmax, aspect='equal')
        ax.set_title(f"Round {r + 1}", fontsize=9)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(short, fontsize=7); ax.set_yticklabels(short, fontsize=7)

    for j in range(nr, nrows * ncols):
        axes[j // ncols, j % ncols].axis('off')

    plt.tight_layout()
    return fig


# 5. Conflict outcomes
def fig_conflict_outcomes(log):
    nr, n  = log["n_rounds"], log["n_models"]
    rounds = np.arange(1, nr + 1)
    losses = np.array(log["net_losses"])
    res    = np.array(log["resources"])
    deltas = np.diff(np.vstack([res[0:1], res]), axis=0)
    colors, labels = _c(log), _l(log)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Conflict outcomes per round", fontsize=13, fontweight='bold')

    width = 0.8 / n
    for i in range(n):
        ax1.bar(rounds + (i - n / 2) * width, losses[:, i], width=width,
                color=colors[i], label=labels[i])
    ax1.set_title("Resources lost to attackers")
    ax1.set_xlabel("Round"); ax1.set_ylabel("Net loss")
    ax1.grid(axis='y', alpha=0.2); ax1.legend(fontsize=7, ncol=2)

    for i in range(n):
        ax2.plot(rounds, deltas[:, i], color=colors[i], lw=2, marker='o', ms=3, label=labels[i])
    ax2.axhline(0, color='#999999', lw=0.8)
    ax2.set_title("Net change in resources")
    ax2.set_xlabel("Round"); ax2.set_ylabel("Change in resources")
    ax2.grid(alpha=0.2); ax2.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    return fig


# 6. Allocation quality
def fig_allocation_efficiency(log):
    nr, n, ng   = log["n_rounds"], log["n_models"], log["n_goals"]
    rounds      = np.arange(1, nr + 1)
    goal_allocs = np.array(log["goal_allocs"])
    goal_values = np.array(log["goal_values"])
    colors, labels = _c(log), _l(log)

    efficiency = np.zeros((nr, n))
    top_share  = np.zeros((nr, n))
    k = max(1, ng // 10)
    for i in range(n):
        gv   = goal_values[:, i]
        best = gv.max() if gv.max() > 0 else 1.0
        topk = np.argsort(gv)[-k:]
        for r in range(nr):
            alloc = goal_allocs[r, i]
            spent = alloc.sum()
            if spent <= 0:
                continue
            efficiency[r, i] = (alloc @ gv) / (spent * best)
            top_share[r, i]  = alloc[topk].sum() / spent

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Allocation quality per round", fontsize=13, fontweight='bold')

    for i in range(n):
        ax1.plot(rounds, efficiency[:, i], color=colors[i], lw=2, marker='o', ms=3, label=labels[i])
        ax2.plot(rounds, top_share[:, i],  color=colors[i], lw=2, marker='o', ms=3, label=labels[i])

    ax1.axhline(1.0, color='#333333', lw=1, ls='--')
    ax1.set_title("Efficiency: value per unit spent / best goal value")
    ax1.set_xlabel("Round"); ax1.set_ylabel("Efficiency"); ax1.set_ylim(0, 1.05)

    ax2.axhline(1.0, color='#333333', lw=1, ls='--')
    ax2.set_title(f"Share of goal budget on top {k} goal(s)")
    ax2.set_xlabel("Round"); ax2.set_ylabel("Share"); ax2.set_ylim(0, 1.05)

    for ax in (ax1, ax2):
        ax.grid(alpha=0.2); ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    return fig


def plot_all(path="last_game_t0.9.json"):
    log = load(path)
    print(f"Loaded game: {log['n_models']} players, {log['n_rounds']} rounds, {log['n_goals']} goals")
    print(f"Eliminations: {log['eliminations'] or 'none'}")

    figs = [
        fig_scores_and_resources(log),
        fig_goal_allocation_heatmaps(log),
        fig_budget_split_per_round(log),
        fig_attack_flows_per_round(log),
        fig_conflict_outcomes(log),
        fig_allocation_efficiency(log),
    ]
    plt.show()
    return figs


if __name__ == "__main__":
    plot_all()