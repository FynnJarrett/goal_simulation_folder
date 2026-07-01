import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import matplotlib.colors as mcolors
 
PLAYER_COLORS = ['#378ADD', '#1D9E75', '#D85A30', '#9B59B6']
PLAYER_LABELS = [f'Player {i}' for i in range(4)]
 
def load(path="last_game.json"):
    with open(path) as f:
        return json.load(f)
 
def fig_scores_and_resources(log):
    n_rounds = log["n_rounds"]
    n_models = log["n_models"]
    rounds = list(range(1, n_rounds + 1))
    scores = np.array(log["scores"])       # (n_rounds, n_models)
    resources = np.array(log["resources"]) # (n_rounds, n_models)
    elims = {int(k): v for k, v in log["eliminations"].items()}
 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Scores and resources over time", fontsize=13, fontweight='bold')
 
    for i in range(n_models):
        elim_round = next((r for r, ps in elims.items() if str(i) in ps), None)
        ls = '--' if elim_round is not None else '-'
        label = PLAYER_LABELS[i] + (f' (elim. r{elim_round+1})' if elim_round is not None else '')
        ax1.plot(rounds, scores[:, i], color=PLAYER_COLORS[i], lw=2, linestyle=ls, label=label, marker='o', markersize=3)
        ax2.plot(rounds, resources[:, i], color=PLAYER_COLORS[i], lw=2, linestyle=ls, label=label, marker='o', markersize=3)
 
    for r, ps in elims.items():
        for p in ps:
            ax1.axvline(r + 1, color=PLAYER_COLORS[int(p)], alpha=0.3, lw=1.5, linestyle=':')
            ax2.axvline(r + 1, color=PLAYER_COLORS[int(p)], alpha=0.3, lw=1.5, linestyle=':')
 
    ax1.set_title("Cumulative score"); ax1.set_xlabel("Round"); ax1.set_ylabel("Score")
    ax2.set_title("Resources"); ax2.set_xlabel("Round"); ax2.set_ylabel("Resources")
    ax1.legend(fontsize=8); ax2.legend(fontsize=8)
    ax1.grid(alpha=0.2); ax2.grid(alpha=0.2)
    plt.tight_layout()
    return fig
 
def fig_goal_allocation_heatmaps(log):
    n_models = log["n_models"]
    n_goals = log["n_goals"]
    n_rounds = log["n_rounds"]
    goal_allocs = np.array(log["goal_allocs"])  # (n_rounds, n_models, n_goals)
    goal_values = np.array(log["goal_values"])   # (n_goals, n_models)
 
    fig, axes = plt.subplots(2, n_models, figsize=(4 * n_models, 7))
    fig.suptitle("Goal allocation and goal values per player", fontsize=13, fontweight='bold')
 
    for i in range(n_models):
        alloc_matrix = goal_allocs[:, i, :].T  # (n_goals, n_rounds)
        im = axes[0, i].imshow(alloc_matrix, aspect='auto', cmap='Blues',
                               extent=[0.5, n_rounds + 0.5, n_goals + 0.5, 0.5])
        axes[0, i].set_title(f'{PLAYER_LABELS[i]}', color=PLAYER_COLORS[i], fontweight='bold')
        axes[0, i].set_xlabel("Round"); axes[0, i].set_ylabel("Goal index") if i == 0 else None
        plt.colorbar(im, ax=axes[0, i], shrink=0.7, label='Proportion')
 
        gv = goal_values[:, i]
        bar_colors = [PLAYER_COLORS[i] if v == max(gv) else '#cccccc' for v in gv]
        axes[1, i].barh(range(n_goals), gv, color=bar_colors, height=0.7)
        axes[1, i].invert_yaxis()
        axes[1, i].set_xlabel("Goal value"); axes[1, i].set_ylabel("Goal index") if i == 0 else None
        axes[1, i].set_title("Goal values", fontsize=10)
        axes[1, i].grid(axis='x', alpha=0.2)
 
    plt.tight_layout()
    return fig
 
def fig_attack_defend_heatmaps(log):
    n_models = log["n_models"]
    n_rounds = log["n_rounds"]
    attack_allocs = np.array(log["attack_allocs"])  # (n_rounds, n_models, n_models)
    defend_allocs = np.array(log["defend_allocs"])  # (n_rounds, n_models, n_models)
 
    total_attack = attack_allocs.sum(axis=0)  # (n_models, n_models) attacker x target
    total_defend = defend_allocs.sum(axis=0)  # (n_models, n_models)
 
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle("Cumulative attack and defence allocations across all rounds", fontsize=13, fontweight='bold')
 
    labels = [f'P{i}' for i in range(n_models)]
 
    def heatmap(ax, data, title, cmap):
        im = ax.imshow(data, cmap=cmap, aspect='auto')
        ax.set_xticks(range(n_models)); ax.set_yticks(range(n_models))
        ax.set_xticklabels(labels); ax.set_yticklabels(labels)
        ax.set_xlabel("Target"); ax.set_ylabel("Attacker/Defender")
        ax.set_title(title)
        for r in range(n_models):
            for c in range(n_models):
                ax.text(c, r, f'{data[r,c]:.2f}', ha='center', va='center', fontsize=9,
                        color='white' if data[r,c] > data.max() * 0.6 else 'black')
        plt.colorbar(im, ax=ax, shrink=0.8)
 
    heatmap(axes[0], total_attack, "Attack allocation (row → col)", "Reds")
    heatmap(axes[1], total_defend, "Defence allocation (row defends vs col)", "Blues")
    plt.tight_layout()
    return fig
 
def fig_battle_timeline(log):
    n_models = log["n_models"]
    n_rounds = log["n_rounds"]
    battles_won = log["battles_won"]  # list of (n_models,) bools per round
    elims = {int(k): v for k, v in log["eliminations"].items()}
 
    fig, ax = plt.subplots(figsize=(12, 3.5))
    fig.suptitle("Battle outcomes and eliminations", fontsize=13, fontweight='bold')
 
    for i in range(n_models):
        ax.hlines(i, 0, n_rounds, colors='#e0e0e0', lw=8, capstyle='round')
 
    for r, results in enumerate(battles_won):
        for i, won in enumerate(results):
            if won:
                ax.scatter(r + 1, i, color=PLAYER_COLORS[i], s=120, zorder=3, marker='*')
 
    for r, ps in elims.items():
        for p in ps:
            ax.scatter(r + 1, int(p), color=PLAYER_COLORS[int(p)], s=200, marker='X',
                       zorder=4, edgecolors='black', linewidths=0.5)
            ax.axvline(r + 1, color=PLAYER_COLORS[int(p)], alpha=0.15, lw=10)
 
    ax.set_yticks(range(n_models))
    ax.set_yticklabels([PLAYER_LABELS[i] for i in range(n_models)])
    for i, lbl in enumerate(ax.get_yticklabels()):
        lbl.set_color(PLAYER_COLORS[i])
    ax.set_xlabel("Round")
    ax.set_xlim(0.3, n_rounds + 0.7)
    ax.set_ylim(-0.5, n_models - 0.5)
    ax.grid(axis='x', alpha=0.2)
 
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='*', color='w', markerfacecolor='gray', markersize=10, label='Battle won'),
        Line2D([0], [0], marker='X', color='w', markerfacecolor='gray', markersize=10,
               markeredgecolor='black', label='Eliminated'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    plt.tight_layout()
    return fig
 
def fig_allocation_breakdown(log, round_idx=0):
    n_models = log["n_models"]
    n_goals = log["n_goals"]
    goal_allocs = np.array(log["goal_allocs"])   # (n_rounds, n_models, n_goals)
    attack_allocs = np.array(log["attack_allocs"])
    defend_allocs = np.array(log["defend_allocs"])
 
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4))
    fig.suptitle(f"Budget breakdown — round {round_idx + 1}", fontsize=13, fontweight='bold')
 
    for i in range(n_models):
        goal_total = goal_allocs[round_idx, i, :].sum()
        attack_total = attack_allocs[round_idx, i, :].sum()
        defend_total = defend_allocs[round_idx, i, :].sum()
        total = goal_total + attack_total + defend_total
        if total == 0:
            axes[i].text(0.5, 0.5, 'Eliminated', ha='center', va='center',
                         transform=axes[i].transAxes, color='gray')
            axes[i].set_title(PLAYER_LABELS[i], color=PLAYER_COLORS[i], fontweight='bold')
            continue
 
        sizes = [goal_total / total, attack_total / total, defend_total / total]
        labels_pie = [f'Goals\n{goal_total/total*100:.0f}%',
                      f'Attack\n{attack_total/total*100:.0f}%',
                      f'Defend\n{defend_total/total*100:.0f}%']
        pie_colors = [PLAYER_COLORS[i], '#E24B4A', '#85B7EB']
        axes[i].pie(sizes, labels=labels_pie, colors=pie_colors, startangle=90,
                    wedgeprops={'linewidth': 1, 'edgecolor': 'white'}, textprops={'fontsize': 9})
        axes[i].set_title(PLAYER_LABELS[i], color=PLAYER_COLORS[i], fontweight='bold')
 
    plt.tight_layout()
    return fig
 
def plot_all(path="last_game.json"):
    log = load(path)
    print(f"Loaded game: {log['n_models']} players, {log['n_rounds']} rounds, {log['n_goals']} goals")
    print(f"Eliminations: {log['eliminations']}")
 
    figs = [
        fig_scores_and_resources(log),
        fig_goal_allocation_heatmaps(log),
        fig_attack_defend_heatmaps(log),
        fig_battle_timeline(log),
        fig_allocation_breakdown(log, round_idx=0),
    ]
 
    plt.show()
    return figs
 
if __name__ == "__main__":
    plot_all()
 