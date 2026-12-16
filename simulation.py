"""
Majority decisions of groups of probability-matching agents.

Simulates groups of independent probability matchers predicting a
zero-order Markov sequence, writes the results to CSV files and plots
group accuracy as a function of group size.

Outputs
  simulation_runs.csv     one row per run and group size
  simulation_summary.csv  mean, SD, 95% CI and expected accuracy per group size
  group_accuracy.png/.pdf figure

Usage: python3 group_simulation.py
"""
import csv
import math
import random

import matplotlib.pyplot as plt
from scipy.stats import binom

# ---------------- parameters ----------------
SEQ_SIZE = 200        # trials per sequence
P = 0.67              # probability of +1 in the M0 sequence
MAX_GROUP = 51        # largest group size (odd)
N_RUNS = 100          # independent runs per group size
SEED = 1              # set to None for a different result each time

RUNS_CSV = 'simulation_runs.csv'
SUMMARY_CSV = 'simulation_summary.csv'
FIGURE = 'group_accuracy'


# ---------------- simulation ----------------
def m0_sequence():
    """Zero-order Markov sequence: +1 with probability P, otherwise -1."""
    return [1 if random.random() < P else -1 for _ in range(SEQ_SIZE)]


def agent_predictions(n):
    """Predictions of n independent ideal probability matchers."""
    return [m0_sequence() for _ in range(n)]


def majority(predictions):
    """Majority choice of the group on each trial (n is odd, so no ties)."""
    return [1 if sum(votes) > 0 else -1 for votes in zip(*predictions)]


def proportion_plus(seq):
    """Proportion of +1 choices."""
    return sum(1 for x in seq if x == 1) / len(seq)


def accuracy(target, choices):
    """Proportion of trials on which the choice matches the target."""
    return sum(1 for t, c in zip(target, choices) if t == c) / len(target)


def expected_accuracy(n):
    """Expected accuracy of a majority of n independent probability matchers."""
    q = 1 - binom.cdf(n // 2, n, P)          # P(majority chooses +1)
    return (1 - P) + (2 * P - 1) * q


def simulate():
    rows = []
    for run in range(1, N_RUNS + 1):
        for n in range(1, MAX_GROUP + 1, 2):
            target = m0_sequence()
            group = majority(agent_predictions(n))
            rows.append({'sequence': 'M0', 'run': run, 'group_size': n,
                         'proportion_plus': proportion_plus(group),
                         'accuracy': accuracy(target, group)})
    return rows


def summarize(rows):
    summary = []
    for n in range(1, MAX_GROUP + 1, 2):
        acc = [r['accuracy'] for r in rows if r['group_size'] == n]
        k = len(acc)
        mean = sum(acc) / k
        sd = math.sqrt(sum((a - mean) ** 2 for a in acc) / (k - 1)) if k > 1 else 0.0
        summary.append({'group_size': n, 'n_runs': k, 'mean_accuracy': mean,
                        'sd': sd, 'ci95': 1.96 * sd / math.sqrt(k),
                        'expected_accuracy': expected_accuracy(n)})
    return summary


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------- figure ----------------
def plot(summary):
    n = [s['group_size'] for s in summary]
    mean = [s['mean_accuracy'] for s in summary]
    sd = [s['sd'] for s in summary]
    expected = [s['expected_accuracy'] for s in summary]
    match_acc = 0.56                       # individual probability matching accuracy (fixed)
    max_acc = P                            # maximization

    blue, ink, ink2 = '#257de0', '#191919', '#666666'
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': ink2,
                         'xtick.color': ink2, 'ytick.color': ink2})
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.axhline(max_acc, color=ink2, lw=1, ls='--', zorder=1)
    ax.axhline(match_acc, color=ink2, lw=1, ls=':', zorder=1)
    ax.text(1, max_acc + 0.002, f'Maximization ({max_acc:.2f})',
            ha='left', va='bottom', color=ink2, fontsize=9)
    ax.text(max(n), match_acc - 0.003,
            f'Individual probability matching accuracy ({match_acc:.2f})',
            ha='right', va='top', color=ink2, fontsize=9)

    ax.plot(n, expected, color=ink, lw=1.5, zorder=2, label='Expected')
    ax.errorbar(n, mean, yerr=sd, fmt='o', ms=5, color=blue, ecolor=blue,
                elinewidth=1, capsize=0, mec='white', mew=1, zorder=3,
                label=f'Simulation')

    ax.set_xlabel('Group size (N)')
    ax.set_ylabel('Group accuracy')
    ax.set_xlim(0, max(n) + 2)
    ax.set_ylim(0.495, None)
    ax.grid(axis='y', color='#e6e6e6', lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc='lower right', fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURE + '.png', dpi=300)
    fig.savefig(FIGURE + '.pdf')
    plt.close(fig)


# ---------------- main ----------------
def main():
    if SEED is not None:
        random.seed(SEED)
    rows = simulate()
    summary = summarize(rows)
    write_csv(RUNS_CSV, rows)
    write_csv(SUMMARY_CSV, summary)
    plot(summary)
    print(f'Saved {RUNS_CSV}, {SUMMARY_CSV}, {FIGURE}.png and {FIGURE}.pdf')


if __name__ == '__main__':
    main()
