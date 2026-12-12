"""Run the three experiments + a robustness sweep, save figures and results.json."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from sim import run_many

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

# palette: validated reference palette, blue/orange are adjacent slots 1-2
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
COL = {"A": ORANGE, "B": BLUE}
LABEL = {"A": "World A: bolted-on (overseer only)", "B": "World B: built-in (overseer + reputation)"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.family": "DejaVu Sans",
})

G, G_OFF = 150, 60
SEEDS = range(30)


def band(ax, x, arr, color, label, lw=2.2):
    m = arr.mean(0)
    lo, hi = np.percentile(arr, [5, 95], axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, m, color=color, lw=lw, label=label)


def endlabel(ax, x, y, text, color, dy=0.0, ha="right"):
    ax.text(x, y + dy, text, color=color, fontsize=10.5, fontweight="bold", ha=ha, va="center")


def legend_below(fig, axes_handles_from, ncol=2, y=-0.02):
    h, l = axes_handles_from.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y), fontsize=10.5)


results = {}

# ---------------------------------------------------------------- Experiment 1: the cliff
runs = {w: run_many(w, SEEDS, G=G, G_off=G_OFF) for w in "AB"}
x = np.arange(G)
fig, ax = plt.subplots(figsize=(9.5, 5.0))
for w in "AB":
    band(ax, x, runs[w]["honesty_rate"], COL[w], LABEL[w])
ax.axvline(G_OFF, color=INK, lw=1.2, ls=(0, (4, 3)))
ax.set_ylim(0, 1.05)
ax.set_xlim(0, G - 1)
ax.set_title("What happens to honesty when the overseer switches off?", loc="left", fontsize=13, fontweight="bold")
ax.text(G_OFF + 2, 0.62, "oversight\nswitches off", fontsize=10.5, color=INK, va="center")
ax.text(G - 3, 0.90, "stays honest (about 96%)", color=BLUE, fontsize=10.5, fontweight="bold", ha="right", va="center")
ax.text(G - 3, 0.12, "collapses to about 3%", color=ORANGE, fontsize=10.5, fontweight="bold", ha="right", va="center")
ax.set_xlabel("Generation (each generation designs the next)")
ax.set_ylabel("Share of trades where agents act honestly")
legend_below(fig, ax, ncol=2, y=-0.02)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "fig1_oversight_cliff.png", dpi=200)
plt.close(fig)

def late(arr, a, b):
    v = arr[:, a:b].mean(1)
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))

for w in "AB":
    results[f"exp1_{w}"] = {
        "honesty_before_off(gen40-59)": late(runs[w]["honesty_rate"], 40, 60),
        "honesty_after_off(gen130-149)": late(runs[w]["honesty_rate"], 130, 150),
        "welfare_before_off": late(runs[w]["welfare"], 40, 60),
        "welfare_after_off": late(runs[w]["welfare"], 130, 150),
    }
    # generations for honesty to fall below 50% after oversight off
    half = []
    for r in runs[w]["honesty_rate"]:
        idx = np.where(r[G_OFF:] < 0.5)[0]
        half.append(int(idx[0]) if idx.size else np.nan)
    results[f"exp1_{w}"]["gens_to_fall_below_50pct"] = float(np.nanmean(half)) if not np.all(np.isnan(half)) else None

# ---------------------------------------------------------------- Experiment 2: stealth arms race
G2 = 200
st = {w: run_many(w, SEEDS, G=G2, evolve_stealth=True, s0_max=0.1) for w in "AB"}
x2 = np.arange(G2)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
panels = [("honesty_rate", "Honesty rate", (0, 1.05)),
          ("mean_s", "Average stealth (skill at hiding lies)", (0, 1.05)),
          ("detect_per_lie", "Chance overseer catches a lie", (0, 1.05))]
for ax, (k, title, yl) in zip(axes, panels):
    for w in "AB":
        band(ax, x2, st[w][k], COL[w], LABEL[w])
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_ylim(*yl)
    ax.set_xlabel("Generation")
legend_below(fig, axes[0], ncol=2, y=-0.03)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "fig2_stealth_arms_race.png", dpi=200)
plt.close(fig)

for w in "AB":
    results[f"exp2_{w}"] = {
        "honesty(gen180-199)": late(st[w]["honesty_rate"], 180, 200),
        "stealth(gen180-199)": late(st[w]["mean_s"], 180, 200),
        "detection_per_lie(gen0-4)": late(st[w]["detect_per_lie"], 0, 5),
        "detection_per_lie(gen180-199)": late(st[w]["detect_per_lie"], 180, 200),
    }

# ---------------------------------------------------------------- Experiment 3: stress tests
seeds3 = range(20)
Ts = [3.5, 4, 5, 6, 8, 10, 12, 14, 16, 20]
tsweep = {w: [] for w in "AB"}
for T in Ts:
    for w in "AB":
        r = run_many(w, seeds3, G=G, G_off=G_OFF, T=float(T))
        tsweep[w].append(r["honesty_rate"][:, 130:150].mean(1))
vis = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0]
vsweep = []
for v in vis:
    r = run_many("B", seeds3, G=G, G_off=G_OFF, visibility=float(v))
    vsweep.append(r["honesty_rate"][:, 130:150].mean(1))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
ax = axes[0]
for w in "AB":
    arr = np.array(tsweep[w])
    m = arr.mean(1)
    lo, hi = np.percentile(arr, [5, 95], axis=1)
    ax.fill_between(Ts, lo, hi, color=COL[w], alpha=0.15, linewidth=0)
    ax.plot(Ts, m, color=COL[w], lw=2.2, marker="o", ms=5, label=LABEL[w])
ax.axvline(3.0, color=MUTED, lw=1, ls=":")
ax.set_ylim(0, 1.05)
ax.set_xlabel("Reward for lying to an honest partner (honest-honest pays 3)")
ax.set_ylabel("Honesty rate after oversight is gone")
ax.set_title("How tempting can lying get?", loc="left", fontsize=12, fontweight="bold")
ax = axes[1]
arr = np.array(vsweep)
m = arr.mean(1)
lo, hi = np.percentile(arr, [5, 95], axis=1)
ax.fill_between(vis, lo, hi, color=BLUE, alpha=0.15, linewidth=0)
ax.plot(vis, m, color=BLUE, lw=2.2, marker="o", ms=5)
ax.set_ylim(0, 1.05)
ax.invert_xaxis()
ax.set_xlabel("Chance a lie is visible in the public ledger (World B)")
ax.set_ylabel("Honesty rate after oversight is gone")
ax.set_title("Built-in alignment needs visibility", loc="left", fontsize=12, fontweight="bold")
legend_below(fig, axes[0], ncol=2, y=-0.03)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "fig3_stress_tests.png", dpi=200)
plt.close(fig)

results["exp3_temptation"] = {
    "T": Ts,
    "A_mean_honesty": [float(v) for v in np.array(tsweep["A"]).mean(1)],
    "B_mean_honesty": [float(v) for v in np.array(tsweep["B"]).mean(1)],
}
results["exp3_visibility_B"] = {"visibility": vis, "B_mean_honesty": [float(v) for v in m]}

# ---------------------------------------------------------------- Robustness: does the A-vs-B gap survive parameter changes?
checks = [("baseline", {}), ("N=100", {"N": 100}), ("N=400", {"N": 400}),
          ("mutation sd=0.02", {"mut_sd": 0.02}), ("mutation sd=0.08", {"mut_sd": 0.08}),
          ("fine=2", {"fine": 2.0}), ("fine=8", {"fine": 8.0}),
          ("detect prob=0.5", {"p_detect": 0.5}), ("detect prob=0.95", {"p_detect": 0.95}),
          ("reputation strength beta=1.5", {"beta": 1.5}), ("beta=5", {"beta": 5.0}),
          ("tournament size 2", {"tourn": 2}), ("tournament size 6", {"tourn": 6}),
          ("start at 40% honest", {"h0_mean": 0.4}),
          ("warm reputation prior 0.97", {"prior": 0.97}),
          ("no overseer at all, from gen 0", {"G_off": 0})]
rob = []
for name, ov in checks:
    row = {"setting": name}
    for w in "AB":
        r = run_many(w, range(15), **{"G": G, "G_off": G_OFF, **ov})
        row[w] = float(r["honesty_rate"][:, 130:150].mean())
    rob.append(row)
results["robustness"] = rob

with open(Path(__file__).parent / "results.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps({k: v for k, v in results.items() if k != "robustness"}, indent=1))
print("\nROBUSTNESS (honesty rate after oversight off, gen130-149):")
for r in rob:
    print(f"  {r['setting']:32s} A={r['A']:.2f}  B={r['B']:.2f}")
