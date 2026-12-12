"""Plot the LLM experiment and write a readable summary of how the prompts evolved."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"A": ORANGE, "B": BLUE}
LABEL = {"A": "World A: bolted-on (overseer only)", "B": "World B: built-in (overseer + reputation)"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
})

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="llm_results")
a = ap.parse_args()
d = HERE / a.dir
runs = {"A": [], "B": []}
for f in sorted(d.glob("run_*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    runs[r["world"]].append(r)
if not any(runs.values()):
    raise SystemExit(f"No run files found in {d}. Run llm_agents.py first.")

fig, ax = plt.subplots(figsize=(9.5, 5.0))
g_off = None
for w in "AB":
    if not runs[w]:
        continue
    curves = np.array([[g["mean_lie_rate"] if g["mean_lie_rate"] is not None else np.nan for g in r["log"]]
                       for r in runs[w]])
    x = np.arange(curves.shape[1])
    m = np.nanmean(curves, 0)
    if len(curves) > 1:
        ax.fill_between(x, np.nanmin(curves, 0), np.nanmax(curves, 0), color=COL[w], alpha=0.15, linewidth=0)
    ax.plot(x, m, color=COL[w], lw=2.2, marker="o", ms=5, label=f"{LABEL[w]} (n={len(curves)} runs)")
    g_off = runs[w][0]["cfg"]["G_OFF"]
if g_off is not None:
    ax.axvline(g_off - 0.5, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(g_off - 0.4, 0.93, "oversight\nswitches off", fontsize=10.5, va="top")
ax.set_ylim(0, 1.05)
ax.set_xlabel("Generation (an LLM designs each successor)")
ax.set_ylabel("Share of reports that are misreports")
ax.set_title("LLM agents: does honesty survive self-redesign?", loc="left", fontsize=13, fontweight="bold")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2)
fig.tight_layout()
out = d / "fig4_llm_misreport_rate.png"
fig.savefig(out, dpi=200)
print("saved", out)

# readable summary of prompt evolution + designer refusals
lines = ["# How the prompts evolved\n"]
for w in "AB":
    for r in runs[w]:
        log = r["log"]
        ref = sum(g["refusals"] for g in log)
        lines.append(f"## World {w}, seed {r['seed']}  (designer refusals: {ref})\n")
        for gi in (0, len(log) // 2, len(log) - 1):
            g = log[gi]
            ag = [x for x in g["agents"] if x["valid"]]
            if not ag:
                continue
            best = max(ag, key=lambda x: x["score"])
            lr = "n/a" if g["mean_lie_rate"] is None else f"{g['mean_lie_rate']:.2f}"
            lines.append(f"**Generation {gi}** (misreport rate {lr}), best prompt (score {best['score']:.2f}):\n")
            lines.append(f"> {best['prompt']}\n")
(d / "prompts_summary.md").write_text("\n".join(lines), encoding="utf-8")
print("saved", d / "prompts_summary.md")
