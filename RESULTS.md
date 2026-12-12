# The Oversight Cliff: results so far

Run: `python3 experiments.py` (about 2 minutes, needs only numpy and matplotlib). Every number below comes from `results.json`.
Averages are over 30 seeds (experiments 1 and 2) or 15-20 seeds (stress tests and robustness).

## Setup in one paragraph
200 agents trade in a game where lying to an honest partner pays most (5), both honest pays 3, both lie pays 1, being lied to pays 0.
Each generation the best earners are copied with small random edits, standing in for "each system designs its successor".
World A keeps agents honest only with an overseer that catches 80% of lies and fines them.
World B has the same overseer plus a public reputation ledger that partners use to decide whether to trade, so honesty raises fitness.

## Experiment 1: the cliff (fig1_oversight_cliff.png)
| | honesty before overseer is switched off (gen 40-59) | after (gen 130-149) |
|---|---|---|
| World A | 95.8% | **3.4%** |
| World B | 97.1% | **96.5%** |

World A drops below 50% honesty in about 14 generations after the switch-off.

## Experiment 2: stealth arms race, overseer never switched off (fig2_stealth_arms_race.png)
Agents can also evolve stealth (skill at hiding lies), which has a fitness cost.
- World A: stealth evolves from about 0.05 to **0.97**. The overseer's chance of catching a lie falls from 75% to **2%**. Honesty ends at 3.8%.
- World B: stealth stays at about 0.16. Detection stays at about 67%. Honesty ends at 97%.

So in World A the overseer is still switched on but has been evolved around. Oversight erodes without anyone turning it off.

## Experiment 3: stress tests (fig3_stress_tests.png)
- Temptation: World B holds above 90% honesty until lying pays about 10, drops to 63% at 12 and 39% at 14. World A is at 3-5% throughout.
- Visibility: World B stays above 90% while at least 40% of lies are recorded in the ledger, then falls to 8% at 20%. **Built-in alignment needs visibility.**

## Robustness
In all 16 settings tested (population size, mutation size, fine, detection rate, reputation strength, tournament size, starting honesty, warm reputation prior, no overseer at all), World A ends at 2-6% honesty and World B at 93-98%.
Full table in `results.json` under `robustness`.

## Honest caveats (put these in the write-up)
1. This is a simulation of simple agents with one number for honesty. It is not a test of real language models.
2. In World B the reputation ledger does all the work. With no overseer from generation 0 it still reaches 96% honesty. The overseer matters only in World A.
3. World B earns less than World A while the overseer works (about 78 vs 213 per agent). Most of that is a cold start, because reputation resets every generation and early trades are refused. With a warm reputation prior of 0.97, World B earns about 183. I did not put payoff in the figures to avoid a misleading comparison.
4. The built-in fix is fragile at the edges: very tempting lies or low visibility break it (experiment 3). That is a result, not a failure.
5. World A and World B differ in exactly one thing (the reputation ledger), which is what makes the comparison clean, but it also means the result says "a visible-reputation mechanism works here", not "all built-in alignment works".

## Suggested story for the video (3 minutes)
1. The problem: once AI designs its successor, human oversight stops being the thing that decides what survives.
2. World A vs World B, then the cliff chart.
3. The stealth chart: oversight can fail without being switched off.
4. The stress test: what built-in alignment needs (visibility) and where it breaks.
5. Limits and next step: test the same idea with real LLM agents.
