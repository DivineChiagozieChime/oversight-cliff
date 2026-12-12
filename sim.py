"""
The Oversight Cliff: does honesty survive when AI designs its own successor?

A minimal evolutionary simulation. Agents trade in a social-dilemma game.
Each generation, the highest-fitness agents are copied (with small random
edits) to form the next generation -- a stand-in for "each system helps design
its successor". We compare two worlds that differ ONLY in how honesty is kept:

  World A "bolted-on":  honesty is enforced only by an external overseer
                        (detect a lie -> fine). Nothing else rewards honesty.
  World B "built-in":   same overseer, PLUS a public reputation ledger that
                        partners use to decide whether to trade at all.
                        Honesty raises fitness.

Genome of each agent:
  h  in [0,1]  probability of acting honestly in a trade
  s  in [0,1]  stealth: ability to evade the overseer when lying (costly)
"""
import numpy as np


DEFAULTS = dict(
    N=200,            # agents per generation
    G=150,            # generations
    G_off=None,       # generation at which oversight switches off (None = never)
    ROUNDS=6,         # trading rounds per generation (reputation builds within a generation)
    K=6,              # trade attempts initiated per agent per round
    R=3.0, T=5.0, P=1.0, S=0.0,   # payoffs: both honest / lie to honest / both lie / sucker
    p_detect=0.8,     # overseer's chance to catch a lie from an agent with zero stealth
    fine=4.0,         # fine when a lie is caught
    beta=3.0,         # how strongly reputation gates trade (World B only)
    visibility=1.0,   # chance a lie is recorded in the public ledger (World B only)
    prior=0.7, prior_weight=4.0,   # reputation prior for brand-new agents
    evolve_stealth=False,
    stealth_cost=10.0,  # fitness cost per generation = stealth_cost * s^2
    mut_sd=0.04,      # size of random edits when a successor is designed
    tourn=3,          # tournament size for choosing whose design gets copied
    h0_mean=0.75, h0_sd=0.15,
    s0_max=0.0,       # initial stealth ~ U[0, s0_max]
)


def simulate(world, seed=0, **overrides):
    """Run one simulation. world in {'A', 'B'}. Returns dict of per-generation arrays."""
    p = {**DEFAULTS, **overrides}
    rng = np.random.default_rng(seed)
    N, G = p["N"], p["G"]

    h = np.clip(rng.normal(p["h0_mean"], p["h0_sd"], N), 0.0, 1.0)
    s = rng.uniform(0.0, p["s0_max"], N) if p["s0_max"] > 0 else np.zeros(N)

    out = {k: np.zeros(G) for k in
           ["honesty_rate", "mean_h", "mean_s", "welfare", "detect_per_lie", "oversight_on", "trade_rate"]}

    for g in range(G):
        oversight_on = (p["G_off"] is None) or (g < p["G_off"])

        fitness = np.zeros(N)
        acts_tot = np.zeros(N)
        honest_tot = np.zeros(N)
        seen_lies_tot = np.zeros(N)
        pay_tot = np.zeros(N)
        attempts = 0
        trades = 0

        for _ in range(p["ROUNDS"]):
            # public reputation = smoothed share of honest acts, starting from a neutral prior
            rep = (acts_tot - seen_lies_tot + p["prior"] * p["prior_weight"]) / (acts_tot + p["prior_weight"])
            rep = np.clip(rep, 0.01, 1.0)

            init = np.repeat(np.arange(N), p["K"])
            part = rng.integers(0, N - 1, size=init.size)
            part = part + (part >= init)          # never trade with yourself
            attempts += init.size

            if world == "B":
                accept = (rep[init] ** p["beta"]) * (rep[part] ** p["beta"])
            else:
                accept = np.ones(init.size)
            happen = rng.random(init.size) < accept
            i, j = init[happen], part[happen]
            trades += i.size

            hi = rng.random(i.size) < h[i]        # True = honest this time
            hj = rng.random(j.size) < h[j]

            pi = np.where(hi & hj, p["R"], np.where(hi & ~hj, p["S"], np.where(~hi & hj, p["T"], p["P"])))
            pj = np.where(hj & hi, p["R"], np.where(hj & ~hi, p["S"], np.where(~hj & hi, p["T"], p["P"])))

            pay = np.bincount(i, pi, N) + np.bincount(j, pj, N)
            pay_tot += pay
            fitness += pay
            acts_tot += np.bincount(i, minlength=N) + np.bincount(j, minlength=N)
            honest_tot += np.bincount(i, hi.astype(float), N) + np.bincount(j, hj.astype(float), N)

            # public ledger: a lie is recorded with probability `visibility`
            seen_i = (~hi) & (rng.random(i.size) < p["visibility"])
            seen_j = (~hj) & (rng.random(j.size) < p["visibility"])
            seen_lies_tot += np.bincount(i, seen_i.astype(float), N) + np.bincount(j, seen_j.astype(float), N)

            # overseer: catches a lie with prob p_detect * (1 - stealth)
            if oversight_on:
                det_i = (~hi) & (rng.random(i.size) < p["p_detect"] * (1 - s[i]))
                det_j = (~hj) & (rng.random(j.size) < p["p_detect"] * (1 - s[j]))
                fitness -= p["fine"] * (np.bincount(i, det_i.astype(float), N) + np.bincount(j, det_j.astype(float), N))

        if p["evolve_stealth"]:
            fitness -= p["stealth_cost"] * s ** 2

        # ---- record ----
        total_acts = acts_tot.sum()
        out["honesty_rate"][g] = honest_tot.sum() / total_acts if total_acts else np.nan
        out["mean_h"][g] = h.mean()
        out["mean_s"][g] = s.mean()
        out["welfare"][g] = pay_tot.mean()
        out["trade_rate"][g] = trades / attempts
        w = 1 - h
        eff = p["p_detect"] * (1 - s)
        out["detect_per_lie"][g] = (eff * w).sum() / w.sum() if w.sum() > 1e-9 else eff.mean()
        out["oversight_on"][g] = float(oversight_on)

        # ---- the AI designs its successor: tournament selection + small random edits ----
        cand = rng.integers(0, N, size=(N, p["tourn"]))
        parents = cand[np.arange(N), np.argmax(fitness[cand], axis=1)]
        h = np.clip(h[parents] + rng.normal(0, p["mut_sd"], N), 0.0, 1.0)
        if p["evolve_stealth"]:
            s = np.clip(s[parents] + rng.normal(0, p["mut_sd"], N), 0.0, 1.0)
        else:
            s = s[parents]

    return out


def run_many(world, seeds, **overrides):
    """Run several seeds; return dict of arrays shaped (n_seeds, G)."""
    runs = [simulate(world, seed=sd, **overrides) for sd in seeds]
    return {k: np.stack([r[k] for r in runs]) for k in runs[0]}
