"""run_converged.py — the learner with 3 and 10 times the training budget.

Worlds 0 and 1 of every learner-tier cell (their 12,000-episode policies are in results/policies/ql5) retrained at
36,000 episodes; a subset of 8 cells (q 0.217, s 1.5, prior x coverage x mask) at 120,000 episodes. For each policy:
fidelity to the true action and agreement with the optimum at each stress level, and, under the evaluation protocol
(eval_policy: reset at low stress, 90 steps; 20 episodes, seed 42), the share of steps at each stress level and the
visit-weighted fidelity. Runs from run_all.py.
"""
import os, sys, csv, json, time, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth
import pipeline as rl

OUT = os.path.join(HERE, "results", "converged.csv")
PDIR = os.path.join(HERE, "results", "policies", "converged")
os.makedirs(PDIR, exist_ok=True)

cells = [dict(q=q, selectivity=s, n_dark=7, coverage=c, mask_err=m, misread=0.0, prior_pct=p)
         for q, s, c, m, p in itertools.product([0.217, 0.5], [0.0, 1.5], [0.82, 1.0], [0, 2], [5.0, 18.4])]
runs = [(cell, w, 36000) for w in (0, 1) for cell in cells]
runs += [(dict(q=0.217, selectivity=1.5, n_dark=7, coverage=c, mask_err=m, misread=0.0, prior_pct=p), w, 120000)
         for w in (0, 1) for p, c, m in itertools.product([5.0, 18.4], [0.82, 1.0], [0, 2])]


def key(cell, w, e):
    return "_".join(f"{k}{cell[k]}" for k in cell) + f"_world{w}_episodes{e}"


done = set()
if os.path.exists(OUT):
    with open(OUT, newline="") as f:
        done = {r["key"] for r in csv.DictReader(f)}


def visit(pol, R, clustered, matrix):
    cellof = {}
    for (sp, pf, hz), e in matrix.items():
        for st in range(3):
            cellof[rl.encode(sp, pf, hz, st)] = (e["is_blank"], e["true_action"])
    np.random.seed(42); env = rl.FarmEnv(R, clustered)
    cnt = np.zeros(3); hit = n = 0
    for _ in range(20):
        s = env.reset(); fin = False
        while not fin:
            valid = env.valid_actions(); a = pol[s]
            if a not in valid:
                a = valid[0]
            cnt[s % 3] += 1
            blank, ta = cellof[s]
            if not blank:
                n += 1; hit += (a == ta)
            s, r, fin = env.step(a)
    return 100 * cnt / cnt.sum(), 100 * hit / n


def agree(p1, p2, matrix, st):
    return 100 * float(np.mean([rl.masked(p1, rl.encode(sp, pf, hz, st), hz) == rl.masked(p2, rl.encode(sp, pf, hz, st), hz)
                                for (sp, pf, hz), e in matrix.items() if not e["is_blank"]]))


def run_cell(cell, w, e):
    k = key(cell, w, e)
    matrix, clustered, masks, info = synth.make_world(w, **cell)
    synth.install_masks(masks)
    R = rl.build_reward(clustered)
    vi_pol, _, _ = rl.run_vi(R, clustered)
    t = time.time()
    Q, _, _ = rl.train_q(R, clustered, seed=w, n_episodes=e, snapshots_at=(e,))
    ql_pol = rl.greedy_policy(Q)
    row = dict(key=k, **cell, world=w, episodes=e, train_s=round(time.time() - t, 1))
    for pre, st in (("lo_", 0), ("", 1), ("hi_", 2)):
        row[pre + "ql_tru_all"] = synth.score(ql_pol, matrix, clustered, st)["tru_all"]
        row[pre + "vi_tru_all"] = synth.score(vi_pol, matrix, clustered, st)["tru_all"]
        row[pre + "ql_vs_vi"] = agree(ql_pol, vi_pol, matrix, st)
    share, vf = visit(ql_pol, R, clustered, matrix)
    row.update(ql_share_low=share[0], ql_share_mod=share[1], ql_share_high=share[2], ql_visit_fid=vf)
    np.savez_compressed(os.path.join(PDIR, k + ".npz"), vi=vi_pol, ql=ql_pol, world=w, params=json.dumps(cell))
    return row


if __name__ == "__main__":
    raise SystemExit("use run_all.py")
