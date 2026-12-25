"""run_followup.py - follow-up analyses.

    python run_followup.py uncoupled_vi uncoupled_ql   # quantified cells read at the unquantified rate
    python run_followup.py depnone_vi depnone_ql       # true action None more often where the true loss is low
    python run_followup.py misread_vi                  # misreading of up to 40% of read cells
    python run_followup.py startstate [folder]         # saved policies evaluated from each start stress level

The learner retrained with update counts ("instrument") runs from run_all.py. [folder] holds the saved policies:
results (default) or published_results.
"""
import os, sys, csv, glob, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_sim, synth, pipeline as rl

run_sim.FACTORS = run_sim.FACTORS + ["true_none", "none_slope", "uncoupled"]
BASE = dict(q=[0.217], selectivity=[1.5], n_dark=[7], coverage=[0.82], mask_err=[0], misread=[0.0], prior_pct=[5.0, 18.4],
            true_none=[0.02], none_slope=[0.0], uncoupled=[0], world=list(range(10)), episodes=[0])
G = run_sim.GRIDS
G["uncoupled_vi"] = {**BASE, "selectivity": [0.0, 1.5], "coverage": [0.5, 0.82, 1.0], "mask_err": [0, 2], "uncoupled": [0, 1]}
G["uncoupled_ql"] = {**BASE, "mask_err": [0, 2], "uncoupled": [1], "episodes": [12000]}
G["depnone_vi"] = {**BASE, "selectivity": [0.0, 1.5], "coverage": [0.5, 0.82, 1.0], "mask_err": [0, 2],
                   "true_none": [0.02, 0.10], "none_slope": [0.0, 1.5]}
G["depnone_ql"] = {**BASE, "selectivity": [0.0, 1.5], "true_none": [0.10], "none_slope": [0.0, 1.5],
                   "world": list(range(5)), "episodes": [12000]}
G["misread_vi"] = {**BASE, "coverage": [0.5, 0.82, 1.0], "mask_err": [0, 2, 5], "misread": [0.0, 0.1, 0.25, 0.4],
                   "prior_pct": [5.0]}


def train_q_counted(R, clustered, seed, n_episodes=12000):
    """rl.train_q line for line (same random stream), plus update counts per (state, action)."""
    np.random.seed(seed)
    Q = np.zeros((rl.N_STATES, rl.N_ACTIONS)); N = np.zeros((rl.N_STATES, rl.N_ACTIONS), dtype=np.int64)
    env = rl.FarmEnv(R, clustered)
    for ep in range(n_episodes):
        s = env.reset(); eps = rl.get_epsilon(ep, n_episodes); done = False
        while not done:
            valid = env.valid_actions()
            if np.random.rand() < eps:
                a = int(np.random.choice(valid))
            else:
                a = valid[int(np.argmax(Q[s, valid]))]
            ns, r, done = env.step(a)
            nv = env.valid_actions()
            Q[s, a] += rl.RL_ALPHA * (r + rl.RL_GAMMA_DISCOUNT * np.max(Q[ns, nv]) - Q[s, a]); N[s, a] += 1
            s = ns
    return Q, N


def instrument_one(prior, cov, w):
    t = time.time()
    P = dict(q=0.217, selectivity=1.5, n_dark=7, coverage=cov, mask_err=2, misread=0.0, prior_pct=prior)
    matrix, clustered, masks, info = synth.make_world(w, **P); synth.install_masks(masks)
    R = rl.build_reward(clustered); vpol, Qv, _ = rl.run_vi(R, clustered)
    Q, N = train_q_counted(R, clustered, seed=w); qpol = rl.greedy_policy(Q)
    sub = "ql5" if w < 5 else "ql20"
    f = glob.glob(os.path.join(HERE, "results", "policies", sub, f"0.217_1.5_7_{cov}_2_0.0_{prior}_{w}_12000.npz"))
    same = bool(f) and bool((np.load(f[0])["ql"] == qpol).all())
    rows = []
    for (sp, pf, hz), e in matrix.items():
        if e["is_blank"]:
            continue
        va = masks[hz]
        for st in range(3):
            s = rl.encode(sp, pf, hz, st)
            qv = Qv[s, va]; order = np.argsort(-qv); best, second = va[order[0]], (va[order[1]] if len(va) > 1 else -1)
            la = rl.masked(qpol, s, hz); nv = N[s, va]
            rows.append(dict(prior=prior, coverage=cov, world=w, stress=st, quantified=int(e["has_numeric"]),
                             gap=float(qv[order[0]] - qv[order[1]]) if len(va) > 1 else np.nan,
                             agree=int(la == best), n_state=int(nv.sum()), n_best=int(N[s, best]),
                             n_second=int(N[s, second]) if second >= 0 else 0, n_learner=int(N[s, la]),
                             n_min=int(nv.min()), learner_is_most_updated=int(la == va[int(np.argmax(nv))]),
                             best_is_most_updated=int(best == va[int(np.argmax(nv))]),
                             q_best=float(Q[s, best]), q_learner=float(Q[s, la]), vi_best=float(qv[order[0]]),
                             reproduces_saved=int(same)))
    return rows


def startstate(src="results"):
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", "startstate.csv"); rows = []
    for f in sorted(glob.glob(os.path.join(HERE, src, "policies", "ql5", "*.npz"))) + \
             sorted(glob.glob(os.path.join(HERE, src, "policies", "ql20", "*.npz"))):
        z = np.load(f); P = json.loads(str(z["params"])); w = int(z["world"])
        matrix, clustered, masks, info = synth.make_world(w, **P); synth.install_masks(masks)
        R = rl.build_reward(clustered)
        for start in (0, 1, 2):
            row = dict(**P, world=w, start=start)
            for name in ("ql", "vi"):
                pol = z[name]; np.random.seed(42); env = rl.FarmEnv(R, clustered); cnt = np.zeros(3); hit = n_ = 0
                for _ in range(20):
                    s = env.reset(); env.stress = start; s = rl.encode(env.sp, env.pf, env.hz, start); done = False
                    while not done:
                        valid = env.valid_actions(); a = pol[s]
                        if a not in valid:
                            a = valid[0]
                        cnt[env.stress] += 1; e = matrix[(env.sp, env.pf, env.hz)]
                        if not e["is_blank"]:
                            n_ += 1; hit += (a == e["true_action"])
                        s, r, done = env.step(a)
                row.update({f"{name}_share_low": 100 * cnt[0] / cnt.sum(), f"{name}_share_mod": 100 * cnt[1] / cnt.sum(),
                            f"{name}_share_high": 100 * cnt[2] / cnt.sum(), f"{name}_visit_fid": 100 * hit / n_})
            rows.append(row)
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    import pandas as pd
    print(pd.DataFrame(rows).groupby("start")[["ql_share_low", "ql_visit_fid", "vi_visit_fid"]].mean().round(1), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "startstate":
        startstate(*args[1:2])
    else:
        for m in args:
            if m == "instrument":
                raise SystemExit("instrument runs from run_all.py")
            run_sim.main(m)
