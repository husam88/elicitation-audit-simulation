"""run_lockin.py — training variants. The 40 instrumented worlds (prior 5/18.4 x
coverage 0.82/1.0 x worlds 0-9; q 0.217, selectivity 1.5, mask error 2) are retrained at the original 12,000 episodes
and epsilon schedule with one change at a time:
  optimistic : Q initialised at 75, the largest attainable return (w1 / (1 - gamma)), instead of 0
  decaying   : step size (n(s,a) + 1)^-0.7 per state-action pair (Even-Dar & Mansour's polynomial rate) instead of 0.05
  baseline   : the original learner (reproduces the saved policies), for reference
Writes results/lockin.csv (one row per run and stress level plus
visit-weighted fidelity)."""
import os, sys, csv, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import synth, pipeline as rl


def train(R, clustered, seed, q0=0.0, decaying=False, n_episodes=12000):
    np.random.seed(seed)
    Q = np.full((rl.N_STATES, rl.N_ACTIONS), float(q0)); N = np.zeros((rl.N_STATES, rl.N_ACTIONS))
    env = rl.FarmEnv(R, clustered)
    for ep in range(n_episodes):
        s = env.reset(); eps = rl.get_epsilon(ep, n_episodes); done = False
        while not done:
            valid = env.valid_actions()
            a = int(np.random.choice(valid)) if np.random.rand() < eps else valid[int(np.argmax(Q[s, valid]))]
            ns, r, done = env.step(a); nv = env.valid_actions()
            N[s, a] += 1
            alpha = (N[s, a] + 1) ** -0.7 if decaying else rl.RL_ALPHA
            Q[s, a] += alpha * (r + rl.RL_GAMMA_DISCOUNT * np.max(Q[ns, nv]) - Q[s, a])
            s = ns
    return Q


def visit_fid(pol, R, clustered, matrix):
    np.random.seed(42); env = rl.FarmEnv(R, clustered); hit = n = 0
    for _ in range(20):
        s = env.reset(); done = False
        while not done:
            valid = env.valid_actions(); a = pol[s]
            if a not in valid: a = valid[0]
            e = matrix[(env.sp, env.pf, env.hz)]
            if not e["is_blank"]:
                n += 1; hit += a == e["true_action"]
            s, r, done = env.step(a)
    return 100 * hit / n


VARIANTS = {"baseline": {}, "optimistic": {"q0": 75.0}, "decaying": {"decaying": True}}


def run_variant(variant, prior, cov, w):
    kw = VARIANTS[variant]
    t = time.time()
    P = dict(q=0.217, selectivity=1.5, n_dark=7, coverage=cov, mask_err=2, misread=0.0, prior_pct=prior)
    matrix, clustered, masks, info = synth.make_world(w, **P); synth.install_masks(masks)
    R = rl.build_reward(clustered); vpol, _, _ = rl.run_vi(R, clustered)
    pol = rl.greedy_policy(train(R, clustered, w, **kw))
    row = dict(variant=variant, prior=prior, coverage=cov, world=w, visit_fid=visit_fid(pol, R, clustered, matrix))
    for pre, st in (("lo_", 0), ("mod_", 1), ("hi_", 2)):
        row[pre + "fid"] = synth.score(pol, matrix, clustered, st)["tru_all"]
        row[pre + "vs_vi"] = 100 * float(np.mean([rl.masked(pol, rl.encode(sp, pf, hz, st), hz) == rl.masked(vpol, rl.encode(sp, pf, hz, st), hz)
                                                 for (sp, pf, hz), e in matrix.items() if not e["is_blank"]]))
    return row


if __name__ == "__main__":
    raise SystemExit("use run_all.py")
