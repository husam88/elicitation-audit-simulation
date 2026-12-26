"""compute_moderate_action.py - the learner's moderate-stress action used at every stress level.

For each of the 640 saved 12,000-episode policies (learner tier), the action the learner takes at moderate stress is
copied to the low- and high-stress states of the same cell. The learner and this copy are then scored against the true
action over the states each visits, under the protocol of compute_visitation.py (reset at low stress, 90 steps;
20 episodes, seed 42). Writes results/moderate_action12k.csv.

    python compute_moderate_action.py [folder that holds policies/; default results, or published_results]
"""
import os, sys, glob, json
from multiprocessing import Pool
import numpy as np, pandas as pd
import synth, pipeline as rl
HERE = os.path.dirname(os.path.abspath(__file__))


def score(f):
    z = np.load(f); P = json.loads(str(z["params"])); w = int(z["world"])
    matrix, clustered, masks, _ = synth.make_world(w, **P); synth.install_masks(masks)
    R = rl.build_reward(clustered)
    cellof = {rl.encode(*k, st): (e["is_blank"], e["true_action"]) for k, e in matrix.items() for st in range(3)}
    learner = z["ql"]
    moderate = np.array([learner[s - s % 3 + 1] for s in range(len(learner))])   # s % 3: 0 low, 1 moderate, 2 high
    row = dict(**P, world=w)
    for name, pol in (("ql", learner), ("mod", moderate)):
        np.random.seed(42); env = rl.FarmEnv(R, clustered); steps = low = hit = n = 0; total = 0.0
        for _ in range(20):
            s = env.reset(); done = False
            while not done:
                valid = env.valid_actions(); a = pol[s]
                if a not in valid: a = valid[0]
                steps += 1; low += s % 3 == 0; blank, ta = cellof[s]
                if not blank: n += 1; hit += a == ta
                s, r, done = env.step(a); total += r
        cells = [s for s in range(0, len(pol), 3) if not cellof[s][0]]
        row.update({f"{name}_visit_fid": 100 * hit / n, f"{name}_share_low": 100 * low / steps, f"{name}_reward": total / 20,
                    f"{name}_low_cell_fid": 100 * np.mean([pol[s] == cellof[s][1] for s in cells])})
    return row


if __name__ == "__main__":
    src = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "results", "policies")
    files = [f for t in ("ql5", "ql20") for f in sorted(glob.glob(os.path.join(src, t, "*.npz")))]
    with Pool() as pool: d = pd.DataFrame(pool.map(score, files, chunksize=8))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    d.to_csv(os.path.join(HERE, "results", "moderate_action12k.csv"), index=False)
    cols = [f"{p}_{c}" for p in ("ql", "mod") for c in ("visit_fid", "low_cell_fid", "share_low", "reward")]
    print(len(d), "policies; mean, and standard error over the simulated experts")
    print(pd.DataFrame({"mean": d[cols].mean(), "se": d.groupby("world")[cols].mean().sem()}).round(1).to_string())
