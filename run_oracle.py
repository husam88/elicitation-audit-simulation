"""run_oracle.py — the best achievable policy: value iteration with every cell quantified at its true loss (q = 1,
no dark hazards), full coverage, no misreading and the correct mask. Fidelity to the true action at each stress level,
ten worlds. Writes results/oracle.csv. VI only (no learner), a few seconds per world."""
import os, sys, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth, pipeline as rl
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
rows = []
for w in range(10):
    matrix, clustered, masks, info = synth.make_world(w, q=1.0, selectivity=0.0, n_dark=0, coverage=1.0, mask_err=0,
                                                      misread=0.0, prior_pct=18.4)
    synth.install_masks(masks); R = rl.build_reward(clustered); pol, _, _ = rl.run_vi(R, clustered)
    rows.append(dict(world=w, **{f"{p}tru_all": synth.score(pol, matrix, clustered, st)["tru_all"]
                                 for p, st in (("lo_", 0), ("", 1), ("hi_", 2))}))
with open(os.path.join(HERE, "results", "oracle.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
print({k: round(float(np.mean([r[k] for r in rows])), 1) for k in rows[0] if k != "world"})
