"""compute_visitation.py — stress-level visitation and visit-weighted fidelity of the 640 saved 12,000-episode
policies (learner tier) and their optima, under the evaluation protocol (eval_policy: reset at low stress, 90 steps;
20 episodes, seed 42). Writes results/visitation12k.csv."""
import os, sys, csv, glob, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth, pipeline as rl
SRC = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else 'results')   # folder that holds policies/
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
rows = []
for f in sorted(glob.glob(os.path.join(SRC, 'policies', 'ql5', '*.npz'))) + sorted(glob.glob(os.path.join(SRC, 'policies', 'ql20', '*.npz'))):
    z = np.load(f); P = json.loads(str(z['params'])); w = int(z['world'])
    matrix, clustered, masks, info = synth.make_world(w, **P); synth.install_masks(masks)
    R = rl.build_reward(clustered)
    cellof = {rl.encode(sp, pf, hz, st): (e['is_blank'], e['true_action']) for (sp, pf, hz), e in matrix.items() for st in range(3)}
    row = dict(**P, world=w)
    for name in ('ql', 'vi'):
        pol = z[name]; np.random.seed(42); env = rl.FarmEnv(R, clustered); cnt = np.zeros(3); hit = n_ = 0
        for _ in range(20):
            s = env.reset(); done = False
            while not done:
                valid = env.valid_actions(); a = pol[s]
                if a not in valid: a = valid[0]
                cnt[s % 3] += 1; blank, ta = cellof[s]
                if not blank: n_ += 1; hit += (a == ta)
                s, r, done = env.step(a)
        row.update({f'{name}_share_low': 100 * cnt[0] / cnt.sum(), f'{name}_share_mod': 100 * cnt[1] / cnt.sum(),
                    f'{name}_share_high': 100 * cnt[2] / cnt.sum(), f'{name}_visit_fid': 100 * hit / n_})
    rows.append(row)
with open(os.path.join(HERE, 'results', 'visitation12k.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
import pandas as pd
d = pd.DataFrame(rows); print(len(d), d[[c for c in d.columns if 'share' in c or 'visit' in c]].mean().round(1).to_dict())
