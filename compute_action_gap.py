"""compute_action_gap.py — does the learner fail where the action gap is small, and is the gap smallest where a
well-acting policy spends its time? For the 160 saved 12,000-episode policies of results/policies/ql5 (worlds 0-4 of
every learner-tier cell): the optimum's action gap (best minus second-best admissible Q) in every non-blank state at each
stress level, and whether the learner's greedy action equals the optimum's there. Writes results/action_gap.csv."""
import os, sys, glob, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth, pipeline as rl
SRC = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else 'results')   # folder that holds policies/
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
rows = []
for f in sorted(glob.glob(os.path.join(SRC, 'policies', 'ql5', '*.npz'))):
    z = np.load(f); P = json.loads(str(z['params'])); w = int(z['world'])
    matrix, clustered, masks, info = synth.make_world(w, **P); synth.install_masks(masks)
    R = rl.build_reward(clustered); vpol, Q, _ = rl.run_vi(R, clustered)
    for (sp, pf, hz), e in matrix.items():
        if e['is_blank']:
            continue
        for st in range(3):
            s = rl.encode(sp, pf, hz, st); q = np.sort(Q[s][np.isfinite(Q[s])])[::-1]
            gap = q[0] - q[1] if len(q) > 1 else np.nan
            rows.append(dict(prior=P['prior_pct'], coverage=P['coverage'], world=w, stress=st, gap=gap,
                             agree=int(rl.masked(z['ql'], s, hz) == rl.masked(z['vi'], s, hz)),
                             quantified=int(e['has_numeric'])))
d = pd.DataFrame(rows); d.to_csv(os.path.join(HERE, 'results', 'action_gap.csv'), index=False)
print(len(d), 'state rows from', d.groupby(['prior', 'coverage', 'world']).ngroups, 'worlds')
