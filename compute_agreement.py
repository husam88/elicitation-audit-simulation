"""compute_agreement.py — agreement between each saved 12,000-episode learner policy and its optimum at each stress
level (non-blank cells), for the 640 learner-tier worlds. Writes results/agree12k.csv."""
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
    row = dict(**P, world=w)
    for pre, st in (('lo_', 0), ('', 1), ('hi_', 2)):
        row[pre + 'ql_vs_vi'] = 100 * float(np.mean([rl.masked(z['ql'], rl.encode(sp, pf, hz, st), hz) == rl.masked(z['vi'], rl.encode(sp, pf, hz, st), hz)
                                                    for (sp, pf, hz), e in matrix.items() if not e['is_blank']]))
    rows.append(row)
with open(os.path.join(HERE, 'results', 'agree12k.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
import pandas as pd
d = pd.DataFrame(rows); print(len(d), d[['lo_ql_vs_vi', 'ql_vs_vi', 'hi_ql_vs_vi']].mean().round(1).to_dict())
