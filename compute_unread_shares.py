"""compute_unread_shares.py - the share of unread cells among unquantified minus quantified cells, for the 640
learner-tier worlds. Observable gradient (ql_enc_gap) + unread_diff approximates the gradient against the truth
(ql_tru_gap). Writes results/unread_diff.csv."""
import os, csv, itertools
import numpy as np
import synth
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)


def unread(cells):
    return 100 * np.mean([(not e["read"]) and e["true_action"] != 0 for e in cells])


rows = []
for q, s, c, m, p, w in itertools.product([0.217, 0.5], [0.0, 1.5], [0.82, 1.0], [0, 2], [5.0, 18.4], range(20)):
    P = dict(q=q, selectivity=s, n_dark=7, coverage=c, mask_err=m, misread=0.0, prior_pct=p)
    cells = [e for e in synth.make_world(w, **P)[0].values() if not e["is_blank"]]
    rows.append(dict(**P, world=w, unread_diff=unread([e for e in cells if not e["has_numeric"]]) - unread([e for e in cells if e["has_numeric"]])))
with open(os.path.join(HERE, "results", "unread_diff.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
print(len(rows), "worlds, mean difference", round(float(np.mean([r["unread_diff"] for r in rows])), 2))
