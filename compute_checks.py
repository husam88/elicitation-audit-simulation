"""compute_checks.py - reference points for reading the learner-tier results, from the published run-level files.

1. Baselines: how often a random admissible action, and always advising Shelter where the mask admits it, match the true
   action and the encoding (twenty worlds, the learner tier's settings).
2. The learner tier at the setting closest to the livestock matrix (q 0.217, selectivity 1.5, coverage 0.82, two mask
   errors), with the spread over the twenty simulated experts.
3. The gradient correction (observable gradient + unread-share difference) at each stress level.
4. Coverage 0.82 against 1.0, paired on every other setting: agreement with the encoding and fidelity to the truth.
5. Visit-weighted fidelity against training budget.

    python compute_checks.py [folder with the CSV files; default results, or published_results]
"""
import os, sys, itertools
import numpy as np, pandas as pd
import synth
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "results")
K = ["q", "selectivity", "coverage", "mask_err", "prior_pct", "world"]
rd = lambda f: pd.read_csv(os.path.join(D, f + ".csv"))

rows = []
for q, s, c, m, w in itertools.product([0.217, 0.5], [0.0, 1.5], [0.82, 1.0], [0, 2], range(20)):
    M, C, masks, _ = synth.make_world(w, q=q, selectivity=s, coverage=c, mask_err=m)
    cells = [k for k in M if not M[k]["is_blank"]]
    pick = [1 if 1 in masks[k[2]] else masks[k[2]][0] for k in cells]
    tru = [M[k]["true_action"] for k in cells]; enc = [C[k]["primary_action"] for k in cells]
    rows.append(dict(world=w, random_true=100 * np.mean([(t in masks[k[2]]) / len(masks[k[2]]) for k, t in zip(cells, tru)]),
                     random_enc=100 * np.mean([(t in masks[k[2]]) / len(masks[k[2]]) for k, t in zip(cells, enc)]),
                     shelter_true=100 * np.mean([a == t for a, t in zip(pick, tru)]),
                     shelter_enc=100 * np.mean([a == t for a, t in zip(pick, enc)])))
b = pd.DataFrame(rows).groupby("world").mean()
print("1. baselines (%), mean and standard error over experts\n", pd.DataFrame({"mean": b.mean(), "se": b.sem()}).round(1), "\n")

d = pd.concat([rd("ql5"), rd("ql20")]).merge(rd("unread_diff")[K + ["unread_diff"]], on=K)
v = rd("visitation12k"); d = d.merge(v[K + ["ql_visit_fid", "vi_visit_fid"]], on=K)
x = d[(d.q == 0.217) & (d.selectivity == 1.5) & (d.coverage == 0.82) & (d.mask_err == 2)]
cols = ["ql_enc_all", "ql_tru_all", "ql_visit_fid", "vi_visit_fid", "ql_enc_gap", "ql_tru_gap"]
print("2. setting closest to the livestock matrix\n", x.groupby("prior_pct")[cols].agg(["mean", "std", "min", "max"]).round(1).T, "\n")

print("3. gradient correction by stress level (learner tier at coverage 0.82)")
c = d[d.coverage == 0.82]
for pre, name in (("lo_", "low"), ("", "moderate"), ("hi_", "high")):
    for pol in ("ql", "vi"):
        e = c[f"{pre}{pol}_tru_gap"] - c[f"{pre}{pol}_enc_gap"] - c.unread_diff
        print(f"   {name:9s}{pol}: acts in {c[f'{pre}{pol}_active_unread'].mean():5.1f}% of unread cells; mean error {e.mean():+6.2f}, mean |error| {e.abs().mean():5.2f}")

p = c.merge(d[d.coverage == 1.0], on=[k for k in K if k != "coverage"], suffixes=("_a", "_b"))
print(f"\n4. learner, coverage 0.82 against 1.0: agreement at least as high in {(p.ql_enc_all_a >= p.ql_enc_all_b).sum()} of {len(p)} pairs, "
      f"difference {(p.ql_enc_all_a - p.ql_enc_all_b).mean():+.1f}; fidelity difference {(p.ql_tru_all_a - p.ql_tru_all_b).mean():+.1f}\n")

r = rd("converged"); big = r[r.episodes == 120000][K].drop_duplicates()
t = pd.concat([r[K + ["episodes", "ql_visit_fid"]], v[K + ["ql_visit_fid"]].assign(episodes=12000)]).merge(big, on=K)
print("5. visit-weighted fidelity by budget (sixteen runs, two worlds)\n", t.groupby(["episodes", "prior_pct"]).ql_visit_fid.agg(["mean", "count"]).unstack().round(1))
print("   optimum\n", v.merge(big, on=K).groupby("prior_pct").vi_visit_fid.mean().round(1).to_string())
