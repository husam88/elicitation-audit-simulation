# Elicitation audit simulation

Python code and run-level results for a simulation study of agreement-based audits of reinforcement-learning policies.

Each simulated world has a known true action in every cell of a 5 x 6 x 14 grid. An elicitation and an encoding are drawn
from it, a reward-optimal policy and a Q-learning policy are built from the encoding, and both are scored against the
encoding (what an audit can see) and against the truth (what it cannot).

## Files

| File | Role |
|---|---|
| `synth.py` | draws a world (truth, elicitation, encoding, masks) and scores a policy |
| `pipeline.py`, `config.py` | reward, value iteration, Q-learning and evaluation |
| `run_all.py` | runs every tier in parallel and can be restarted |
| `run_sim.py`, `run_followup.py`, `run_converged.py`, `run_lockin.py` | the tiers |
| `run_oracle.py` | the best achievable policy |
| `compute_visitation.py`, `compute_agreement.py`, `compute_action_gap.py` | scores of saved policies: states visited, agreement with the optimum, action gaps |
| `compute_moderate_action.py` | the learner's moderate-stress action used at every stress level, scored over the states visited |
| `compute_unread_shares.py` | the unread-share difference used to correct the gradient |
| `compute_checks.py` | baselines, spread between simulated experts, and where the correction holds |
| `published_results/` | one CSV per tier, one row per run, and the 640 learner-tier policies |

In the CSV files, `vi` is the optimum and `ql` the learner; `lo_` and `hi_` mean low and high stress, and no prefix means
moderate stress. `enc_all` is agreement with the encoding, `tru_all` fidelity to the true action, `enc_gap` the observable
gradient, `tru_gap` the gradient against the truth, and `visit_fid` visit-weighted fidelity (all in %, or points for gaps).

| CSV | Tier |
|---|---|
| `vi`, `vimap` | optimum, phase map |
| `ql5` + `ql20` | learner, worlds 0-4 and 5-19 |
| `prior`, `budget`, `replica`, `converged` | learner at other prior losses, training budgets, matrix-like settings, and longer training |
| `uncoupled_*`, `depnone_*`, `misread_vi`, `instrument`, `lockin`, `startstate` | follow-up analyses |
| `visitation12k`, `moderate_action12k` | saved learner-tier policies scored over the states visited: as trained, and with the moderate-stress action everywhere |

Some tiers share runs: the files hold 9,561 distinct runs, not counting retrainings of existing worlds.

## Run

```
pip install -r requirements.txt
python run_all.py            # every tier; several hours. Optional argument: number of workers
python run_oracle.py
python run_followup.py startstate
python compute_visitation.py
python compute_agreement.py
python compute_action_gap.py
python compute_moderate_action.py
python compute_unread_shares.py
python compute_checks.py
```

New output goes to `results/`. To re-score the published policies without training, add the folder name, for example
`python compute_visitation.py published_results`. World *k* uses seed *k*, so the same runs give the same rows.

## Not included

The real expert matrix is an unpublished report used with permission, so it is not distributed, and neither are the scripts
that read it. The simulation does not use it.

## Licence

MIT, see `LICENSE`.
