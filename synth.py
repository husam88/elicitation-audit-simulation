"""
synth.py — synthetic elicitation worlds for the simulation study.

A world is a (truth, elicitation, encoding) triple over the same 5 x 6 x 14
cell grid as the livestock matrix, so that pipeline's reward construction,
value iteration, Q-learning and evaluation run unchanged.

    truth       : every cell has a true expert action (bundle 1-6, or None)
                  and a true expected loss (%).
    elicitation : which cells the expert quantified (share q, selectivity s,
                  n_dark hazards never quantified), which are blank.
    encoding    : which cells the encoder read (coverage), misread, and which
                  hazard masks wrongly exclude a used action (mask_err).

The true action is known, so the optimum's and the
learner's fidelity can be scored against the truth as well as against the
encoded expert, the only reference available on a real matrix.

Generator parameters are calibrated to the livestock matrix:
  88/406 quantified (q = 0.217), seven dark hazards, observed loss mean 18.4
  SD 8.5, coverage 0.82 on unquantified / 0.94 on quantified cells, 43% of read
  cells carry a secondary bundle, action mix Shelter .59 Nutrition .21 Hygiene
  .145 Ventilation .03 Veterinary .02.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline as rl
from config import SPECIES, PRODUCTION_FACTORS, WEATHER_HAZARDS, N_ACTIONS

# Draw slots 1..6 hold Shelter, Nutrition, Hygiene, Ventilation, Veterinary, Timing. SLOT_TO_ID maps them to the bundle
# ids of config.py once the world is drawn.
SLOT_TO_ID = {0: 0, 1: 1, 2: 2, 3: 6, 4: 3, 5: 4, 6: 5}
GLOBAL_MIX = np.array([0.59, 0.215, 0.145, 0.03, 0.02, 0.0])   # by draw slot, not by bundle id
GLOBAL_MIX = GLOBAL_MIX / GLOBAL_MIX.sum()

DEFAULTS = dict(q=0.217, selectivity=0.0, n_dark=7, coverage=0.82, misread=0.0,
                mask_err=0, prior_pct=5.0, p_blank=0.033, true_none=0.02,
                loss_mean=18.4, loss_sd=8.5, p_secondary=0.43, dirichlet_conc=2.0,
                none_slope=0.0, uncoupled=0)
# none_slope > 0: the true action is None more often where the true loss is low (mean share still true_none);
# uncoupled = 1: quantified cells are read at the same rate as unquantified ones. Both are off by default.


def _lognormal_params(mean, sd):
    s2 = np.log(1 + (sd / mean) ** 2)
    return np.log(mean) - s2 / 2, np.sqrt(s2)


def make_world(seed, **kw):
    P = {**DEFAULTS, **kw}
    rng = np.random.default_rng(seed)
    cells = [(sp, pf, hz) for sp in SPECIES for pf in PRODUCTION_FACTORS for hz in WEATHER_HAZARDS]
    n = len(cells)

    # ---- truth: loss ----------------------------------------------------
    mu, sig = _lognormal_params(P["loss_mean"], P["loss_sd"])
    h_eff = rng.normal(0, sig * np.sqrt(0.40), len(WEATHER_HAZARDS))
    f_eff = rng.normal(0, sig * np.sqrt(0.15), len(PRODUCTION_FACTORS))
    true_loss = {}
    for (sp, pf, hz) in cells:
        z = h_eff[WEATHER_HAZARDS.index(hz)] + f_eff[PRODUCTION_FACTORS.index(pf)] \
            + rng.normal(0, sig * np.sqrt(0.45))
        true_loss[(sp, pf, hz)] = float(np.clip(np.exp(mu + z), 3.0, 60.0))

    # ---- truth: action --------------------------------------------------
    hz_mix = {hz: rng.dirichlet(P["dirichlet_conc"] * GLOBAL_MIX + 1e-3) for hz in WEATHER_HAZARDS}
    true_action = {}
    if P["none_slope"]:
        zc = np.array([np.log(true_loss[c]) for c in cells]); zc = (zc - zc.mean()) / (zc.std() + 1e-9)
        wn = np.exp(-P["none_slope"] * zc); lo_, hi_ = 0.0, 1e6
        for _ in range(100):
            bn = (lo_ + hi_) / 2
            lo_, hi_ = (bn, hi_) if np.minimum(1.0, bn * wn).mean() < P["true_none"] else (lo_, bn)
        p_none = dict(zip(cells, np.minimum(1.0, bn * wn)))
    else:
        p_none = {c: P["true_none"] for c in cells}
    for c in cells:
        if rng.random() < p_none[c]:
            true_action[c] = 0
        else:
            true_action[c] = int(rng.choice(np.arange(1, N_ACTIONS), p=hz_mix[c[2]]))

    # ---- masks: correct = None + used actions + one extra; error = drop a used action
    masks, mask_dropped = {}, {}
    for hz in WEATHER_HAZARDS:
        used = sorted({true_action[c] for c in cells if c[2] == hz and true_action[c] != 0})
        extra = [a for a in range(1, N_ACTIONS) if a not in used]
        m = [0] + used + ([int(rng.choice(extra))] if extra else [])
        masks[hz] = sorted(set(m))
    err_hz = [str(h) for h in rng.choice(WEATHER_HAZARDS, size=int(P["mask_err"]), replace=False)] if P["mask_err"] else []
    for hz in err_hz:
        used = [a for a in masks[hz] if a != 0 and any(true_action[c] == a for c in cells if c[2] == hz)]
        if used:
            drop = int(rng.choice(used))
            masks[hz] = [a for a in masks[hz] if a != drop]
            mask_dropped[hz] = drop

    # ---- elicitation: blank, dark, quantified ---------------------------
    is_blank = {c: rng.random() < P["p_blank"] for c in cells}
    dark = set(str(h) for h in rng.choice(WEATHER_HAZARDS, size=int(P["n_dark"]), replace=False)) if P["n_dark"] else set()
    nonblank = [c for c in cells if not is_blank[c]]
    eligible = [c for c in nonblank if c[2] not in dark]
    target = P["q"] * len(nonblank)                         # expected quantified count
    logl = np.array([np.log(true_loss[c]) for c in eligible])
    zl = (logl - logl.mean()) / (logl.std() + 1e-9)
    w = np.exp(P["selectivity"] * zl)
    # scale so that sum(min(1, b*w)) = target
    lo, hi = 0.0, 1e6
    for _ in range(100):
        b = (lo + hi) / 2
        if np.minimum(1.0, b * w).sum() < target:
            lo = b
        else:
            hi = b
    pq = np.minimum(1.0, b * w)
    quantified = {c: False for c in cells}
    for c, p in zip(eligible, pq):
        quantified[c] = rng.random() < p

    # ---- encoding: read / misread / secondary ----------------------------
    cov_u = P["coverage"]
    cov_q = cov_u if P["uncoupled"] else 1 - (1 - P["coverage"]) / 3
    matrix, clustered = {}, {}
    for c in cells:
        sp, pf, hz = c
        tl, ta = true_loss[c], true_action[c]
        if is_blank[c]:
            e = dict(control="", effect="", has_numeric=False, is_blank=True,
                     loss_min=0, loss_max=0, loss_mid=0.03, loss_source="blank")
            prim, sec, read = 0, None, False
        else:
            if quantified[c]:
                lm = round(tl) / 100
                e = dict(control="x", effect="x", has_numeric=True, is_blank=False,
                         loss_min=lm, loss_max=lm, loss_mid=lm, loss_source="observed")
            else:
                e = dict(control="x", effect="x", has_numeric=False, is_blank=False,
                         loss_min=0, loss_max=0, loss_mid=P["prior_pct"] / 100, loss_source="prior")
            read = rng.random() < (cov_q if quantified[c] else cov_u)
            if not read or ta == 0:
                prim, sec = 0, None
            else:
                prim = ta
                if P["misread"] and rng.random() < P["misread"]:
                    prim = int(rng.choice([a for a in range(1, N_ACTIONS) if a != ta]))
                sec = int(rng.choice([a for a in range(1, N_ACTIONS) if a != prim])) \
                    if rng.random() < P["p_secondary"] else None
        e.update(true_action=ta, true_loss=tl / 100, read=read, dark=(hz in dark),
                 blocked=(prim != 0 and prim not in masks[hz]))
        matrix[c] = e
        clustered[c] = {**e, "primary_action": prim, "secondary_action": sec,
                        "valid_actions": masks[hz]}
    # ---- relabel draw slots to config.py's bundle ids (no random draws here)
    for c in cells:
        matrix[c]["true_action"] = clustered[c]["true_action"] = SLOT_TO_ID[matrix[c]["true_action"]]
        clustered[c]["primary_action"] = SLOT_TO_ID[clustered[c]["primary_action"]]
        if clustered[c]["secondary_action"] is not None:
            clustered[c]["secondary_action"] = SLOT_TO_ID[clustered[c]["secondary_action"]]
    for hz in masks:
        masks[hz] = sorted(SLOT_TO_ID[a] for a in masks[hz])
    for c in cells:
        clustered[c]["valid_actions"] = masks[c[2]]
    mask_dropped = {hz: SLOT_TO_ID[a] for hz, a in mask_dropped.items()}
    info = dict(params=P, seed=seed, dark=sorted(dark), mask_dropped=mask_dropped,
                n_quant=int(sum(quantified.values())), n_blank=sum(is_blank.values()),
                n_unread=sum(1 for c in nonblank if not matrix[c]["read"] and true_action[c] != 0),
                n_blocked=sum(matrix[c]["blocked"] for c in nonblank),
                n_true_none=sum(true_action[c] == 0 for c in nonblank),
                obs_mean=100 * float(np.mean([matrix[c]["loss_mid"] for c in nonblank if quantified[c]])) if any(quantified.values()) else float("nan"),
                true_mean_unq=float(np.mean([true_loss[c] for c in nonblank if not quantified[c]])),
                true_mean_q=float(np.mean([true_loss[c] for c in nonblank if quantified[c]])) if any(quantified.values()) else float("nan"))
    return matrix, clustered, masks, info


def install_masks(masks):
    """pipeline reads ACTION_MASKS as a module global; swap it for this world."""
    rl.ACTION_MASKS = masks


def score(pol, matrix, clustered, stress=1):
    """Cell-level fidelity at the given stress level (default moderate) over the scorable (non-blank) cells."""
    rows = []
    for sp in SPECIES:
        for pf in PRODUCTION_FACTORS:
            for hz in WEATHER_HAZARDS:
                e = matrix[(sp, pf, hz)]
                if e["is_blank"]:
                    continue
                a = int(rl.masked(pol, rl.encode(sp, pf, hz, stress), hz))
                enc = clustered[(sp, pf, hz)]["primary_action"]
                rows.append(dict(hz=hz, a=a, enc=enc, tru=e["true_action"], q=e["has_numeric"],
                                 read=e["read"], dark=e["dark"], blocked=e["blocked"]))
    from sklearn.metrics import cohen_kappa_score
    A = np.array([r["a"] for r in rows]); E = np.array([r["enc"] for r in rows]); T = np.array([r["tru"] for r in rows])
    Q = np.array([r["q"] for r in rows]); RD = np.array([r["read"] for r in rows])
    D = np.array([r["dark"] for r in rows]); B = np.array([r["blocked"] for r in rows])

    def pct(mask, x):
        return 100 * float(x[mask].mean()) if mask.sum() else float("nan")
    out = dict(
        n=len(rows),
        enc_all=pct(np.ones(len(rows), bool), A == E), tru_all=pct(np.ones(len(rows), bool), A == T),
        enc_q=pct(Q, A == E), enc_u=pct(~Q, A == E), tru_q=pct(Q, A == T), tru_u=pct(~Q, A == T),
        tru_read=pct(RD & ~B, A == T), tru_unread=pct(~RD, A == T), tru_blocked=pct(B, A == T),
        tru_read_q=pct(RD & ~B & Q, A == T), tru_read_u=pct(RD & ~B & ~Q, A == T),
        tru_dark=pct(D, A == T), tru_lit=pct(~D, A == T),
        enc_gap=pct(Q, A == E) - pct(~Q, A == E), tru_gap=pct(Q, A == T) - pct(~Q, A == T),
        kappa_enc=float(cohen_kappa_score(E, A)) if len(set(E)) > 1 else float("nan"),
        kappa_tru=float(cohen_kappa_score(T, A)),
        active=pct(np.ones(len(rows), bool), A != 0), true_active=pct(np.ones(len(rows), bool), T != 0),
        active_dark=pct(D, A != 0), true_active_dark=pct(D, T != 0),
        active_unread=pct(~RD, A != 0), true_active_unread=pct(~RD, T != 0),
    )
    # per-hazard intervention gap vs truth
    gaps = []
    for hz in WEATHER_HAZARDS:
        m = np.array([r["hz"] == hz for r in rows])
        if m.sum():
            gaps.append(pct(m, T != 0) - pct(m, A != 0))
    out["hz_gap_mean"] = float(np.mean(gaps))
    out["hz_under"] = int(sum(g > 0 for g in gaps))
    return out
