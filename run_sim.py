"""run_sim.py - factorial tiers of the simulation (the grids are in GRIDS).

    python run_sim.py vi prior replica      # one or more tiers, one after the other
    python run_all.py                       # every tier, in parallel

Each run adds one row to results/<tier>.csv; finished rows are skipped on restart. Learner policies are saved in
results/policies/<tier>/.
"""
import os, sys, csv, time, itertools, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import synth, pipeline as rl

FACTORS = ["q", "selectivity", "n_dark", "coverage", "mask_err", "misread", "prior_pct"]
INFO = ["n_quant", "n_blank", "n_unread", "n_blocked", "n_true_none", "obs_mean", "true_mean_q", "true_mean_unq"]

GRIDS = {
    "vi": dict(q=[0.1, 0.217, 0.4, 0.7, 1.0], selectivity=[0.0, 1.5], n_dark=[0, 7],
               coverage=[0.5, 0.82, 1.0], mask_err=[0, 2, 5], misread=[0.0, 0.1],
               prior_pct=[5.0, 18.4], world=list(range(10)), episodes=[0]),
    "prior": dict(q=[0.217], selectivity=[1.5], n_dark=[7], coverage=[0.82], mask_err=[2],
                  misread=[0.0], prior_pct=[3.0, 5.0, 8.0, 12.0, 18.4, 25.0, 35.0],
                  world=list(range(3)), episodes=[12000]),
    "budget": dict(q=[0.217], selectivity=[1.5], n_dark=[7], coverage=[0.82], mask_err=[2],
                   misread=[0.0], prior_pct=[5.0, 18.4], world=list(range(3)),
                   episodes=[12000, 36000]),
    # learner factorial, 5 worlds per cell, scored at all three stress levels, policies saved
    "ql5": dict(q=[0.217, 0.5], selectivity=[0.0, 1.5], n_dark=[7], coverage=[0.82, 1.0],
                mask_err=[0, 2], misread=[0.0], prior_pct=[5.0, 18.4], world=list(range(5)),
                episodes=[12000]),
    # fine coverage x mask grid for the optimum's phase map (misread 0, calibrated elsewhere)
    "vimap": dict(q=[0.217], selectivity=[1.5], n_dark=[7], coverage=[0.3, 0.4, 0.5, 0.6, 0.7, 0.82, 0.9, 1.0],
                  mask_err=[0, 1, 2, 3, 4, 5, 6], misread=[0.0], prior_pct=[5.0], world=list(range(10)), episodes=[0]),
    # learner factorial, worlds 5-19 (adds to ql5 for 20 worlds per cell)
    "ql20": dict(q=[0.217, 0.5], selectivity=[0.0, 1.5], n_dark=[7], coverage=[0.82, 1.0],
                 mask_err=[0, 2], misread=[0.0], prior_pct=[5.0, 18.4], world=list(range(5, 20)),
                 episodes=[12000]),
    # replica of the real matrix's counts (~88 quantified, ~60 unread, ~40 blocked, 7 dark)
    "replica": dict(q=[0.217], selectivity=[1.5], n_dark=[7], coverage=[0.82], mask_err=[4],
                    misread=[0.0], prior_pct=[5.0, 18.4], world=list(range(5)), episodes=[12000]),
}


def run_one(cfg):
    world = cfg["world"]
    kw = {k: cfg[k] for k in FACTORS}
    matrix, clustered, masks, info = synth.make_world(world, **kw)
    synth.install_masks(masks)
    R = rl.build_reward(clustered)
    vi_pol, _, _ = rl.run_vi(R, clustered)
    row = {**cfg, **{k: info[k] for k in INFO}, "n_mask_err_hz": len(info["mask_dropped"])}
    for pre, st in (("vi_", 1), ("lo_vi_", 0), ("hi_vi_", 2)):
        row.update({pre + k: v for k, v in synth.score(vi_pol, matrix, clustered, st).items()})
    if cfg["episodes"]:
        t = time.time()
        Q, _, snaps = rl.train_q(R, clustered, seed=world, n_episodes=cfg["episodes"],
                                 snapshots_at=(cfg["episodes"] - 2000, cfg["episodes"] - 1000, cfg["episodes"]))
        ql_pol = rl.greedy_policy(Q)
        for pre, st in (("ql_", 1), ("lo_ql_", 0), ("hi_ql_", 2)):
            row.update({pre + k: v for k, v in synth.score(ql_pol, matrix, clustered, st).items()})
        pdir = os.path.join(HERE, "results", "policies", cfg.get("mode", "x"))
        os.makedirs(pdir, exist_ok=True)
        pfile = os.path.join(pdir, "_".join(str(cfg[k]) for k in FACTORS + ["world", "episodes"]) + ".npz")
        np.savez_compressed(pfile,
                            vi=vi_pol, ql=ql_pol, world=world, params=json.dumps({k: cfg[k] for k in FACTORS}))
        row["ql_vs_vi"] = 100 * float(np.mean([
            rl.masked(ql_pol, rl.encode(sp, pf, hz, 1), hz) == rl.masked(vi_pol, rl.encode(sp, pf, hz, 1), hz)
            for sp in rl.SPECIES for pf in rl.PRODUCTION_FACTORS for hz in rl.WEATHER_HAZARDS
            if not matrix[(sp, pf, hz)]["is_blank"]]))
        row["vi_reward"] = rl.eval_policy(vi_pol, R, clustered)[0]
        row["ql_reward"] = rl.eval_policy(ql_pol, R, clustered)[0]
        row["rand_reward"] = rl.eval_policy(None, R, clustered, seed=43, random_actor=True)[0]
        pols = [rl.greedy_policy(snaps[k]) for k in sorted(snaps)]
        row["stability"] = int((pols[-2] != pols[-1]).sum()) if len(pols) > 1 else -1
        row["train_s"] = round(time.time() - t, 1)
    return row


def main(mode):
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    grid = GRIDS[mode]
    out = os.path.join(HERE, "results", f"{mode}.csv")
    keys = list(grid.keys())
    done = set()
    if os.path.exists(out):
        with open(out, newline="") as f:
            for r in csv.DictReader(f):
                done.add(tuple(str(float(r[k])) if k != "world" and k != "episodes" else str(int(float(r[k]))) for k in keys))
    combos = list(itertools.product(*[grid[k] for k in keys]))
    print(f"{mode}: {len(combos)} runs, {len(done)} done", flush=True)
    header_written = os.path.exists(out) and os.path.getsize(out) > 0
    t0 = time.time()
    for i, combo in enumerate(combos):
        cfg = dict(zip(keys, combo)); cfg["mode"] = mode
        key = tuple(str(float(cfg[k])) if k != "world" and k != "episodes" else str(int(cfg[k])) for k in keys)
        if key in done:
            continue
        row = run_one(cfg); row.pop("mode", None)
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not header_written:
                w.writeheader(); header_written = True
            w.writerow(row)
        if (i + 1) % 20 == 0 or cfg.get("episodes"):
            print(f"[{i+1}/{len(combos)}] {time.time()-t0:.0f}s  " +
                  " ".join(f"{k}={cfg[k]}" for k in keys) +
                  f"  vi_tru={row['vi_tru_all']:.1f}" +
                  (f" ql_tru={row['ql_tru_all']:.1f} ql_enc_gap={row['ql_enc_gap']:.1f}" if cfg["episodes"] else ""), flush=True)
    print(f"{mode}: DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        main(m)
