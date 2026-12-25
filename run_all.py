"""run_all.py - every simulation tier in parallel, resumable.   python run_all.py [workers]

Only the parent process writes the CSV files; finished runs are skipped on restart. Stage 2 (instrument) needs the
learner-tier policies of stage 1.
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import sys, csv, time, itertools, traceback
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results")
SIM = ["vi", "vimap", "uncoupled_vi", "depnone_vi", "misread_vi", "ql5", "ql20", "prior", "budget", "replica", "uncoupled_ql", "depnone_ql"]


def jobs():
    import run_followup, run_sim, run_converged as rc
    base = ["q", "selectivity", "n_dark", "coverage", "mask_err", "misread", "prior_pct"]
    s1 = []
    for mode in SIM:
        g = run_sim.GRIDS[mode]
        s1 += [("sim", mode, dict(zip(g, v))) for v in itertools.product(*g.values())]
    s1 += [("conv", "converged", (c, w, e)) for c, w, e in rc.runs]
    s1 += [("lock", "lockin", (v, p, c, w)) for v in ("baseline", "optimistic", "decaying") for p in (5.0, 18.4) for c in (0.82, 1.0) for w in range(10)]
    s2 = [("inst", "instrument", (p, c, w)) for p in (5.0, 18.4) for c in (0.82, 1.0) for w in range(10)]
    return s1, s2


def cost(j):
    return j[2]["episodes"] if j[0] == "sim" else j[2][2] if j[0] == "conv" else 12000


def ident(j):
    return j[1] + "|" + repr(j[2])


def run(j):
    import run_sim, run_followup, run_converged as rc, run_lockin as rl_
    try:
        if j[0] == "sim":
            base = ["q", "selectivity", "n_dark", "coverage", "mask_err", "misread", "prior_pct"]
            run_sim.FACTORS = [k for k in base + ["true_none", "none_slope", "uncoupled"] if k in j[2]]
            r = run_sim.run_one({**j[2], "mode": j[1]}); r.pop("mode", None); return j, [r], None
        if j[0] == "conv":
            return j, [rc.run_cell(*j[2])], None
        if j[0] == "lock":
            return j, [rl_.run_variant(*j[2])], None
        return j, run_followup.instrument_one(*j[2]), None
    except Exception:
        return j, [], traceback.format_exc()


def append(path, rows):
    for k in range(60):                                   # a sync client can lock a file for a moment
        try:
            new = not os.path.exists(path) or os.path.getsize(path) == 0
            with open(path, "a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                if new:
                    w.writeheader()
                w.writerows(rows)
            return
        except PermissionError:
            time.sleep(1)
    raise RuntimeError("cannot write " + path)


def main(n):
    os.makedirs(RES, exist_ok=True)
    log = os.path.join(RES, "_done.txt"); done = set(open(log, encoding="utf-8").read().splitlines()) if os.path.exists(log) else set()
    order = {}
    for stage, js in enumerate(jobs(), 1):
        for i, j in enumerate(js):
            order[ident(j)] = i
        todo = sorted((j for j in js if ident(j) not in done), key=lambda j: -cost(j))
        t0 = time.time(); units = sum(max(cost(j), 300) for j in todo); u = 0; bad = 0; last = 0
        print(f"stage {stage}: {len(todo)} of {len(js)} to run", flush=True)
        with Pool(n) as P:
            for k, (j, rows, err) in enumerate(P.imap_unordered(run, todo), 1):
                u += max(cost(j), 300)
                if err:
                    bad += 1; print("FAILED", ident(j), err, flush=True); continue
                append(os.path.join(RES, j[1] + ".csv"), rows)
                with open(log, "a", encoding="utf-8") as fh:
                    fh.write(ident(j) + "\n")
                if time.time() - last > 120:
                    last = time.time(); el = last - t0
                    print(f"{k}/{len(todo)} jobs, {100*u/units:.0f}% of work, {el/60:.0f} min, about {el*(units-u)/u/60:.0f} min left", flush=True)
        print(f"stage {stage} finished in {(time.time()-t0)/60:.0f} min, {bad} failed", flush=True)
        if bad:
            raise SystemExit(1)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 2))
