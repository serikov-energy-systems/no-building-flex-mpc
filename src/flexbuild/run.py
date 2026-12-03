"""The closed-loop scenario matrix. Every run is saved on its own, so an interrupted batch resumes.

python -m flexbuild.run [workers]
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import building, control, rc, scenario

OUT = scenario.ROOT / "results" / "runs"
SEEDS = (0, 1)


def models_for(variant):
    params = json.loads((scenario.ROOT / "results" / "ep_models.json").read_text())[variant]["excitation_2"]
    return [rc.Model(2, p) for p in params]


def matrix() -> list[dict]:
    jobs = []

    def add(variant, period, seed, controller, window=None, **kw):
        jobs.append(dict(variant=variant, period=period, seed=seed, controller=controller, window=window, **kw))

    for variant in building.VARIANTS:
        for period in scenario.PERIODS:
            for seed in SEEDS:
                for window in (None, "am", "pm"):
                    add(variant, period, seed, "thermostat_setback", window)
                    add(variant, period, seed, "mpc", window)
        add(variant, "test", 0, "thermostat_constant")
        add(variant, "test", 0, "mpc", perfect=True)
        add(variant, "test", 0, "mpc", "am", perfect=True)
    for period in scenario.PERIODS:
        for seed in SEEDS:
            for policy in ("ignore", "honour", "learn"):
                if period == "calibration" and policy != "honour":
                    continue
                for window in (None, "am"):
                    add("new_heavy", period, seed, "mpc", window, policy=policy)
            for window in (None, "am"):
                add("new_heavy", period, seed, "mpc", window, policy="honour", faults=True)
    return jobs


def name(job) -> str:
    parts = [job["variant"], job["period"], f"s{job['seed']}", job["controller"], job.get("window") or "noevent"]
    parts += [job["policy"]] if job.get("policy") else []
    parts += ["perfect"] if job.get("perfect") else []
    parts += ["faults"] if job.get("faults") else []
    return "__".join(parts)


def run_one(job) -> str:
    target = OUT / f"{name(job)}.npz"
    if target.exists():
        return "cached"
    wait_for_memory()
    variant, kw = job["variant"], building.VARIANTS[job["variant"]]["heater"]
    sc = scenario.build(job["period"], job["seed"])
    events = scenario.event_mask(sc.time, job.get("window"))
    occupants = control.Occupants(sc, job.get("policy") or "none")
    if job["controller"] == "mpc":
        ctl = control.MPC(sc, models_for(variant), kw, events, job.get("perfect", False), occupants,
                          job.get("faults", False))
    else:
        ctl = control.Thermostat(sc, kw, job["controller"].split("_")[1], events, occupants)
    work = scenario.ROOT / "results" / "ep_work" / name(job)
    log = building.simulate(variant, sc, job["period"], ctl, work)
    for f in work.glob("*"):
        f.unlink()
    work.rmdir()
    meta = {"job": job, "promises": getattr(ctl, "promises", {})}
    reasons = getattr(ctl, "reason", np.array([], dtype=object)).astype(str)
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ti=log["ti"].astype(np.float32), top=log["top"].astype(np.float32),
                        p=log["p"].astype(np.float32), asks=occupants.log, reason=reasons, meta=json.dumps(meta))
    tmp.replace(target)
    return "done"


def wait_for_memory(need_mb=700):
    try:
        import psutil
    except ImportError:
        return
    while psutil.virtual_memory().available < need_mb * 2 ** 20:
        time.sleep(60)


def main(workers=2):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = matrix()
    for attempt in range(1, 6):
        todo = [j for j in jobs if not (OUT / f"{name(j)}.npz").exists()]
        if not todo:
            break
        print(f"attempt {attempt}: {len(todo)} of {len(jobs)} runs, {workers} workers", flush=True)
        # a fresh pool for every few runs returns memory; max_tasks_per_child can deadlock the executor
        for start in range(0, len(todo), 4 * workers):
            chunk = todo[start:start + 4 * workers]
            try:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(run_one, j): j for j in chunk}
                    for future in as_completed(futures):
                        try:
                            future.result()
                        except Exception as err:  # noted and retried in the next attempt
                            print("failed", name(futures[future]), type(err).__name__, str(err)[:200], flush=True)
            except Exception:  # a worker killed for memory breaks the pool: continue with one worker
                traceback.print_exc()
                workers = 1
                wait_for_memory(1500)
                break
            print(f"  {start + len(chunk)}/{len(todo)}", flush=True)
    missing = [name(j) for j in jobs if not (OUT / f"{name(j)}.npz").exists()]
    print("complete" if not missing else f"missing {len(missing)}: {missing[:5]}", flush=True)
    return len(missing)


if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 2) else 0)
