"""How much flexibility was delivered, and how much could have been promised.

Delivered flexibility of an event is the reduction of mean heating power in its window against the run of the
same controller, seed and conditions without events. An offer is made before the event: either a fixed number
(the 10 percent quantile of deliveries in the calibration period) or the day-ahead promise of the predictive
model scaled by the 10 percent quantile of delivered/promised in the calibration period.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import beta

from . import comfort, run, scenario
from .scenario import DT, GRID_FEE, PEAK_CHARGE

QUANTILE = 0.10


@lru_cache(maxsize=None)
def get_scenario(period, seed):
    return scenario.build(period, seed)


def load(job):
    d = np.load(run.OUT / f"{run.name(job)}.npz", allow_pickle=False)
    return {key: d[key] for key in ("ti", "top", "p", "asks")} | {"meta": json.loads(str(d["meta"]))}


def costs(job, r) -> dict:
    """Operating results of one run over its whole period."""
    sc = get_scenario(job["period"], job["seed"])
    p = r["p"].sum(1).astype(float)
    net = p + sc.plug.sum(1) - sc.pv
    imp, exp = np.maximum(net, 0), np.maximum(-net, 0)
    energy = float(((sc.price + GRID_FEE) * imp - np.maximum(sc.price, 0) * exp).sum() * DT)
    peaks = pd.Series(imp, index=sc.time).groupby(sc.time.month).max()
    low, high = sc.comfort_band()
    below = np.maximum(low[:, None] - r["ti"], 0)
    above = np.maximum(r["ti"] - high[:, None], 0)
    occ = sc.occupied
    vote = comfort.pmv(r["ti"][occ], 2 * r["top"][occ] - r["ti"][occ])
    return {"heating_kwh": float(p.sum() * DT), "import_kwh": float(imp.sum() * DT), "energy_eur": energy,
            "peak_eur": float(PEAK_CHARGE * peaks.sum()), "total_eur": energy + float(PEAK_CHARGE * peaks.sum()),
            "peak_kw": float(imp.max()),
            "pv_self_share": float(1 - exp.sum() / max(sc.pv.sum(), 1e-9)),
            "cold_kh_occupied": float(below[occ].sum() * DT / 2), "warm_kh_occupied": float(above[occ].sum() * DT / 2),
            "ppd_occupied": float(comfort.ppd(vote).mean()),
            "requests": int(r["asks"].sum()), "workdays": int(occ.sum() / 40)}


def events(job) -> pd.DataFrame:
    """One row per event of a run with events."""
    base_job = {**job, "window": None}
    r, base = load(job), load(base_job)
    sc = get_scenario(job["period"], job["seed"])
    mask = scenario.event_mask(sc.time, job["window"])
    p, p0 = r["p"].sum(1).astype(float), base["p"].sum(1).astype(float)
    day = sc.time.normalize()
    low, _ = sc.comfort_band()
    past = []  # window means of earlier working days without an event, as a meter-based baseline sees them
    hour0 = {"am": 7, "pm": 16}[job["window"]]
    rows = []
    for d in day.unique():
        window = np.flatnonzero((day == d) & (sc.time.hour >= hour0) & (sc.time.hour < hour0 + 2))
        if d.dayofweek >= 5 or not len(window):
            continue
        if not mask[window].any():
            past.append(p[window].mean())
            continue
        after = np.arange(window[-1] + 1, min(window[-1] + 9, sc.n))
        row = {"date": str(d.date()), "te": float(sc.te[window].mean()),
               "baseline_kw": float(p0[window].mean()), "used_kw": float(p[window].mean()),
               "delivered_kw": float((p0 - p)[window].mean()),
               "promised_kw": r["meta"]["promises"].get(str(d.date()), np.nan),
               "meter_estimate_kw": float(np.mean(past[-10:]) - p[window].mean()) if len(past) >= 3 else np.nan,
               "rebound_kw": float((p - p0)[after].max()) if len(after) else np.nan,
               "min_margin_k": float((r["ti"][window] - low[window, None]).min()),
               "cold_kh": float(np.maximum(low[window, None] - r["ti"][window], 0).sum() * DT / 2),
               "requests": int(r["asks"][window].sum())}
        rows.append(row)
    return pd.DataFrame(rows)


def interval(k: int, n: int, level=0.9):
    """Clopper-Pearson interval of a share."""
    a = (1 - level) / 2
    lo = beta.ppf(a, k, n - k + 1) if k else 0.0
    hi = beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def offers(cal: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    """Calibrate both kinds of offer on `cal` and score them on `test`."""
    out = []
    methods = {"fixed": (np.full(len(test), max(np.quantile(cal.delivered_kw, QUANTILE), 0)), np.ones(len(test), bool))}
    has = cal.promised_kw > 0.5
    if has.sum() >= 5:
        ratio = max(np.quantile(cal.delivered_kw[has] / cal.promised_kw[has], QUANTILE), 0)
        methods["model"] = (ratio * np.clip(test.promised_kw.to_numpy(), 0, None), test.promised_kw.notna().to_numpy())
    for method, (offer, ok) in methods.items():
        got, off = test.delivered_kw.to_numpy()[ok], offer[ok]
        kept = int((got >= off - 0.05).sum())
        lo, hi = interval(kept, len(got))
        out.append({"method": method, "events": len(got), "mean_offer_kw": float(off.mean()),
                    "kept_share": kept / len(got), "kept_lo": lo, "kept_hi": hi,
                    "mean_delivered_kw": float(got.mean()),
                    "mean_shortfall_kw": float(np.maximum(off - got, 0).mean())})
    return out


def collect():
    """All runs: operating results, events and offer scores."""
    jobs = run.matrix()
    cost_rows, event_frames = [], []
    for job in jobs:
        key = {"variant": job["variant"], "period": job["period"], "seed": job["seed"],
               "controller": job["controller"], "window": job.get("window") or "none",
               "case": case(job)}
        cost_rows.append(key | costs(job, load(job)))
        if job.get("window"):
            event_frames.append(events(job).assign(**key))
    costs_table = pd.DataFrame(cost_rows)
    event_table = pd.concat(event_frames, ignore_index=True)
    offer_rows = []
    group = ["variant", "controller", "window", "case"]
    for key, test in event_table[event_table.period == "test"].groupby(group):
        variant, controller, window, label = key
        calibration_case = "honour" if label in ("honour", "learn", "faults", "ignore") else "base"
        cal = event_table[(event_table.period == "calibration") & (event_table.variant == variant)
                          & (event_table.controller == controller) & (event_table.window == window)
                          & (event_table.case == calibration_case)]
        for row in offers(cal, test):
            offer_rows.append(dict(zip(group, key)) | {"calibration_events": len(cal)} | row)
    return costs_table, event_table, pd.DataFrame(offer_rows)


def case(job) -> str:
    if job.get("faults"):
        return "faults"
    if job.get("perfect"):
        return "perfect"
    return job.get("policy") or "base"
