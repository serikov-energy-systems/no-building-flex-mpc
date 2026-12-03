"""Ablation: start every month of the predictive controller from a peak floor taken from the calibration period.

The planner sees 24 hours but the capacity charge is monthly, so without a floor it raises the peak step by step.
The floor is the mean monthly import peak of the calibration runs without events (never the test period).
Output: results/peak_floor.csv. Run after the scenario matrix: python scripts/peak_floor.py
"""
import numpy as np
import pandas as pd

from flexbuild import building, control, flex, run, scenario


class Floored(control.MPC):
    def __init__(self, *args, floor, **kwargs):
        super().__init__(*args, **kwargs)
        self.floor = floor

    def __call__(self, k, ti):
        if self.sc.time[k].month != self.month:
            self.month, self.peak = self.sc.time[k].month, self.floor
        return super().__call__(k, ti)


def monthly_peak(variant):
    peaks = []
    for seed in run.SEEDS:
        job = dict(variant=variant, period="calibration", seed=seed, controller="mpc", window=None)
        sc = flex.get_scenario("calibration", seed)
        net = np.maximum(flex.load(job)["p"].sum(1) + sc.plug.sum(1) - sc.pv, 0)
        peaks += list(pd.Series(net, index=sc.time).groupby(sc.time.month).max())
    return float(np.mean(peaks))


def main():
    rows = []
    for variant, spec in building.VARIANTS.items():
        floor = monthly_peak(variant)
        sc = scenario.build("test", 0)
        ctl = Floored(sc, run.models_for(variant), spec["heater"], floor=floor)
        work = scenario.ROOT / "results" / "ep_work" / f"floor_{variant}"
        log = building.simulate(variant, sc, "test", ctl, work)
        job = dict(variant=variant, period="test", seed=0, controller="mpc", window=None)
        new = {k: log[k].astype(np.float32) for k in ("ti", "top", "p")} | {"asks": ctl.occupants.log}
        for name, j, result in (("mpc with peak floor", job, new), ("mpc", job, flex.load(job)),
                                ("constant thermostat", {**job, "controller": "thermostat_constant"}, None),
                                ("setback thermostat", {**job, "controller": "thermostat_setback"}, None)):
            c = flex.costs(j, result or flex.load(j))
            rows.append({"variant": variant, "controller": name, "floor_kw": floor if "floor" in name else np.nan,
                         **{k: c[k] for k in ("total_eur", "energy_eur", "peak_kw", "heating_kwh", "cold_kh_occupied")}})
    table = pd.DataFrame(rows).round(2)
    table.to_csv(scenario.ROOT / "results" / "peak_floor.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
