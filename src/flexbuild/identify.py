"""Which data identify the building? An excitation experiment against two weeks of normal thermostat operation.

Both runs use the EnergyPlus building in November. Models see what a BMS would: heater power, outdoor
temperature, irradiance, scheduled internal gains and zone air temperature. They are fitted on days 1-14 and
tested open loop on days 22-50 of a third run with night setback, which neither model has seen.
"""
from __future__ import annotations

import numpy as np

from . import building, control, rc, scenario

TRAIN = 14 * 96
TEST = (21 * 96, 50 * 96)


class Excitation:
    """Pseudo-random on/off blocks of 1-6 h per zone, with comfort limits that override the sequence."""

    def __init__(self, n, heater_kw, seed=7, low=19.0, high=24.5):
        rng = np.random.default_rng(seed)
        self.seq = np.zeros((n, 2))
        for z in range(2):
            k = 0
            while k < n:
                length = int(rng.integers(4, 25))
                self.seq[k:k + length, z] = rng.choice([0.0, 0.3, 0.7]) * heater_kw
                k += length
        self.heater, self.low, self.high = heater_kw, low, high

    def __call__(self, k, ti):
        return np.where(ti < self.low, 0.5 * self.heater, np.where(ti > self.high, 0.0, self.seq[k]))


def known_heat(sc):
    """Heat flows other than the heaters that a BMS knows in advance: scheduled gains and ventilation losses."""
    return sc.gain_nominal + (scenario.VENT_UA * sc.vent * (sc.te - 21.0))[:, None]


def inputs(sc, log, z):
    return np.column_stack([log["p"][:, z] + known_heat(sc)[:, z], sc.te, sc.sol[:, z], np.ones(sc.n)])


def at_start(ti):
    """EnergyPlus reports temperatures at the end of a step; the models use the value at its start."""
    return np.concatenate([ti[:1], ti[:-1]])


def runs(variant, sc):
    kw = building.VARIANTS[variant]["heater"]
    work = scenario.ROOT / "results" / "ep_work" / f"id_{variant}"
    return {
        "excitation": building.simulate(variant, sc, "calibration", Excitation(sc.n, kw), work),
        "normal": building.simulate(variant, sc, "calibration",
                                    control.Thermostat(sc, kw, schedule="constant"), work),
        "test": building.simulate(variant, sc, "calibration", control.Thermostat(sc, kw, schedule="setback"), work),
    }


def identify(variant: str, sc=None) -> tuple[dict, list]:
    """Return {(source, order): [model per zone]} and the table of test errors."""
    sc = sc or scenario.build("calibration")
    logs = runs(variant, sc)
    models, rows = {}, []
    for source in ("excitation", "normal"):
        for order in (1, 2):
            fitted = []
            for z, zone in enumerate(scenario.ZONES):
                train = np.zeros(sc.n, bool)
                train[:TRAIN] = True
                m = rc.fit(order, at_start(logs[source]["ti"][:, z]), inputs(sc, logs[source], z), train, tries=4)
                fitted.append(m)
                test = np.zeros(sc.n, bool)
                test[TEST[0]:TEST[1]] = True
                scores = rc.rmse_by_horizon(m, at_start(logs["test"]["ti"][:, z]), inputs(sc, logs["test"], z), test)
                for steps, v in scores.items():
                    rows.append({"variant": variant, "source": source, "model": f"{order}R{order}C", "zone": zone,
                                 "hours": steps / 4, "rmse": v["rmse"], "persistence": v["persistence"]})
            models[(source, order)] = fitted
    return models, rows
