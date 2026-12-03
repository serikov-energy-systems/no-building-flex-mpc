"""Tests that need neither EnergyPlus nor downloaded data."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from flexbuild import api, comfort, control, flex, rc, scenario, semantics

TRUE = {"Ci": 1.5, "Cm": 12.0, "Rim": 1.2, "Rie": 15.0, "Rme": 12.0, "aw": 1.5, "q0": 0.1}


def weather():
    t = pd.date_range("2025-01-01", periods=24 * 365, freq="h")
    hour = np.arange(len(t))
    day = np.clip(np.sin((t.hour - 9) / 6 * np.pi / 1.0), 0, None)
    return pd.DataFrame({"month": t.month, "day": t.day, "hour": t.hour + 1, "te": -3 + 4 * np.sin(hour / 90),
                         "ghi": 150 * day, "dni": 200 * day, "dhi": 60 * day})


def prices():
    t = pd.date_range("2024-10-31", "2025-04-02", freq="h")
    return pd.Series(40 + 30 * np.sin(t.hour / 24 * 2 * np.pi), index=t)


@pytest.fixture(scope="module")
def sc():
    return scenario.build("test", 0, epw=weather(), prices=prices())


def simulate_rc(model, u, x0):
    a, b = model.matrices()
    x, out = np.array(x0, float), []
    for row in u:
        out.append(x[0])
        x = a @ x + b @ row
    return np.array(out)


def test_calibration_recovers_a_known_building():
    rng = np.random.default_rng(1)
    n = 1500
    u = np.column_stack([np.repeat(rng.uniform(0, 4, n // 10), 10), 5 * np.sin(np.arange(n) / 70),
                         np.clip(np.sin(np.arange(n) / 15), 0, None) * 0.3, np.ones(n)])
    truth = rc.Model(2, TRUE)
    ti = simulate_rc(truth, u, [20, 20])
    fitted = rc.fit(2, ti, u, np.ones(n, bool), tries=3)
    errors = rc.rmse_by_horizon(fitted, ti, u, np.ones(n, bool))
    assert errors[96]["rmse"] < 0.15 < errors[96]["persistence"]


def test_model_steady_state_matches_resistances():
    m = rc.Model(1, {"C": 5.0, "R": 8.0, "aw": 1.0, "q0": 0.0})
    a, b = m.matrices()
    x = np.linalg.solve(np.eye(1) - a, b @ [1.0, -5.0, 0.0, 1.0])
    assert x[0] == pytest.approx(-5 + 8 * 1.0, abs=1e-6)


def test_pmv_matches_iso_7730_table():
    assert comfort.pmv(22.0, 22.0, vel=0.1, rh=60, met=1.2, clo=0.5) == pytest.approx(-0.75, abs=0.02)
    assert comfort.ppd(-0.75) == pytest.approx(17, abs=0.6)
    assert comfort.ppd(0.0) == pytest.approx(5.0)


def solve(planner, h, event, released=None, price=0.05):
    x0 = np.full((2, 2), 21.5)
    flat = np.full(h, 1.0)
    return planner.solve(x0, np.zeros(2), -5 * flat, np.zeros((h, 2)), np.zeros((h, 2)), price * flat, 0 * flat,
                         0 * flat, np.full((h, 2), 21.0), np.full((h, 2), 24.0), event, 0.0, released)


def test_planner_respects_bounds_and_cuts_heating_in_an_event():
    planner = control.Planner([rc.Model(2, TRUE)] * 2, 10.0)
    h = 48
    none, event = np.zeros(h, bool), np.zeros(h, bool)
    event[20:24] = True
    base, cut = solve(planner, h, none), solve(planner, h, event)
    assert (base["p"] >= -1e-7).all() and (base["p"] <= 10 + 1e-7).all()
    assert base["ti"].min() > 20.5  # soft limit: a little cold may be traded against the peak charge
    assert cut["p"][event].sum() < base["p"][event].sum() - 0.5
    again = solve(planner, h, none)
    assert again["p"].sum() == pytest.approx(base["p"].sum(), rel=1e-6)  # the warm-started model is reset


def test_released_zone_keeps_heating_during_an_event():
    planner = control.Planner([rc.Model(2, TRUE)] * 2, 10.0)
    h = 48
    event = np.zeros(h, bool)
    event[20:24] = True
    released = np.zeros((h, 2), bool)
    released[:, 0] = True
    out = solve(planner, h, event, released)
    assert out["p"][event, 0].sum() > out["p"][event, 1].sum()
    restored = solve(planner, h, event)
    assert restored["p"][event, 0].sum() == pytest.approx(restored["p"][event, 1].sum(), abs=0.5)


def test_scenario_is_reproducible_and_forecasts_do_not_see_the_future_exactly(sc):
    again = scenario.build("test", 0, epw=weather(), prices=prices())
    assert np.array_equal(sc.gain, again.gain)
    te, *_ = scenario.Forecaster(sc)(100, 96)
    assert te[0] == sc.te[100] and np.abs(te[1:] - sc.te[101:196]).mean() > 0.1
    te_down, *_ = scenario.Forecaster(sc)(200, 96, down=True)
    assert np.array_equal(te_down[:96], sc.te[104:200])  # only values from before the forecast was issued
    mask = scenario.event_mask(sc.time, "am")
    assert mask.sum() % 8 == 0 and set(sc.time[mask].hour) == {7, 8}


def test_mpc_runs_closed_loop_on_a_simulated_zone(sc):
    models = [rc.Model(2, TRUE)] * 2
    ctl = control.MPC(sc, models, 10.0, scenario.event_mask(sc.time, "am"))
    a, b = models[0].matrices()
    x = np.full((2, 2), 21.5)
    heat = control.known_heat(sc)
    temps = []
    for k in range(4 * 96):
        p = ctl(k, x[:, 0].copy())
        assert (p >= 0).all() and (p <= 10).all()
        for z in range(2):
            x[z] = a @ x[z] + b @ [p[z] + heat[k, z], sc.te[k], sc.sol[k, z], 1.0]
        temps.append(x[:, 0].copy())
    occupied = sc.occupied[:4 * 96]
    assert np.array(temps)[occupied].min() > 20.3
    assert ctl.promises and all(r for r in ctl.reason[:4 * 96])


def test_occupant_override_policies(sc):
    cold = np.array([19.0, 19.0])
    k = int(np.flatnonzero(sc.occupied)[0])
    for policy, followed in (("ignore", False), ("honour", True)):
        people = control.Occupants(sc, policy)
        active = [people.step(i, cold) for i in range(k, k + 20)]
        assert people.log.any() and bool(np.any(active)) is followed
    learner = control.Occupants(sc, "learn")
    for i in range(k, k + 200):
        learner.step(i, cold)
    assert 0 < learner.offset.max() <= 1.0


def test_offers_are_calibrated_and_scored():
    rng = np.random.default_rng(0)
    promised = rng.uniform(3, 8, 400)
    frame = pd.DataFrame({"promised_kw": promised, "delivered_kw": promised * rng.uniform(0.7, 1.1, 400)})
    scores = {r["method"]: r for r in flex.offers(frame.iloc[:200], frame.iloc[200:])}
    assert 0.8 < scores["model"]["kept_share"] < 0.97
    assert scores["model"]["mean_offer_kw"] > scores["fixed"]["mean_offer_kw"]


def test_brick_binding_by_meaning():
    g = semantics.describe(naming=lambda zone, role: f"AHU7.{zone.upper()}.{role[:3]}")
    assert semantics.bind(g)["north"]["air_temperature"] == "AHU7.NORTH.air"
    point = semantics.EX["north_air_temperature"]
    g.remove((semantics.EX.zone_north, semantics.BRICK.hasPoint, point))
    with pytest.raises(ValueError, match="north"):
        semantics.bind(g)


def test_override_api():
    clock = [0.0]
    client = TestClient(api.create_app(now=lambda: clock[0]))
    assert client.post("/zones/south/override", json={"setpoint": 22, "minutes": 30}).status_code == 200
    assert client.get("/zones/south").json()["override"]["setpoint"] == 22
    clock[0] = 31 * 60
    assert client.get("/zones/south").json()["override"] is None
    assert client.post("/zones/south/override", json={"setpoint": 35}).status_code == 422
    assert client.post("/zones/attic/override", json={"setpoint": 22}).status_code == 404
