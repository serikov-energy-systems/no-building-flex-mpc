"""Controllers: thermostats, a rule-based demand response and a predictive controller with a human in the loop."""
from __future__ import annotations

import highspy
import numpy as np
from scipy import sparse

from .scenario import DT, GRID_FEE, PEAK_CHARGE, PV_KWP, PV_YIELD, VENT_UA, Forecaster, Scenario

SAFETY_MIN = 17.0
W_COMFORT = 5.0     # EUR per K h outside the band, per zone
W_EVENT = 1.0       # EUR per kWh of heating during a demand-response event
MARGIN = 0.3        # K kept above the lower comfort limit by the optimiser
OVERRIDE_SET = 22.0
OVERRIDE_STEPS = 8  # two hours


class Occupants:
    """Stylised occupants (an assumption, not behavioural data).

    Each zone has a daily comfort threshold. While the zone is occupied and colder than it, occupants press
    "warmer" with probability 0.25 per quarter hour. Draws are made in advance, so every strategy meets the
    same people. policy: "none" (no occupants act), "ignore" (requests are counted, not followed), "honour"
    (22 degC for two hours and the zone leaves a running event), "learn" (honour, and raise that zone's lower
    limit by 0.3 K per request, at most 1 K, forgetting 0.1 K a day).
    """

    def __init__(self, sc: Scenario, policy: str = "none"):
        rng = np.random.default_rng(9000 + sc.seed)
        self.sc, self.policy = sc, policy
        self.threshold = rng.normal(20.8, 0.5, (sc.n // 96 + 1, 2))
        self.press = rng.random((sc.n, 2)) < 0.25
        self.until = np.zeros(2, int)
        self.offset = np.zeros(2)
        self.log = np.zeros((sc.n, 2), bool)

    def step(self, k: int, ti: np.ndarray) -> np.ndarray:
        """Return which zones are under an active override at step k."""
        if self.policy == "none":
            return np.zeros(2, bool)
        if k % 96 == 0:
            self.offset = np.maximum(self.offset - 0.1, 0)
        asks = self.sc.occupied[k] & self.press[k] & (ti < self.threshold[k // 96]) & (self.until <= k)
        self.log[k] = asks
        self.until = np.where(asks, k + OVERRIDE_STEPS, self.until)
        if self.policy == "ignore":
            return np.zeros(2, bool)
        if self.policy == "learn":
            self.offset = np.minimum(self.offset + 0.3 * asks, 1.0)
        return self.until > k


class Thermostat:
    """PI thermostat per zone. schedule: "constant" 21.5 degC, or "setback" (18 degC outside 05-17 on
    working days). With `events`, the set point drops by 2 K during an event (the rule-based demand response)."""

    def __init__(self, sc: Scenario, heater_kw: float, schedule="constant", events=None, occupants=None):
        self.sc, self.kw, self.schedule = sc, heater_kw, schedule
        self.events = np.zeros(sc.n, bool) if events is None else events
        self.occupants = occupants or Occupants(sc)
        self.integral = np.zeros(2)

    def setpoint(self, k):
        if self.schedule == "constant":
            return 21.5
        t = self.sc.time[k]
        return 21.5 if t.dayofweek < 5 and 5 <= t.hour < 17 else 18.0

    def __call__(self, k, ti):
        over = self.occupants.step(k, ti)
        sp = np.full(2, self.setpoint(k) - 2.0 * self.events[k])
        sp = np.where(over, OVERRIDE_SET, sp)
        err = sp - ti
        self.integral = np.clip(self.integral + 0.25 * err, 0, 0.6 * self.kw)
        self.integral = np.where(err < -0.5, 0, self.integral)
        return np.clip(3.0 * err + self.integral, 0, self.kw)


class Planner:
    """The linear programme: heating per zone over a horizon, import, export, comfort slack and the peak."""

    def __init__(self, models, heater_kw: float):
        self.mats = [m.matrices() for m in models]
        self.kw = heater_kw
        self._cache = {}
        self._solvers = {}

    def _structure(self, h):
        """Index layout and the constant parts of the constraint matrices for horizon h."""
        if h in self._cache:
            return self._cache[h]
        nz = 2
        ix = {}
        n = 0
        for name, size in (("p", nz * h), ("x", 2 * nz * h), ("sl", nz * h), ("sh", nz * h), ("imp", h),
                           ("exp", h), ("peak", 1), ("v", h)):
            ix[name] = np.arange(n, n + size)
            n += size
        p = ix["p"].reshape(nz, h)
        x = ix["x"].reshape(nz, h, 2)
        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(np.broadcast_to(r, np.shape(c)).ravel())
            cols.append(np.ravel(c))
            vals.append(np.broadcast_to(v, np.shape(c)).ravel())

        for z, (a, b) in enumerate(self.mats):
            for s in range(2):
                r = z * 2 * h + s * h + np.arange(h)
                add(r, x[z, :, s], 1.0)
                for s2 in range(2):
                    add(r[1:], x[z, :-1, s2], -a[s, s2])
                add(r, p[z], -b[s, 0])
        r = 2 * nz * h + np.arange(h)
        add(r, ix["imp"], 1.0)
        add(r, ix["exp"], -1.0)
        for z in range(nz):
            add(r, p[z], -1.0)
        aeq = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(2 * nz * h + h, n))
        rows, cols, vals = [], [], []
        for z in range(nz):
            r = z * h + np.arange(h)
            add(r, x[z, :, 0], -1.0)
            add(r, ix["sl"].reshape(nz, h)[z], -1.0)
            r = (nz + z) * h + np.arange(h)
            add(r, x[z, :, 0], 1.0)
            add(r, ix["sh"].reshape(nz, h)[z], -1.0)
        r = 2 * nz * h + np.arange(h)
        add(r, ix["imp"], 1.0)
        add(r, np.full(h, ix["peak"][0]), -1.0)
        upper = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(2 * nz * h + h, n))
        self._cache[h] = (ix, n, aeq, upper)
        return self._cache[h]

    def solve(self, x0, d, te, sol, gain, price, plug, pv, low, high, event, peak, released=None):
        """x0 (zones, 2), d heat disturbance (zones) in kW, series of length h; sol (h, zones) facade irradiance,
        gain (h, zones) the heat flows other than the heaters. released (h, zones) marks zones
        that an occupant has taken out of an event."""
        h = len(te)
        ix, n, aeq, upper = self._structure(h)
        nz = 2
        beq = np.zeros(2 * nz * h + h)
        for z, (a, b) in enumerate(self.mats):
            drive = np.outer(gain[:, z] + d[z], b[:, 0]) + np.outer(te, b[:, 1]) + np.outer(sol[:, z], b[:, 2]) + b[:, 3]
            drive[0] += a @ x0[z]
            beq[z * 2 * h:(z + 1) * 2 * h] = drive.T.ravel()
        beq[2 * nz * h:] = plug - pv
        bub = np.concatenate([-(low.T.ravel()), high.T.ravel(), np.zeros(h)])
        c = np.zeros(n)
        c[ix["sl"]] = W_COMFORT * DT
        c[ix["sh"]] = W_COMFORT * DT
        c[ix["imp"]] = (price + GRID_FEE) * DT
        c[ix["exp"]] = -np.maximum(price, 0) * DT
        c[ix["peak"]] = PEAK_CHARGE
        c[ix["v"]] = W_EVENT * DT
        lo = np.zeros(n)
        hi = np.full(n, np.inf)
        hi[ix["p"]] = self.kw
        lo[ix["x"]] = -np.inf
        lo[ix["peak"]] = peak
        # event rows exist for every step; outside events their right-hand side is infinite
        inf = np.inf
        row_lo = np.concatenate([beq, np.full(len(bub) + h, -inf)])
        row_hi = np.concatenate([beq, bub, np.where(event, 0.0, inf)])
        out = np.zeros((h, 2), bool) if released is None else released
        model, state = self._model(h)
        p = ix["p"].reshape(nz, h)
        first_event_row = len(beq) + len(bub)
        for k, z in zip(*np.nonzero(out != state)):
            model.changeCoeff(int(first_event_row + k), int(p[z, k]), 0.0 if out[k, z] else 1.0)
        state[:] = out
        cols = np.arange(n, dtype=np.int32)
        model.changeColsCost(n, cols, c)
        model.changeColsBounds(n, cols, lo, hi)
        rows = np.arange(len(row_lo), dtype=np.int32)
        model.changeRowsBounds(len(rows), rows, row_lo, row_hi)
        model.run()
        if model.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            model.clearSolver()
            model.run()
            if model.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                raise RuntimeError(f"planner failed: {model.getModelStatus()}")
        z = np.asarray(model.getSolution().col_value)
        return {"p": z[p].T, "ti": z[ix["x"].reshape(nz, h, 2)[:, :, 0]].T, "peak": z[ix["peak"][0]]}

    def _model(self, h):
        """One HiGHS model per horizon, kept so that every solve starts from the previous basis."""
        if h not in self._solvers:
            ix, n, aeq, upper = self._structure(h)
            p = ix["p"].reshape(2, h)
            rows = np.tile(np.arange(h), 3)
            cols = np.concatenate([p[0], p[1], ix["v"]])
            vals = np.concatenate([np.ones(2 * h), -np.ones(h)])
            dr = sparse.csr_matrix((vals, (rows, cols)), shape=(h, n))
            a = sparse.vstack([aeq, upper, dr], format="csc")
            lp = highspy.HighsLp()
            lp.num_col_, lp.num_row_ = n, a.shape[0]
            lp.col_cost_ = np.zeros(n)
            lp.col_lower_, lp.col_upper_ = np.zeros(n), np.full(n, np.inf)
            lp.row_lower_, lp.row_upper_ = np.full(a.shape[0], -np.inf), np.full(a.shape[0], np.inf)
            lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
            lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = a.indptr, a.indices, a.data
            model = highspy.Highs()
            model.setOptionValue("output_flag", False)
            model.setOptionValue("threads", 1)
            model.passModel(lp)
            self._solvers[h] = (model, np.zeros((h, 2), bool))
        return self._solvers[h]


class Observer:
    """Kalman filter per zone on [Ti, Tm, d]; d is an unexplained heat flow that gives offset-free control."""

    def __init__(self, models, ti0):
        self.sys = []
        for m in models:
            a, b = m.matrices()
            f = np.eye(3)
            f[:2, :2], f[:2, 2] = a, b[:, 0]
            g = np.vstack([b, np.zeros(4)])
            self.sys.append((f, g))
        self.x = np.array([[t, t, 0.0] for t in ti0])
        self.cov = [np.diag([0.1, 1.0, 0.5]) for _ in models]
        self.q = np.diag([0.02 ** 2, 0.02 ** 2, 0.1 ** 2])
        self.r = 0.05 ** 2

    def update(self, u_prev, ti):
        for z, (f, g) in enumerate(self.sys):
            x = f @ self.x[z] + g @ u_prev[z]
            cov = f @ self.cov[z] @ f.T + self.q
            gain = cov[:, 0] / (cov[0, 0] + self.r)
            self.x[z] = x + gain * (ti[z] - x[0])
            self.cov[z] = cov - np.outer(gain, cov[0])


def known_heat(sc):
    return sc.gain_nominal + (VENT_UA * sc.vent * (sc.te - 21.0))[:, None]


class MPC:
    """Receding-horizon controller. Every day at noon it also states, for an event of the next day, how much
    less heating it expects to use (the promise). Optional failures: on `faults` days either the forecast
    service is down (persistence is used) or the optimiser is unreachable (thermostat fallback)."""

    def __init__(self, sc: Scenario, models, heater_kw, events=None, perfect=False, occupants=None, faults=False,
                 horizon=96):
        self.sc, self.kw, self.h = sc, heater_kw, horizon
        self.events = np.zeros(sc.n, bool) if events is None else events
        self.planner = Planner(models, heater_kw)
        self.models = models
        self.forecast = Forecaster(sc, perfect)
        self.occupants = occupants or Occupants(sc)
        self.observer = None
        self.last_u = None
        self.peak, self.month = 0.0, None
        self.fallback = Thermostat(sc, heater_kw, "constant")
        rng = np.random.default_rng(7000 + sc.seed)
        days = sc.n // 96 + 1
        draw = rng.random(days)
        self.no_forecast = faults & (draw < 0.10)
        self.no_optimiser = faults & (draw > 0.93)
        self.promises = {}
        self.reason = np.full(sc.n, "", dtype=object)

    def _series(self, k, h, over):
        sc = self.sc
        i = np.minimum(np.arange(k, k + h), sc.n - 1)
        te, ghi, gain, sol = self.forecast(k, h, bool(self.no_forecast[k // 96]))
        gain = gain + (VENT_UA * sc.vent[i] * (te - 21.0))[:, None]
        low, high = sc.comfort_band()
        low = np.repeat(low[i][:, None], 2, 1) + MARGIN
        high = np.repeat(high[i][:, None], 2, 1)
        low += self.occupants.offset * sc.occupied[i][:, None]
        released = np.zeros((h, 2), bool)
        for z in range(2):
            if over[z]:
                m = max(min(self.occupants.until[z] - k, h), 0)
                low[:m, z] = OVERRIDE_SET
                released[:m, z] = True
        high = np.maximum(high, low)
        return i, te, ghi, sol, gain, low, high, released

    def _plan(self, k, h, over, events):
        sc = self.sc
        i, te, ghi, sol, gain, low, high, released = self._series(k, h, over)
        pv = PV_KWP * PV_YIELD * ghi
        return self.planner.solve(self.observer.x[:, :2], self.observer.x[:, 2], te, sol, gain, sc.price[i],
                                  _nominal_plug(sc, i), pv, low, high,
                                  events[i], self.peak, released)

    def __call__(self, k, ti):
        sc = self.sc
        if self.observer is None:
            self.observer = Observer(self.models, ti)
        else:
            self.observer.update(self.last_u, ti)
        month = sc.time[k].month
        if month != self.month:
            self.month, self.peak = month, 0.0
        over = self.occupants.step(k, ti)
        if sc.time[k].hour == 12 and sc.time[k].minute == 0:
            self._promise(k)
        if self.no_optimiser[k // 96]:
            power = self.fallback(k, ti)
            self.reason[k] = "optimiser unreachable: thermostat fallback"
        else:
            plan = self._plan(k, self.h, over, self.events)
            power = plan["p"][0]
            self.reason[k] = explain(self, k, over, plan)
        power = np.where(ti < SAFETY_MIN, self.kw, power)
        power = np.clip(power, 0, self.kw)
        self.last_u = np.column_stack([power + known_heat(sc)[k], np.full(2, sc.te[k]), sc.sol[k], np.ones(2)])
        self.peak = max(self.peak, power.sum() + sc.plug[k].sum() - sc.pv[k])
        return power

    def _promise(self, k):
        tomorrow = self.sc.time[k].normalize() + np.timedelta64(1, "D")
        day = np.asarray(self.sc.time.normalize() == tomorrow) & self.events
        if not day.any():
            return
        steps = np.flatnonzero(day)
        h = int(steps[-1] - k + 9)
        none = np.zeros(2, bool)
        with_event = self._plan(k, h, none, self.events)["p"]
        without = self._plan(k, h, none, np.zeros(self.sc.n, bool))["p"]
        inside = steps - k
        self.promises[str(tomorrow.date())] = float((without[inside] - with_event[inside]).sum(1).mean())


def _nominal_plug(sc, i):
    """Appliance and fan load as scheduled (the planner does not know the day's realisation)."""
    return 2 * (np.where(sc.occupied[i], 1.10, 0.30) + 0.2 * sc.vent[i])


def explain(ctl: MPC, k: int, over, plan) -> str:
    """One sentence for the operator saying why the heating is what it is now."""
    sc = ctl.sc
    power = float(plan["p"][0].sum())
    ahead = slice(k + 1, min(k + 17, sc.n))
    if over.any():
        zones = " and ".join(z for z, o in zip(("south", "north"), over) if o)
        return f"occupant asked for warmth in the {zones} zone: heating to {OVERRIDE_SET:.0f} degC"
    if ctl.events[k]:
        return (f"demand-response event: heating {power:.1f} kW, rooms coast on stored heat" if power < 1 else
                f"demand-response event: {power:.1f} kW kept so that rooms stay above the comfort floor")
    if power < 0.1:
        return "no heating needed: rooms are inside the comfort band"
    if ctl.events[ahead].any():
        return f"storing heat ahead of a demand-response event ({power:.1f} kW)"
    if sc.occupied[ahead].any() and not sc.occupied[k]:
        return f"preheating before occupancy ({power:.1f} kW)"
    if len(sc.price[ahead]) and sc.price[ahead].mean() > 1.15 * sc.price[k]:
        return f"heating now because power is cheaper than in the next four hours ({power:.1f} kW)"
    return f"holding the comfort floor at least cost ({power:.1f} kW)"
