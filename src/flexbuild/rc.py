"""Grey-box resistance-capacitance models of one thermal zone.

States: indoor air Ti and, for the second order model, a thermal mass Tm. Inputs per step: heating power (kW),
outdoor temperature (degC), global horizontal irradiance (kW/m2) and a constant gain. Capacities are kWh/K,
resistances K/kW, time is in hours. Models are discretised exactly for inputs held constant over a step.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

NAMES = {1: ("C", "R", "aw", "q0"), 2: ("Ci", "Cm", "Rim", "Rie", "Rme", "aw", "q0")}
START = {1: (5.0, 8.0, 2.0, 0.3), 2: (1.5, 10.0, 2.0, 20.0, 8.0, 2.0, 0.3)}
LOWER = {1: (0.1, 0.1, 1e-3, 1e-3), 2: (0.05, 0.5, 0.05, 0.5, 0.05, 1e-3, 1e-3)}
UPPER = {1: (500, 200, 60, 20), 2: (100, 1000, 100, 500, 100, 60, 20)}


@dataclass
class Model:
    order: int
    theta: dict
    dt: float = 0.25

    def matrices(self):
        """Discrete A, B with x+ = A x + B u, u = [P, Te, G, 1]."""
        p = self.theta
        if self.order == 1:
            ac = np.array([[-1 / (p["R"] * p["C"])]])
            bc = np.array([[1, 1 / p["R"], p["aw"], p["q0"]]]) / p["C"]
        else:
            ci, cm = p["Ci"], p["Cm"]
            ac = np.array([[-(1 / p["Rim"] + 1 / p["Rie"]) / ci, 1 / p["Rim"] / ci],
                           [1 / p["Rim"] / cm, -(1 / p["Rim"] + 1 / p["Rme"]) / cm]])
            bc = np.array([[1 / ci, 1 / p["Rie"] / ci, p["aw"] / ci, p["q0"] / ci],
                           [0, 1 / p["Rme"] / cm, 0, 0]])
        n = self.order
        block = np.zeros((n + 4, n + 4))
        block[:n, :n], block[:n, n:] = ac, bc
        e = expm(block * self.dt)
        return e[:n, :n], e[:n, n:]

    def states(self, ti: np.ndarray, u: np.ndarray) -> np.ndarray:
        """State trajectory with Ti taken from measurements and the mass temperature driven by them."""
        if self.order == 1:
            return ti[:, None].copy()
        a, b = self.matrices()
        tm = np.empty(len(ti))
        tm[0] = ti[0]
        for k in range(len(ti) - 1):
            tm[k + 1] = a[1, 0] * ti[k] + a[1, 1] * tm[k] + b[1] @ u[k]
        return np.column_stack([ti, tm])

    def predict(self, x0: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Open-loop Ti for many windows at once: x0 (w, n), u (w, h, 4) -> (w, h)."""
        a, b = self.matrices()
        x, out = x0.copy(), np.empty(u.shape[:2])
        for k in range(u.shape[1]):
            x = x @ a.T + u[:, k] @ b.T
            out[:, k] = x[:, 0]
        return out


def windows(valid: np.ndarray, horizon: int, stride: int) -> np.ndarray:
    """Start indices of windows whose inputs and outputs are all valid."""
    return np.array([s for s in range(0, len(valid) - horizon, stride) if valid[s:s + horizon + 1].all()], dtype=int)


def fill(x: np.ndarray) -> np.ndarray:
    """Forward fill gaps; only used to carry the unmeasured mass temperature across them."""
    idx = np.where(~np.isnan(x), np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    return np.nan_to_num(x[idx], nan=20.0)


def _take(u, starts, horizon):
    return u[starts[:, None] + np.arange(horizon)]


def fit(order: int, ti: np.ndarray, u: np.ndarray, valid: np.ndarray, dt: float = 0.25,
        horizon: int = 96, stride: int = 16, seed: int = 0, tries: int = 3) -> Model:
    """Least squares on open-loop errors over many windows (simulation error, not one-step error)."""
    starts = windows(valid, horizon, stride)
    if not len(starts):
        raise ValueError("no complete window for calibration")
    meas = ti[starts[:, None] + np.arange(1, horizon + 1)]
    u_fill, ti_fill = np.nan_to_num(u), fill(ti)
    lo, hi = np.log(LOWER[order]), np.log(UPPER[order])

    def residual(z):
        m = Model(order, dict(zip(NAMES[order], np.exp(z))), dt)
        x = m.states(ti_fill, u_fill)
        return (m.predict(x[starts], _take(u_fill, starts, horizon)) - meas).ravel()

    rng = np.random.default_rng(seed)
    best = None
    for i in range(tries):
        z0 = np.log(START[order]) + (0 if i == 0 else rng.normal(0, 0.7, len(lo)))
        sol = least_squares(residual, np.clip(z0, lo, hi), bounds=(lo, hi), loss="soft_l1", max_nfev=120)
        if best is None or sol.cost < best.cost:
            best = sol
    return Model(order, dict(zip(NAMES[order], np.exp(best.x).tolist())), dt)


def rmse_by_horizon(model: Model, ti, u, valid, steps=(4, 24, 96)) -> dict:
    """Open-loop RMSE (K) at the given numbers of steps ahead, plus persistence for comparison."""
    h = max(steps)
    starts = windows(valid, h, 4)
    u_fill, ti_fill = np.nan_to_num(u), fill(ti)
    pred = model.predict(model.states(ti_fill, u_fill)[starts], _take(u_fill, starts, h))
    out = {}
    for s in steps:
        meas = ti[starts + s]
        out[s] = {"rmse": float(np.sqrt(np.mean((pred[:, s - 1] - meas) ** 2))),
                  "persistence": float(np.sqrt(np.mean((ti[starts] - meas) ** 2))), "windows": len(starts)}
    return out


def arx_rmse(ti, u, valid_train, valid_test, lags: int = 4, steps=(4, 24, 96)) -> dict:
    """Black-box baseline: linear ARX fitted one step ahead on the training rows, simulated open loop on test."""
    def row(y, k):
        return np.concatenate([y[k - lags + 1:k + 1], u[k, :3], [1.0]])

    train = [k for k in range(lags, len(ti) - 1) if valid_train[k - lags + 1:k + 2].all()]
    coef = np.linalg.lstsq(np.array([row(ti, k) for k in train]), ti[[k + 1 for k in train]], rcond=None)[0]
    h = max(steps)
    starts = [s for s in windows(valid_test, h, 4) if s >= lags and valid_test[s - lags:s].all()]
    err = {s: [] for s in steps}
    for s0 in starts:
        y = ti.copy()
        for j in range(h):
            y[s0 + j + 1] = row(y, s0 + j) @ coef
            if j + 1 in err:
                err[j + 1].append(y[s0 + j + 1] - ti[s0 + j + 1])
    return {s: float(np.sqrt(np.mean(np.square(v)))) if v else float("nan") for s, v in err.items()}
