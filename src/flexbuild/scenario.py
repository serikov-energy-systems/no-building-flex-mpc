"""Boundary conditions of the study: weather, prices, occupancy, forecasts, comfort bands and DR windows.

Everything is on a 15-minute grid of one run period. All random draws come from seeded generators, so two
controllers compared on the same seed see the same weather, the same occupants and the same forecast errors.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

ROOT = Path(__file__).resolve().parents[2]
DT = 0.25
ZONES = ("south", "north")
AREA = 140.0  # m2 per zone

# Assumed tariff on top of the NO3 day-ahead price, and assumed PV
GRID_FEE = 0.04          # EUR/kWh imported
PEAK_CHARGE = 8.5        # EUR per kW of the monthly import peak
PV_KWP = 20.0
PV_YIELD = 0.85          # performance ratio applied to global horizontal irradiance
VENT_UA = 0.065          # kW/K, design value of the ventilation after heat recovery, known to the BMS
SITE = dict(latitude=63.41, longitude=10.45, tz="Etc/GMT-1")
PERIODS = {"calibration": ((11, 1), (12, 20), 2024), "test": ((1, 1), (3, 15), 2025)}


def read_epw(root: Path = ROOT) -> pd.DataFrame:
    path = sorted((root / "data" / "raw" / "weather").glob("*.epw"))[0]
    d = pd.read_csv(path, skiprows=8, header=None, usecols=[1, 2, 3, 6, 13, 14, 15],
                    names=["month", "day", "hour", "te", "ghi", "dni", "dhi"])
    return d


@dataclass
class Scenario:
    time: pd.DatetimeIndex      # start of each step (local standard time of the weather file)
    te: np.ndarray              # degC
    ghi: np.ndarray             # kW/m2
    price: np.ndarray           # EUR/kWh, day-ahead only
    gain: np.ndarray            # (steps, zones) kW of people and appliances, realised
    gain_nominal: np.ndarray    # (steps, zones) kW as scheduled, what a forecast knows
    plug: np.ndarray            # (steps, zones) kW of electric appliances and fans (metered)
    vent: np.ndarray            # 1 when mechanical ventilation runs
    occupied: np.ndarray        # bool
    sol: np.ndarray             # (steps, zones) kW/m2 on the south and north facade
    seed: int

    @property
    def n(self) -> int:
        return len(self.time)

    @property
    def pv(self) -> np.ndarray:
        return PV_KWP * PV_YIELD * self.ghi

    def comfort_band(self):
        low = np.where(self.occupied, 21.0, 17.0)
        high = np.where(self.occupied, 24.0, 26.0)
        return low, high


def facade_irradiance(time, w) -> np.ndarray:
    """Irradiance on the vertical south and north facades from the weather file (isotropic sky)."""
    mid = (time + pd.Timedelta(minutes=7.5)).tz_localize(SITE["tz"])
    sun = pvlib.solarposition.get_solarposition(mid, SITE["latitude"], SITE["longitude"])
    out = []
    for azimuth in (180, 0):
        poa = pvlib.irradiance.get_total_irradiance(
            90, azimuth, sun.apparent_zenith.to_numpy(), sun.azimuth.to_numpy(), w.dni.to_numpy(float),
            w.ghi.to_numpy(float), w.dhi.to_numpy(float))["poa_global"]
        out.append(np.nan_to_num(poa) / 1000)
    return np.column_stack(out)


def calendar(time: pd.DatetimeIndex):
    hour = time.hour + time.minute / 60
    workday = time.dayofweek < 5
    occupied = np.asarray(workday & (hour >= 7) & (hour < 17))
    vent = np.asarray(workday & (hour >= 6) & (hour < 18)).astype(float)
    return occupied, vent


def build(period: str, seed: int = 0, root: Path = ROOT, epw: pd.DataFrame | None = None,
          prices: pd.Series | None = None) -> Scenario:
    (m0, d0), (m1, d1), year = PERIODS[period]
    time = pd.date_range(f"{year}-{m0:02d}-{d0:02d}", f"{year}-{m1:02d}-{d1:02d} 23:45", freq="15min")
    epw = read_epw(root) if epw is None else epw
    key = epw.set_index(["month", "day", "hour"])
    idx = pd.MultiIndex.from_arrays([time.month, time.day, time.hour + 1])
    te = key.te.reindex(idx).to_numpy(float)
    ghi = key.ghi.reindex(idx).to_numpy(float) / 1000
    sol = facade_irradiance(time, key.reindex(idx))
    if prices is None:
        p = pd.read_csv(root / "data" / "raw" / "prices_no3.csv", parse_dates=["time_utc"])
        prices = p.set_index(p.time_utc.dt.tz_localize(None) + pd.Timedelta(hours=1)).eur_mwh
    price = prices.reindex(time.floor("h")).ffill().bfill().to_numpy(float) / 1000

    occupied, vent = calendar(time)
    nz = len(ZONES)
    nominal = np.where(occupied[:, None], 1.85, 0.30) * np.ones((1, nz))
    plug = np.where(occupied[:, None], 1.10, 0.30) + 0.2 * vent[:, None]
    rng = np.random.default_rng(1000 + seed)
    days = (time.normalize() - time[0].normalize()).days.to_numpy()
    daily = rng.uniform(0.5, 1.4, size=(days.max() + 1, nz))[days]
    noise = np.clip(1 + rng.normal(0, 0.15, size=(len(time), nz)), 0.5, 1.5)
    gain = np.where(occupied[:, None], nominal * daily * noise, nominal)
    plug = plug * np.where(occupied[:, None], 0.5 + 0.5 * daily, 1.0)
    return Scenario(time, te, ghi, price, gain, nominal, plug, vent, occupied, sol, seed)


class Forecaster:
    """Day-ahead weather and gain forecasts as seen at step k.

    perfect=True returns the realised series. Otherwise the temperature error grows with lead time and is
    correlated in time, irradiance has a multiplicative error and gains follow the schedule. If the forecast
    service is down, yesterday's weather is used (persistence).
    """

    def __init__(self, sc: Scenario, perfect: bool = False):
        self.sc, self.perfect = sc, perfect
        rng = np.random.default_rng(5000 + sc.seed)
        e = np.zeros(sc.n + 200)
        for i in range(1, len(e)):
            e[i] = 0.97 * e[i - 1] + rng.normal(0, np.sqrt(1 - 0.97 ** 2))
        self.te_noise = e
        days = sc.n // 96 + 3
        self.ghi_factor = np.exp(rng.normal(-0.045, 0.3, days))

    def __call__(self, k: int, horizon: int, down: bool = False):
        sc = self.sc
        i = np.minimum(np.arange(k, k + horizon), sc.n - 1)
        if self.perfect:
            return sc.te[i], sc.ghi[i], sc.gain[i], sc.sol[i]
        if down:
            j = np.where(i >= 96, i - 96, i)
            j = np.where(j >= k, np.maximum(j - 96, 0), j)
            return sc.te[j], sc.ghi[j], sc.gain_nominal[i], sc.sol[j]
        lead = np.arange(horizon) * DT
        std = np.minimum(0.3 + 0.07 * lead, 1.8) * (lead > 0)
        te = sc.te[i] + std * self.te_noise[i]
        ghi = np.where(lead > 0, sc.ghi[i] * self.ghi_factor[i // 96], sc.ghi[i])
        sol = np.where((lead > 0)[:, None], sc.sol[i] * self.ghi_factor[i // 96][:, None], sc.sol[i])
        return te, ghi, sc.gain_nominal[i], sol


def event_mask(time: pd.DatetimeIndex, window: str | None) -> np.ndarray:
    """Demand-response events on every second working day, 07-09 (am) or 16-18 (pm)."""
    mask = np.zeros(len(time), bool)
    if not window:
        return mask
    start = {"am": 7, "pm": 16}[window]
    days = time.normalize()
    work = [d for d in days.unique() if d.dayofweek < 5]
    chosen = set(work[1::2])
    hour = time.hour
    return np.asarray(days.isin(chosen) & (hour >= start) & (hour < start + 2))
