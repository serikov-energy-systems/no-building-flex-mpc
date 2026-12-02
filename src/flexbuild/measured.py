"""15-minute series of the measured Trondheim houses (SusWoodStoves, Mendeley 8b7xwh2366, CC BY 4.0).

Only periods without wood stove use are read, so that all space heating is metered electricity. Heat input is
the smart-meter power less domestic hot water; appliance power is assumed to end up as heat indoors.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HOUSES = {
    "house2": {"file": "Dataset_2.xlsx", "start": "2024-11-11", "split": "2024-12-18", "end": "2025-01-22",
               "dhw": "DHW", "rooms": ["livingroom_climate", "bedroom1_climate", "bedroom2_climate",
                                       "bedroom3_climate"]},
    "house3": {"file": "Dataset_3.xlsx", "start": "2025-02-05", "split": "2025-02-12", "end": "2025-02-16",
               "dhw": None, "rooms": ["livingroom_climate1", "livingroom_climate2", "bedroom1_climate",
                                      "bedroom2_climate", "kitchen_climate"]},
}


def _series(sheet: pd.DataFrame, col: str) -> pd.Series:
    s = sheet.dropna(subset=["DT"]).set_index("DT")[col]
    s = pd.to_numeric(s, errors="coerce")
    s.index = pd.to_datetime(s.index)
    return s.sort_index().resample("15min").mean()


def load(name: str, root: Path = ROOT) -> pd.DataFrame:
    cache = root / "data" / "processed" / f"{name}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    cfg = HOUSES[name]
    book = pd.read_excel(root / "data" / "raw" / "suswood" / cfg["file"], sheet_name=None)
    index = pd.date_range(cfg["start"], cfg["end"], freq="15min", inclusive="left")
    rooms = pd.concat([_series(book[r], "T") for r in cfg["rooms"]], axis=1).reindex(index)
    power = _series(book["main_power"], "Pe").reindex(index) / 1000
    if cfg["dhw"]:
        power = (power - _series(book[cfg["dhw"]], "Pdhw").reindex(index).fillna(0) / 1000).clip(lower=0)
    frame = pd.DataFrame({
        "ti": rooms.interpolate(limit=4).mean(axis=1, skipna=False),
        "p": power.interpolate(limit=4),
        "te": _series(book["outdoor_climate"], "T").reindex(index).interpolate(limit=8),
        "g": _series(book["outdoor_climate"], "G").reindex(index).interpolate(limit=8).clip(lower=0) / 1000,
    }, index=index)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache)
    return frame
