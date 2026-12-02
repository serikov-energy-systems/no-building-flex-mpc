"""The "real building" of the study: a two-zone office in EnergyPlus, run in co-simulation with Python.

Each zone has a direct electric heater, people and appliance gains and mechanical ventilation with heat
recovery (represented by its effective outdoor air flow). Python sets the four schedules of every zone at the
start of each 15-minute zone time step and reads the air and operative temperatures at its end, which is the
same exchange a supervisory controller has with a building management system.
"""
from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path

import numpy as np

from .scenario import AREA, PERIODS, ROOT, ZONES, Scenario

EP_DIR = Path(os.environ.get("ENERGYPLUS_DIR",
              str(Path.home() / "tools" / "energyplus" / "EnergyPlus-26.2.0-4bd7a1f26f-Windows-x86_64")))

VARIANTS = {
    # u values W/m2K, floor/ceiling slab thickness m, internal mass m2 per zone, heater kW per zone
    "new_heavy": dict(u_wall=0.18, u_roof=0.13, u_floor=0.12, u_win=0.8, slab=0.20, mass=250, heater=10.0, infil=0.1),
    "new_light": dict(u_wall=0.18, u_roof=0.13, u_floor=0.12, u_win=0.8, slab=0.02, mass=40, heater=10.0, infil=0.1),
    "old_heavy": dict(u_wall=0.50, u_roof=0.35, u_floor=0.35, u_win=2.0, slab=0.20, mass=250, heater=16.0, infil=0.3),
}
VENT_FLOW = 0.054  # m3/s per zone after heat recovery (about 0.27 m3/s with 80 percent recovery)


def _obj(kind, *fields):
    return kind + ",\n  " + ",\n  ".join(str(f) for f in fields) + ";\n"


def _surface(name, kind, construction, zone, boundary, other, vertices, sun):
    flat = [f"{x},{y},{z}" for x, y, z in vertices]
    return _obj("BuildingSurface:Detailed", name, kind, construction, zone, "", boundary, other,
                "SunExposed" if sun else "NoSun", "WindExposed" if sun else "NoWind", "autocalculate",
                len(vertices), *flat)


def idf(variant: str, period: str) -> str:
    v = VARIANTS[variant]
    (m0, d0), (m1, d1), year = PERIODS[period]
    out = [
        _obj("Version", "26.2"), _obj("Timestep", 4),
        # furniture and fittings move with the air: eight times the capacity of the air alone
        _obj("ZoneCapacitanceMultiplier:ResearchSpecial", "furniture", "", 8, 1, 1, 1),
        _obj("SimulationControl", "No", "No", "No", "No", "Yes", "No", 1),
        _obj("Building", "office", 0, "City", 0.04, 0.4, "FullExterior", 25, 6),
        _obj("RunPeriod", "run", m0, d0, "", m1, d1, "", datetime.date(year, m0, d0).strftime("%A"), "No", "No", "No", "Yes", "Yes"),
        _obj("GlobalGeometryRules", "UpperLeftCorner", "CounterClockWise", "World"),
        _obj("Site:GroundTemperature:BuildingSurface", *([8] * 12)),
        _obj("ScheduleTypeLimits", "any", "", "", "Continuous"),
    ]
    # constructions: concrete or board inside, insulation sized to the target U value
    out.append(_obj("Material", "board", "MediumSmooth", 0.026, 0.25, 900, 1000))
    out.append(_obj("Material", "cladding", "Rough", 0.02, 0.14, 500, 1600))
    out.append(_obj("Material", "slab", "MediumRough", v["slab"], 1.7 if v["slab"] > 0.05 else 0.25,
                    2300 if v["slab"] > 0.05 else 900, 900))
    for part in ("wall", "roof", "floor"):
        thickness = round(0.037 * (1 / v[f"u_{part}"] - 0.3), 4)
        out.append(_obj("Material", f"ins_{part}", "Rough", max(thickness, 0.01), 0.037, 30, 1000))
    out.append(_obj("Construction", "wall", "cladding", "ins_wall", "board", "board"))
    out.append(_obj("Construction", "roof", "cladding", "ins_roof", "slab"))
    out.append(_obj("Construction", "floor", "ins_floor", "slab"))
    out.append(_obj("Construction", "partition", "board", "board"))
    out.append(_obj("Construction", "massive", "slab"))
    out.append(_obj("WindowMaterial:SimpleGlazingSystem", "glass", v["u_win"], 0.5))
    out.append(_obj("Construction", "window", "glass"))

    for i, zone in enumerate(ZONES):
        y0, y1 = (0.0, 7.0) if zone == "south" else (7.0, 14.0)
        out.append(_obj("Zone", zone, 0, 0, 0, 0, 1, 1, 3.0, 3.0 * AREA, AREA))
        out.append(_surface(f"{zone}_floor", "Floor", "floor", zone, "Ground", "",
                            [(0, y0, 0), (0, y1, 0), (20, y1, 0), (20, y0, 0)], False))
        out.append(_surface(f"{zone}_roof", "Roof", "roof", zone, "Outdoors", "",
                            [(0, y1, 3), (0, y0, 3), (20, y0, 3), (20, y1, 3)], True))
        out.append(_surface(f"{zone}_west", "Wall", "wall", zone, "Outdoors", "",
                            [(0, y1, 3), (0, y1, 0), (0, y0, 0), (0, y0, 3)], True))
        out.append(_surface(f"{zone}_east", "Wall", "wall", zone, "Outdoors", "",
                            [(20, y0, 3), (20, y0, 0), (20, y1, 0), (20, y1, 3)], True))
        if zone == "south":
            facade = [(0, 0, 3), (0, 0, 0), (20, 0, 0), (20, 0, 3)]
            window = [(2, 0, 2.4), (2, 0, 0.9), (18, 0, 0.9), (18, 0, 2.4)]
            inner = [(20, 7, 3), (20, 7, 0), (0, 7, 0), (0, 7, 3)]
        else:
            facade = [(20, 14, 3), (20, 14, 0), (0, 14, 0), (0, 14, 3)]
            window = [(14, 14, 2.4), (14, 14, 0.9), (6, 14, 0.9), (6, 14, 2.4)]
            inner = [(0, 7, 3), (0, 7, 0), (20, 7, 0), (20, 7, 3)]
        other = "north_inner" if zone == "south" else "south_inner"
        out.append(_surface(f"{zone}_facade", "Wall", "wall", zone, "Outdoors", "", facade, True))
        out.append(_surface(f"{zone}_inner", "Wall", "partition", zone, "Surface", other, inner, False))
        out.append(_obj("FenestrationSurface:Detailed", f"{zone}_window", "Window", "window", f"{zone}_facade",
                        "", "autocalculate", "", 1, 4, *[f"{x},{y},{z}" for x, y, z in window]))
        out.append(_obj("InternalMass", f"{zone}_mass", "massive", zone, "", v["mass"]))
        for sched, value in (("heat", 0), ("gain", 0.3), ("vent", 0)):
            out.append(_obj("Schedule:Constant", f"{sched}_{zone}", "any", value))
        out.append(_obj("ElectricEquipment", f"heater_{zone}", zone, f"heat_{zone}", "EquipmentLevel",
                        v["heater"] * 1000, "", "", 0, 0.3, 0))
        # gain schedule carries kW: design level 1000 W
        out.append(_obj("OtherEquipment", f"gains_{zone}", "None", zone, f"gain_{zone}", "EquipmentLevel",
                        1000, "", "", 0, 0.4, 0))
        out.append(_obj("ZoneVentilation:DesignFlowRate", f"vent_{zone}", zone, f"vent_{zone}", "Flow/Zone",
                        VENT_FLOW, "", "", "", "Natural", 0, 1, 1, 0, 0, 0))
        out.append(_obj("ZoneInfiltration:DesignFlowRate", f"infil_{zone}", zone, "always", "AirChanges/Hour",
                        "", "", "", v["infil"], 1, 0, 0, 0))
    out.append(_obj("Schedule:Constant", "always", "any", 1))
    out.append(_obj("Output:Variable", "*", "Zone Mean Air Temperature", "Timestep"))
    out.append(_obj("Output:Variable", "*", "Zone Operative Temperature", "Timestep"))
    return "\n".join(out)


def simulate(variant: str, sc: Scenario, period: str, controller, workdir: Path | None = None) -> dict:
    """Run EnergyPlus with `controller(k, ti)` returning heating power (kW) per zone for step k."""
    if str(EP_DIR) not in sys.path:
        sys.path.insert(0, str(EP_DIR))
    from pyenergyplus.api import EnergyPlusAPI

    work = Path(workdir or ROOT / "results" / "ep_work" / f"{variant}_{period}_{os.getpid()}")
    work.mkdir(parents=True, exist_ok=True)
    model = work / "building.idf"
    model.write_text(idf(variant, period))
    epw = sorted((ROOT / "data" / "raw" / "weather").glob("*.epw"))[0]
    api = EnergyPlusAPI()
    state = api.state_manager.new_state()
    api.runtime.set_console_output_status(state, False)
    for zone in ZONES:
        api.exchange.request_variable(state, "Zone Mean Air Temperature", zone)
        api.exchange.request_variable(state, "Zone Operative Temperature", zone)

    heater_kw = VARIANTS[variant]["heater"]
    n, nz = sc.n, len(ZONES)
    log = {"ti": np.full((n, nz), np.nan), "top": np.full((n, nz), np.nan), "p": np.zeros((n, nz)),
           "te": np.full(n, np.nan)}
    ctx = {"k": 0, "handles": None, "ti": np.full(nz, 20.0), "error": None}
    ex = api.exchange

    def ready(s):
        return ex.api_data_fully_ready(s) and not ex.warmup_flag(s) and ex.kind_of_sim(s) == 3

    def handles(s):
        if ctx["handles"] is None:
            h = {key: [ex.get_actuator_handle(s, "Schedule:Constant", "Schedule Value", f"{key}_{z}")
                       for z in ZONES] for key in ("heat", "gain", "vent")}
            h["ti"] = [ex.get_variable_handle(s, "Zone Mean Air Temperature", z) for z in ZONES]
            h["top"] = [ex.get_variable_handle(s, "Zone Operative Temperature", z) for z in ZONES]
            h["te"] = ex.get_variable_handle(s, "Site Outdoor Air Drybulb Temperature", "Environment")
            if any(x < 0 for key in ("heat", "gain", "vent", "ti", "top") for x in h[key]):
                raise RuntimeError("an EnergyPlus handle was not found")
            ctx["handles"] = h
        return ctx["handles"]

    def before(s):
        if ctx["error"] or not ex.api_data_fully_ready(s):
            return
        if not ready(s):  # warm-up days: hold the building at set point so that the run starts warm
            if ex.warmup_flag(s):
                h = handles(s)
                for z in range(nz):
                    t = ex.get_variable_value(s, h["ti"][z])
                    ex.set_actuator_value(s, h["heat"][z], float(np.clip((21.0 - t) * 0.5, 0, 1)))
                    ex.set_actuator_value(s, h["gain"][z], 0.3)
            return
        if ctx["k"] >= n:
            return
        try:
            h, k = handles(s), ctx["k"]
            if k == 0:
                ctx["ti"] = np.array([ex.get_variable_value(s, x) for x in h["ti"]])
            power = np.clip(controller(k, ctx["ti"].copy()), 0, heater_kw)
            log["p"][k] = power
            for z in range(nz):
                ex.set_actuator_value(s, h["heat"][z], float(power[z] / heater_kw))
                ex.set_actuator_value(s, h["gain"][z], float(sc.gain[k, z]))
                ex.set_actuator_value(s, h["vent"][z], float(sc.vent[k]))
        except Exception as err:  # an exception may not cross the C boundary
            ctx["error"] = err
            api.runtime.stop_simulation(s)

    def after(s):
        if not ready(s) or ctx["error"] or ctx["k"] >= n:
            return
        h, k = handles(s), ctx["k"]
        ctx["ti"] = np.array([ex.get_variable_value(s, x) for x in h["ti"]])
        log["ti"][k] = ctx["ti"]
        log["top"][k] = [ex.get_variable_value(s, x) for x in h["top"]]
        log["te"][k] = ex.get_variable_value(s, h["te"]) if h["te"] >= 0 else np.nan
        ctx["k"] += 1

    api.runtime.callback_begin_zone_timestep_after_init_heat_balance(state, before)
    api.runtime.callback_end_zone_timestep_after_zone_reporting(state, after)
    code = api.runtime.run_energyplus(state, ["-w", str(epw), "-d", str(work), str(model)])
    api.state_manager.delete_state(state)
    if ctx["error"]:
        raise ctx["error"]
    if code != 0 or ctx["k"] != n:
        err = (work / "eplusout.err")
        tail = err.read_text(errors="ignore")[-3000:] if err.exists() else ""
        raise RuntimeError(f"EnergyPlus ended with code {code} after {ctx['k']} of {n} steps\n{tail}")
    return log
