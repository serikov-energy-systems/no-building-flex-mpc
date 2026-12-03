"""The operator and occupant interface: what the controller does, why, and the right to override it.

uvicorn flexbuild.api:app
"""
from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import semantics

OVERRIDE_RANGE = (17.0, 24.0)


class Override(BaseModel):
    setpoint: float = Field(ge=OVERRIDE_RANGE[0], le=OVERRIDE_RANGE[1])
    minutes: int = Field(default=120, ge=15, le=480)
    by: str = Field(default="occupant", pattern="^(occupant|operator)$")


def create_app(now=time.time) -> FastAPI:
    app = FastAPI(title="flexbuild")
    points = semantics.bind(semantics.describe())
    overrides: dict[str, dict] = {}
    log: list[dict] = []

    def check(zone):
        if zone not in points:
            raise HTTPException(404, f"unknown zone {zone}")

    def active():
        for zone in [z for z, o in overrides.items() if o["until"] <= now()]:
            del overrides[zone]
        return overrides

    @app.get("/points")
    def get_points():
        return points

    @app.post("/zones/{zone}/override")
    def set_override(zone: str, body: Override):
        check(zone)
        overrides[zone] = {"setpoint": body.setpoint, "until": now() + 60 * body.minutes, "by": body.by}
        log.append({"zone": zone, "action": "override", **overrides[zone]})
        return overrides[zone]

    @app.delete("/zones/{zone}/override")
    def clear_override(zone: str):
        check(zone)
        removed = overrides.pop(zone, None)
        log.append({"zone": zone, "action": "cleared"})
        return {"cleared": removed is not None}

    @app.get("/zones/{zone}")
    def zone_state(zone: str):
        check(zone)
        return {"zone": zone, "override": active().get(zone)}

    @app.get("/log")
    def get_log():
        # only the zone and the action are kept: no names, no presence data
        return log[-100:]

    return app


app = create_app()
