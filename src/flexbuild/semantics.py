"""A Brick description of the building, so that the controller finds its points by meaning, not by name.

A building management system exposes points under vendor names. The model says what each point is (class),
where it belongs (zone) and what the BMS calls it. Binding is a SPARQL query; a missing point stops the start
with a clear message instead of controlling the wrong thing.
"""
from __future__ import annotations

from rdflib import RDF, Graph, Literal, Namespace

BRICK = Namespace("https://brickschema.org/schema/Brick#")
REF = Namespace("https://brickschema.org/schema/Brick/ref#")
EX = Namespace("urn:flexbuild:office#")

ROLES = {"air_temperature": BRICK.Zone_Air_Temperature_Sensor,
         "heating_setpoint": BRICK.Zone_Air_Heating_Temperature_Setpoint,
         "heating_command": BRICK.Heating_Command}

QUERY = """
SELECT ?zone ?point ?name WHERE {
  ?zone a brick:HVAC_Zone .
  ?zone brick:hasPoint ?point .
  ?point a ?cls ;
         ref:hasExternalReference/ref:name ?name .
}
"""


def describe(zones=("south", "north"), naming=lambda zone, role: f"{role}_{zone}") -> Graph:
    g = Graph()
    g.bind("brick", BRICK)
    g.bind("ref", REF)
    g.bind("ex", EX)
    g.add((EX.office, RDF.type, BRICK.Building))
    for zone in zones:
        z = EX[f"zone_{zone}"]
        g.add((z, RDF.type, BRICK.HVAC_Zone))
        g.add((z, BRICK.isPartOf, EX.office))
        for role, cls in ROLES.items():
            point, reference = EX[f"{zone}_{role}"], EX[f"{zone}_{role}_ref"]
            g.add((point, RDF.type, cls))
            g.add((z, BRICK.hasPoint, point))
            g.add((point, REF.hasExternalReference, reference))
            g.add((reference, REF.name, Literal(naming(zone, role))))
    return g


def bind(g: Graph) -> dict[str, dict[str, str]]:
    """{zone: {role: name in the BMS}}; raises if any zone lacks a role or has it twice."""
    found: dict[str, dict[str, str]] = {}
    for role, cls in ROLES.items():
        for zone, _, name in g.query(QUERY, initNs={"brick": BRICK, "ref": REF}, initBindings={"cls": cls}):
            key = str(zone).split("zone_")[-1]
            if role in found.setdefault(key, {}):
                raise ValueError(f"zone {key} has more than one point for {role}")
            found[key][role] = str(name)
    zones = [str(z).split("zone_")[-1] for z in g.subjects(RDF.type, BRICK.HVAC_Zone)]
    for zone in zones:
        missing = set(ROLES) - set(found.get(zone, {}))
        if missing:
            raise ValueError(f"zone {zone} has no point for {', '.join(sorted(missing))}")
    return found
