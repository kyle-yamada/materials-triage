"""Conditions the request states ("at 150 C") decide which values count."""
import json

import fakes
from fakes import CONFIG_DIR, claim, make_run, plan_draft

from triage.graph.matrix import build_cell, same_condition
from triage.graph.store import Claim
from triage.planner.plan import Criterion
from triage.planner.planner import settle_conditions
from triage.registry import Registry

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])


def test_conditions_match_by_quantity():
    assert same_condition("150 C", "150 °C") and same_condition("150 C", "423 K")
    assert same_condition("1 kHz", "1 kHz") and not same_condition("150 C", "25 °C")
    assert not same_condition("1 kHz", "1 MHz") and not same_condition("150 C", "room temperature")
    assert same_condition("room temperature", "Room temperature")


def test_only_values_under_the_stated_conditions_count():
    entry = REG.get("dielectric_constant")
    claim = lambda i, v, **c: Claim(id=i, subject="x", property=entry.name, value=v,
                                    tier="measured", method="literature", source_id="s",
                                    verified=True, agent="reader", snippet=f"p{i}", conditions=c)
    cell = build_cell([claim(1, 4.04, temperature="25 C"), claim(2, 3.4, temperature="150 C")],
                      entry, "", ["measured"], {"temperature": "150 C"})
    assert cell.value == 3.4 and cell.set_aside == [1]
    # a value that states no temperature is used when nothing better exists, and labelled
    none = build_cell([claim(1, 4.04)], entry, "", ["measured"], {"temperature": "150 C"})
    assert none.status == "ok" and none.value == 4.04 and none.unstated == ["temperature"]
    assert any("conditions not stated: temperature" in n for n in none.notes)
    # ...but a value measured as requested is preferred to it
    both = build_cell([claim(1, 4.04), claim(2, 3.4, temperature="423 K")], entry, "",
                      ["measured"], {"temperature": "150 C"})
    assert both.value == 3.4 and both.unstated == []


def test_a_value_without_the_requested_condition_settles_no_limit():
    from triage.scoring.limits import verdict
    entry = REG.get("dielectric_constant")
    c = Criterion(property="dielectric_constant", kind="hard", op=">=", value=4,
                  at={"temperature": "150 C"})
    for v in (11.0, 3.0):
        cell = build_cell([Claim(id=1, subject="x", property=entry.name, value=v,
                                 tier="measured", method="literature", source_id="s",
                                 verified=True, agent="reader", snippet="p", conditions={})],
                          entry, "", ["measured"], {"temperature": "150 C"})
        assert verdict(cell, c, ["measured"], entry) == "unknown"


def test_a_condition_the_request_does_not_state_is_removed():
    c = Criterion(property="dielectric_constant", kind="hard", op=">=", value=4,
                  at={"temperature": "150 C", "frequency": "1 kHz"})
    (kept,), notes = settle_conditions([c], "Polymers that keep k above 4 at 150 C.")
    assert kept.at == {"temperature": "150 C"}
    assert any("Removed the condition frequency" in n for n in notes)


ROOM = "Invented: the polymer film had a dielectric constant of 4.04 at 25 C in this line."


def test_end_to_end_a_room_temperature_value_does_not_meet_a_150_c_limit(tmp_path):
    plan = plan_draft(
        scope={"description": "synthetic", "material_class": "crystalline_inorganic"},
        candidate_mode="given", given_materials=[{"name": "HfO2"}], suggested_materials=[],
        criteria=[{"property": "dielectric_constant", "kind": "hard", "op": ">=", "value": 4,
                   "at": {"temperature": "150 C"}}])
    original = fakes.FULL_TEXT
    fakes.FULL_TEXT = original.replace("<body>", f"<body><p>{ROOM}</p>")
    try:
        run = make_run(tmp_path, plan=plan, claims=[claim(
            material_name="HfO2", value=4.04, snippet=ROOM,
            conditions=[{"key": "temperature", "value": "25 C"}])])
        run.prepare("Is the dielectric constant of HfO2 above 4 at 150 C?")
        run.execute()
    finally:
        fakes.FULL_TEXT = original
    limits = json.loads(run.ws.path("limits.json").read_text())
    assert list(limits.values())[0]["dielectric_constant >= 4"] == "unknown"
    audit = run.ws.path("report_audit.md").read_text()
    assert "not under the requested conditions" in audit
    # the reader was asked for the temperature
    assert "temperature" in run.registry.with_adhoc([]).with_conditions(
        {"dielectric_constant": ["temperature"]}).get("dielectric_constant").conditions


def test_unstated_values_compare_only_within_their_own_source():
    from triage.graph.matrix import bases
    from triage.registry import PropertyEntry
    entry = PropertyEntry(name="oxide_ion_conductivity", unit="S/cm", kind="condition_dependent",
                          coverage="literature_only")
    mk = lambda i, src, **c: Claim(id=i, subject="x", property=entry.name, value=0.01,
                                   tier="measured", method="literature", source_id=src,
                                   verified=True, agent="reader", snippet=f"p{i}", conditions=c)
    a, b = bases([mk(1, "s1")], entry, ["temperature"]), bases([mk(2, "s2")], entry, ["temperature"])
    c = bases([mk(3, "s3", temperature="600 C")], entry, ["temperature"])
    assert not set(a) & set(b)          # nothing known in common: 1 kHz and 8 GHz looked alike
    assert not set(a) & set(c)
    assert set(a) & set(bases([mk(4, "s1")], entry, ["temperature"]))   # same paper
