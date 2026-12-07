"""Found by the core gate: 'What replaced SiO2 as the gate dielectric...' lost its application
anchor because the words that ground it also appeared in the family or function."""
from triage.planner.plan import Anchors
from triage.planner.planner import settle_anchors, stated_phrase

SIO2 = "What replaced SiO2 as the gate dielectric, why were alternatives dropped, and what's at the frontier?"


def test_an_application_repeating_the_users_phrase_is_kept_and_trimmed():
    for family, function, application in [
            ("high-k metal oxide gate dielectrics", None, "transistor gate dielectric"),
            (None, "electrical insulator (gate dielectric)",
             "gate dielectric of MOSFET / CMOS transistors")]:
        anchors, notes = settle_anchors(
            Anchors(family=family, function=function, application=application), SIO2)
        assert anchors.application == "gate dielectric", notes


def test_an_inferred_application_is_still_removed():
    anchors, notes = settle_anchors(
        Anchors(function="electrical insulator", application="capacitor insulator"),
        "A good electrical insulator that is stable in air")
    assert anchors.application is None
    assert any("Removed the application" in n for n in notes)


def test_stated_phrase_needs_two_words_in_a_row():
    assert stated_phrase("battery cathode", "a cathode for a sodium battery") is None
    assert stated_phrase("solid-state battery electrolyte", "electrolytes for solid-state batteries") \
        == "solid state batteries"
