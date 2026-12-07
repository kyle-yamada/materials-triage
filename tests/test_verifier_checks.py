"""The verifier ties each value to its property and, for table rows, to its column and material."""
from fakes import CONFIG_DIR, claim

from triage.graph.entities import Resolver
from triage.literature.reader import ExtractedClaim, read_paper, requested_name
from triage.literature.verifier import check, names_property
from triage.registry import PropertyEntry
from triage.units import Units

UNITS = Units.load(CONFIG_DIR)
RES = Resolver.load(CONFIG_DIR)
PR = PropertyEntry(name="remanent_polarization", unit="uC/cm2", coverage="literature_only",
                   synonyms=["Pr", "residual polarization"])
EC = PropertyEntry(name="coercive_field", unit="MV/cm", coverage="literature_only",
                   synonyms=["Ec"])
WANTED = {"remanent_polarization": PR, "coercive_field": EC}

# Invented text laid out like a table extracted from a PDF: caption, header, rows.
CAPTION = "Table 1. Invented averages for the Nb:STO/ZrO2/Au film capacitors."
COLUMNS = ["Electric field (MV/cm)", "Ps (uC/cm2)", "Pr (uC/cm2)", "Ec (MV/cm)"]
ROWS = ["2.1 6.3 4.2 0.6", "3.2 11.8 6.9 0.8"]
TABLE = f"Some running text first. {CAPTION} {' '.join(COLUMNS)} {' '.join(ROWS)} Next section."


def verify(text, **kw):
    base = dict(material_name="ZrO2", property="remanent_polarization", value=4.2,
                unit="uC/cm2", snippet=ROWS[0], table_columns=COLUMNS, table_caption=CAPTION)
    return check(ExtractedClaim(**claim(**{**base, **kw})), text, WANTED, RES, UNITS)


def test_a_table_row_is_accepted_with_its_header_and_caption():
    verified, reason = verify(TABLE)
    assert verified and verified.value == 4.2, reason
    assert verify(TABLE, property="coercive_field", value=0.6, unit="MV/cm")[0]
    assert verify(TABLE, snippet=ROWS[1], value=6.9)[0]


def test_a_value_from_another_column_is_rejected():
    verified, reason = verify(TABLE, value=6.3)           # the Ps column, not Pr
    assert verified is None and "column" in reason


def test_a_row_without_its_header_or_material_is_rejected():
    assert "header" in verify(TABLE, table_columns=["Pr (uC/cm2)", "Ps (uC/cm2)"])[1]
    assert "material" in verify(TABLE, material_name="HfO2")[1]
    assert "caption" in verify(TABLE, table_caption="Table 9. Not in the text.")[1]
    far = f"{CAPTION} {' '.join(COLUMNS)} " + "filler words " * 400 + " ".join(ROWS)
    assert "header" in verify(far)[1]


def test_a_bare_row_without_table_context_is_too_short():
    verified, reason = verify(TABLE, table_columns=None, table_caption=None)
    assert verified is None and "too short" in reason


def test_a_quote_naming_another_quantity_is_rejected():
    line = "The spontaneous polarization was calculated to be 75 uC/cm2 in this invented line."
    verified, reason = verify(line, material_name="HfO2", value=75, snippet=line,
                              table_columns=None, table_caption=None)
    assert verified is None and "names the property" in reason


def test_a_property_named_just_before_the_quote_counts():
    text = ("Invented: the remanent polarization of the ZrO2 film was measured. "
            "It reached 4.2 uC/cm2 after wake-up in this test line.")
    quote = "It reached 4.2 uC/cm2 after wake-up in this test line."
    verified, reason = verify(text, snippet=quote, table_columns=None, table_caption=None)
    assert verified, reason
    far = "Invented: the remanent polarization was measured. " + "filler " * 80 + quote
    assert verify(far, snippet=quote, table_columns=None, table_caption=None)[0] is None


def test_property_names_match_as_words_and_symbols_by_case():
    assert names_property("the remanent polarizations were high", PR)
    assert names_property("a Pr of 20 uC/cm2", PR)
    assert names_property("Pr(uC/cm2)", PR)
    assert not names_property("the PR department", PR)
    assert not names_property("the process was slow", PR)
    assert not names_property("a Prvalue near 11", PR)


def test_spelling_variants_match():
    sp = RES.spellings
    assert names_property("a remnant polarization of 30 uC/cm2", PR, sp)
    assert names_property("the remanent polarisation was 30 uC/cm2", PR, sp)
    assert not names_property("a remnant polarization of 30 uC/cm2", PR)
    assert names_property("a Pr of 20", PR, sp) and not names_property("the PR department", PR, sp)
    assert not names_property("a pr of 20", PR, sp)


def test_a_name_of_several_words_matches_in_any_order():
    gt = PropertyEntry(name="growth_temperature", unit="C", coverage="literature_only")
    assert names_property("the temperature of growth was 400 C", gt)
    assert names_property("growth temperatures near 400 C", gt)
    assert not names_property("film growth was carried out at 400 C", gt)


def test_a_row_with_a_name_cell_and_its_header_in_the_quote():
    cols = ["Material", "Thickness (nm)", "Pr (uC/cm2)", "tan d"]
    text = f"{CAPTION} {' '.join(cols)} ZrO2 10 24.5 0.012 HfO2 10 19.8 0.008 Next."
    quote = f"{' '.join(cols)} ZrO2 10 24.5 0.012"
    verified, reason = verify(text, snippet=quote, value=24.5, table_columns=cols)
    assert verified, reason
    assert verify(text, snippet=quote, value=10, table_columns=cols)[0] is None   # thickness


LOSS = PropertyEntry(name="dielectric_loss_tangent", unit="-", coverage="literature_only",
                     synonyms=["dielectric loss", "loss tangent", "DF"], valid_range=(0, 1))
K = PropertyEntry(name="dielectric_constant", unit="", coverage="literature_only", synonyms=["k"])


def test_a_property_the_reader_renamed_is_matched_to_the_requested_one():
    for written in ["dielectric loss tangent", "Dielectric-Loss Tangent", "loss tangent", "DF"]:
        assert requested_name(written, [K, LOSS]) == "dielectric_loss_tangent", written
    for written in ["loss", "df", "conduction band offset"]:          # not a listed name
        assert requested_name(written, [K, LOSS]) == written
    other = LOSS.model_copy(update={"name": "other_loss"})
    assert requested_name("loss tangent", [LOSS, other]) == "loss tangent"      # ambiguous


def test_read_paper_returns_the_requested_names():
    class FakeLLM:
        def complete(self, role, system, user, schema):
            return schema(claims=[ExtractedClaim(**claim(property="loss tangent"))])
    assert [c.property for c in read_paper(FakeLLM(), "text", [K, LOSS])] \
        == ["dielectric_loss_tangent"]


def _loss(line, value, unit):
    return check(ExtractedClaim(**claim(
        material_name="polyimide", property="dielectric_loss_tangent", value=value, unit=unit,
        snippet=line, table_columns=None, table_caption=None)), line,
        {"dielectric_loss_tangent": LOSS}, RES, UNITS)


def test_a_percentage_is_stored_as_a_fraction():
    line = "The invented polyimide film has a dielectric loss of 0.5% at 10 kHz."
    for unit in ["%", "-", ""]:                 # the reader may leave the sign out
        verified, reason = _loss(line, 0.5, unit)
        assert verified and verified.value == 0.005, (unit, reason)
    plain = "The invented polyimide film with 5% filler has a dielectric loss of 0.5 at 10 kHz."
    assert _loss(plain, 0.5, "-")[0].value == 0.5
    assert UNITS.convert(0.5, "-", "%") is None


def test_a_dielectric_constant_is_named_by_its_symbol_but_not_by_a_common_word():
    k = next(e for e in _catalog() if e.name == "dielectric_constant")
    for text in ["yielding an  ε  r  of 13.5 with a loss", "an εr of 13.5", "a permittivity of 12",
                 "a high-k film", "the dielectric constant"]:
        assert names_property(text, k), text
    for text in ["a high breakdown strength of 13.5", "a value of 13.5", "the film of 13.5 nm"]:
        assert not names_property(text, k), text


def _catalog():
    import yaml
    data = yaml.safe_load((CONFIG_DIR / "registry" / "catalog.yaml").read_text())
    return [PropertyEntry(**e) for e in (data["properties"] if "properties" in data else data)]
