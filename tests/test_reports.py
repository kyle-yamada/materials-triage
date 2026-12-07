"""Report templates."""
from fakes import CONFIG_DIR
def test_the_shortlist_table_starts_a_block_even_after_a_list():
    """A table right under a list item is read as part of that item by markdown."""
    template = (CONFIG_DIR.parent / "src/triage/reports/templates/pi.md.j2").read_text()
    i = template.index("| Rank | Material |")
    assert template[:i].endswith("\n\n")
