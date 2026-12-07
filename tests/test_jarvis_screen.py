"""JARVIS as a second screen source, from a local snapshot. SYNTHETIC: every entry, id and value
here is invented and means nothing."""
import json
import os
import zipfile
from pathlib import Path

import httpx
import fakes
from fakes import CONFIG_DIR, FakeProvider, make_run, plan_draft

from triage import config as config_mod
from triage.graph.matrix import database_row
from triage.planner.plan import PlanDraft
from triage.planner.planner import finalize
from triage.registry import Registry
from triage.screen import db_screen, snapshots

REG = Registry.load(CONFIG_DIR, ["registry/catalog.yaml"])
CFG = config_mod.load(CONFIG_DIR)
REQUEST = "stable wide band gap oxides for thin-film dielectrics"


def row(jid, formula, spg, ehull, opt_gap, mbj="na", eps="na", seebeck="na", icsd=""):
    return {"jid": jid, "formula": formula, "spg_number": str(spg), "crys": "monoclinic",
            "icsd": icsd, "dimensionality": "3D-bulk", "ehull": ehull,
            "optb88vdw_bandgap": opt_gap, "mbj_bandgap": mbj, "formation_energy_peratom": -1.0,
            "density": 5.0, "dfpt_piezo_max_dielectric": eps, "n-Seebeck": seebeck,
            "atoms": {"invented": True}}


ROWS = [row("JVASP-1", "HfO2", 14, 0.0, 4.1, mbj=5.6, eps=21.0, icsd="1"),   # twin of mp-1
        row("JVASP-2", "HfO2", 14, 0.04, 4.0),                                   # its duplicate
        row("JVASP-3", "ZrSiO4", 141, 0.0, 4.5, mbj=6.2, eps=11.0),             # only in JARVIS
        row("JVASP-4", "MgO", 225, 0.01, -99999, mbj=7.5),     # OptB88vdW gap not computed
        row("JVASP-5", "TiO2", 136, 0.0, 1.8, mbj=2.4),        # gap too small on its own value
        row("JVASP-6", "SnO2", 136, 0.2, 3.0),                 # above the hull limit
        row("JVASP-7", "Li2O", 225, 0.0, 5.0),                 # passes on PBE-like gap * 0.5
        row("JVASP-8", "CaPbO3", 62, 0.0, 3.5),                # blocklisted element
        row("JVASP-9", "Not a formula", 1, 0.0, 9.0)]


def install(site: Path, rows=ROWS) -> Path:
    folder = site / "databases" / "jarvis"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "jdft_3d-12-12-2022.json.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("jdft_3d-12-12-2022.json", json.dumps(rows))
    return path


def site() -> Path:
    return Path(os.environ["TRIAGE_SITE_DIR"])


def plan(**kw):
    return finalize(PlanDraft(**plan_draft(**kw)), REG, CFG, REQUEST)


def load():
    return snapshots.load_all(CFG, REG)["jarvis"]


def test_not_installed_means_no_snapshot():
    assert snapshots.installed(CFG) == ()
    assert not load().available


def test_the_index_keeps_only_catalog_fields_and_reads_missing_markers():
    install(site())
    snap = load()
    assert snapshots.installed(CFG) == ("jarvis",)
    assert snap.note.startswith("1 entries") and len(snap.rows) == 8
    mgo = snap.by_formula["MgO"][0]
    assert mgo["_jarvis_optb88vdw_bandgap"] is None and mgo["_jarvis_mbj_bandgap"] == 7.5
    assert mgo["spg"] == 225 and "atoms" not in mgo and "_jarvis_atoms" not in mgo
    assert snap.by_formula["HfO2"][0]["icsd"] and not mgo["icsd"]
    assert list(site().glob("databases/jarvis/index-*.json"))


def test_each_entry_is_held_to_the_limits_on_its_own_values():
    install(site())
    p = plan()
    found, cuts, matched = db_screen.snapshot_screen(load(), p, REG, CFG)
    ids = {c.id for c in found}
    # Gap >= 3: TBmBJ when the entry has it, else OptB88vdW loosened like PBE (3 * 0.5).
    assert ids == {"HfO2", "ZrSiO4", "MgO", "Li2O"}
    assert matched == 5 and [c["mp_id"] for c in cuts] == ["JVASP-2"]
    zr = next(c for c in found if c.id == "ZrSiO4")
    assert zr.db_source == "jarvis" and zr.jarvis_id == "JVASP-3" and zr.is_database_form
    assert zr.label == "ZrSiO4 (monoclinic, space group 141)"


def test_a_limit_jarvis_has_no_field_for_leaves_its_entries_out():
    install(site())
    p = plan(criteria=[{"property": "direct_band_gap", "kind": "hard", "op": "==", "value": True},
                       {"property": "band_gap", "kind": "soft", "direction": "max", "weight": 1}])
    found, _, matched = db_screen.snapshot_screen(load(), p, REG, CFG)
    assert found == [] and matched == 0
    why = db_screen.db_limit_violation(load().rows[0], "jarvis", p, REG)
    assert "JARVIS has no field for direct_band_gap" in why


def test_one_candidate_per_form_across_databases_with_values_from_both():
    install(site())
    p = plan()
    docs = json.loads(json.dumps(fakes.DOCS))
    mp, _ = db_screen.to_candidates(docs, "mp_summary", p, REG, CFG)
    jv, _, _ = db_screen.snapshot_screen(load(), p, REG, CFG)
    merged = {c.id: c for c in db_screen.merge_screens(mp, jv, load())}
    hf = merged["HfO2"]
    assert hf.mp_id == "mp-1" and hf.jarvis["id"] == "JVASP-1"
    assert "ZrSiO4" in merged and merged["ZrSiO4"].mp_id is None
    values = db_screen.db_values(hf, ["band_gap", "dielectric_constant"], REG, CFG)
    assert {(v.method, v.source_id) for v in values if v.property == "band_gap"} == {
        ("PBE", "mp:mp-1"), ("TBmBJ", "jarvis:JVASP-1"), ("OptB88vdW", "jarvis:JVASP-1")}
    cells = database_row(values, ["band_gap", "dielectric_constant"], REG, CFG.score_tiers)
    assert cells["band_gap"].method == "TBmBJ" and cells["band_gap"].value == 5.6
    assert cells["dielectric_constant"].value == 18.0   # MP's DFPT first in the catalog


def test_with_the_snapshot_a_jarvis_field_is_seen_by_the_screen():
    hull = {"property": "energy_above_hull", "kind": "hard", "op": "<=", "value": 0.05}
    crit = [hull, {"property": "seebeck_n_type", "kind": "soft", "direction": "max", "weight": 0.7},
            {"property": "band_gap", "kind": "soft", "direction": "max", "weight": 0.3}]
    assert plan(criteria=crit).candidate_mode == "hybrid"
    install(site())
    assert plan(criteria=crit).candidate_mode == "db_seeded"


def test_a_run_screens_both_and_never_asks_jarvis_online(tmp_path, monkeypatch):
    install(site())
    asked, online = [], fakes.handler

    def offline_jarvis(request: httpx.Request) -> httpx.Response:
        if request.url.host == "jarvis.nist.gov":
            asked.append(str(request.url))
        return online(request)

    monkeypatch.setattr(fakes, "handler", offline_jarvis)
    run = make_run(tmp_path, provider=FakeProvider())
    run.prepare(REQUEST)
    run.execute()
    assert run.ws.read_json("status.json")["state"] == "done"
    audit = run.ws.path("report_audit.md").read_text()
    assert "Also screened: JARVIS-DFT 3D (dft\\_3d), snapshot 2022-12-12" in audit
    cands = run.ws.read_json("candidates.json")
    assert cands["HfO2"]["mp_id"] == "mp-1"
    assert cands["MgO"]["jarvis_id"] == "JVASP-4" and cands["MgO"]["mp_id"] is None
    # Found only in JARVIS, and held to the required dielectric limit on JARVIS's own value.
    cuts = run.ws.path("cuts.jsonl").read_text()
    assert "fails a required limit: dielectric_constant >= 15 (found 11, DFPT (OptB88vdW))" in cuts
    from triage.graph.store import EvidenceStore
    store = EvidenceStore(run.ws.path("evidence.sqlite"))
    assert any(c.source_id == "jarvis:JVASP-1" and c.method == "TBmBJ"
               for c in store.claims("HfO2", "band_gap"))
    assert asked == []
