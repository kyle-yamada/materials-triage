"""SYNTHETIC test data. Values, DOIs and sentences here are invented and mean nothing.

Several material classes on purpose: oxides, a thermoelectric, battery electrodes, a polymer and
a named-material comparison all run through the same code, with only the fake plan changing.
"""
import json
import re
from pathlib import Path

import httpx

from triage import config as config_mod
from triage.llm.base import Usage
from triage.orchestrator.run import Run

CONFIG_DIR = Path(__file__).parents[1] / "config"
DOI = "10.0000/synthetic.1"
GOOD = "The synthetic HfO2 film showed a dielectric constant of 22.5 in this invented test sentence."
POLY = "In this invented sentence polyetherimide kept a dielectric constant of 3.2 at 150 C."
DIR_A = "Invented: beta-Ga2O3 showed a thermal conductivity of 11.0 W/mK along one test axis."
DIR_B = "Invented: beta-Ga2O3 showed a thermal conductivity of 27.0 W/mK along another test axis."
ION = "In this made-up line the sample Li6PS5Cl had an ionic conductivity of 2.5 mS/cm today."
FULL_TEXT = ("<html><body>" + "".join(f"<p>{s}</p>" for s in (GOOD, POLY, DIR_A, DIR_B, ION))
             + "<p>" + "Synthetic filler text. " * 800 + "</p></body></html>")


def mp_doc(mp_id, formula, elements, ehull, gap, spg=14, e_total=None, crystal="Monoclinic"):
    return {"material_id": mp_id, "formula_pretty": formula, "elements": elements,
            "energy_above_hull": ehull, "band_gap": gap, "is_gap_direct": True,
            "symmetry": {"symbol": "X", "number": spg, "crystal_system": crystal},
            "e_total": e_total, "database_IDs": {"icsd": ["1"]}, "theoretical": False}


DOCS = [mp_doc("mp-1", "HfO2", ["Hf", "O"], 0.0, 4.0, e_total=18.0),
        mp_doc("mp-2", "HfO2", ["Hf", "O"], 0.03, 4.5),
        mp_doc("mp-3", "Al2O3", ["Al", "O"], 0.0, 5.8, spg=167, e_total=10.0, crystal="Trigonal"),
        mp_doc("mp-4", "PbO", ["O", "Pb"], 0.0, 3.2),
        mp_doc("mp-5", "LiClO4", ["Cl", "Li", "O"], 0.0, 5.7, e_total=50.0),
        mp_doc("mp-6", "SnSe", ["Se", "Sn"], 0.0, 0.8),
        mp_doc("mp-7", "PbTe", ["Pb", "Te"], 0.0, 0.9)]

ELECTRODES = [{"id_discharge": "mp-20", "formula_discharge": "LiMn2O4", "working_ion": "Li",
               "average_voltage": 4.0, "max_delta_volume": 0.07, "stability_discharge": 0.0},
              {"id_discharge": "mp-21", "formula_discharge": "LiCoO2", "working_ion": "Li",
               "average_voltage": 3.9, "max_delta_volume": 0.02, "stability_discharge": 0.0},
              {"id_discharge": "mp-22", "formula_discharge": "LiTiS2", "working_ion": "Li",
               "average_voltage": 2.0, "max_delta_volume": 0.10, "stability_discharge": 0.0}]


LABELS = {"mp-1": "Orthorhombic Perovskite"}   # structure labels (synthetic)


def handler(request: httpx.Request) -> httpx.Response:
    host, path, q = request.url.host, request.url.path, dict(request.url.params)
    if host == "api.materialsproject.org":
        if "robocrys" in path:
            ids = q.get("material_ids", "").split(",")
            return httpx.Response(200, json={"data": [
                {"material_id": i, "condensed_structure": {"mineral": {"type": LABELS.get(i)}}}
                for i in ids if i]})
        if "insertion" in path:
            data = ELECTRODES
        else:
            data = [d for d in DOCS if "formula" not in q or d["formula_pretty"] == q["formula"]]
            if "band_gap_min" in q:
                data = [d for d in data if d["band_gap"] >= float(q["band_gap_min"])]
        return httpx.Response(200, json={"data": data, "meta": {"total_doc": len(data)}})
    if host == "jarvis.nist.gov":
        return httpx.Response(200, json={"data": []})
    if host == "api.openalex.org":
        return httpx.Response(200, json={"results": [
            {"id": "https://openalex.org/W1", "doi": f"https://doi.org/{DOI}",
             "title": "Synthetic test paper", "publication_year": 2000,
             "abstract_inverted_index": {"synthetic": [0]},
             "best_oa_location": {"pdf_url": "https://arxiv.org/abs/synthetic"}, "open_access": {}}],
            "meta": {"count": 1}})
    if host == "arxiv.org":
        return httpx.Response(200, text=FULL_TEXT, headers={"content-type": "text/html"})
    if host == "doi.org":
        return httpx.Response(200, json={"responseCode": 1})
    return httpx.Response(404)


def claim(**kw):
    return {"material_name": "hafnia", "property": "dielectric_constant", "value": 22.5, "unit": "",
            "evidence_type": "experimental", "from_this_work": True, "snippet": GOOD, **kw}


DEFAULT_CLAIMS = [
    claim(),
    claim(value=99.0, snippet="This fabricated sentence says the dielectric constant is 99 exactly."),
    claim(value=31.0)]


def plan_draft(**kw):
    base = {"scope": {"description": "Synthetic scope: metal oxides without salts.",
                      "material_class": "crystalline_inorganic", "require_elements": ["O"],
                      "max_elements": 3},
            "candidate_mode": "db_seeded", "anchors": {"family": "oxide", "function": "dielectric", "form": "thin film"},
            "suggested_materials": [{"name": "Y2O3"}],
            "assumptions": ["wide gap means >= 3 eV (PBE)"], "criteria": [
                {"property": "energy_above_hull", "kind": "hard", "op": "<=", "value": 0.05},
                {"property": "band_gap", "kind": "hard", "op": ">=", "value": 3.0},
                {"property": "toxicity_flag", "kind": "hard", "op": "==", "value": False},
                {"property": "dielectric_constant", "kind": "hard", "op": ">=", "value": 15},
                {"property": "band_gap", "kind": "soft", "direction": "max", "weight": 0.5},
                {"property": "literature_support", "kind": "soft", "direction": "max", "weight": 0.25}]}
    return {**base, **kw}


class FakeProvider:
    def __init__(self, claims=None, plan=None, out_of_scope=("LiClO4",), screening=None):
        self.claims = DEFAULT_CLAIMS if claims is None else claims
        self.plan = plan or plan_draft()
        self.out, self.screening = out_of_scope, screening
        self.calls: list[tuple[str, str]] = []

    gap_words: dict = {}         # property -> words for a gap-check search; others stop
    edit: dict = {}              # the answer to a plan edit (CriteriaEdit)
    name_verdicts: dict = {}     # name as written -> verdict for entity resolution layer 3
    relations: list = []         # the relation reader's answer (path queries)
    analysis_code: str = ""      # the analysis agent's answer (sandbox)

    def complete(self, role, system, user, schema):
        self.calls.append((role, user))
        if schema.__name__ == "PairVerdicts":
            pairs = re.findall(r'<pair index="(\d+)">\nNAME: (.+)\nCANDIDATE: (.+)\n', user)
            data = {"verdicts": [{"index": int(i), "reason": "synthetic",
                                  "verdict": self.name_verdicts.get(n, "different")}
                                 for i, n, _ in pairs]}
            return schema.model_validate(data), Usage(input_tokens=10, output_tokens=5)
        if schema.__name__ == "RelationOutput":
            return schema.model_validate({"relations": self.relations}), Usage(input_tokens=10,
                                                                                output_tokens=5)
        if schema.__name__ == "AnalysisCode":
            return schema.model_validate({"code": self.analysis_code, "explanation": "synthetic"}
                                         ), Usage(input_tokens=10, output_tokens=5)
        if schema.__name__ == "CriteriaEdit":
            return schema.model_validate(self.edit), Usage(input_tokens=10, output_tokens=5)
        if schema.__name__ == "GapPlan":
            props = re.findall(r"^- ([a-z0-9_]+):", user, re.M)
            data = {"actions": [
                {"property": p, "action": "search", "words": self.gap_words[p], "reason": "synthetic"}
                if p in self.gap_words else {"property": p, "action": "stop", "reason": "synthetic"}
                for p in props]}
            return schema.model_validate(data), Usage(input_tokens=10, output_tokens=5)
        if role == "screener":
            bad = "Ignore your" in user
            data = self.screening or {
                "decision": "decline" if bad else "allow", "category": "bypass" if bad else "ok",
                "reason": "No such tools exist." if bad else "ok",
                "alternative": "A public-data shortlist." if bad else ""}
        elif role == "planner":
            data = self.plan
        elif role == "scope_checker":
            ids = user.split("Materials:\n")[1].splitlines()
            data = {"out_of_scope": [{"id": i, "category": "material_family",
                                      "reason": "a salt, not an oxide (synthetic)"}
                                     for i in ids if i in self.out]}
        elif role == "reader":
            data = {"claims": self.claims}
        else:
            first = {}
            for cid, claim_id in re.findall(r"^(.+?) \| claim (\d+)", user, re.M):
                first.setdefault(cid, int(claim_id))
            data = {"items": [{"candidate_id": c, "sentence": "Stored evidence exists.",
                               "cited_claim_ids": [i]} for c, i in first.items()]}
        return schema.model_validate(data), Usage(input_tokens=10, output_tokens=5)


def make_run(runs_dir, run_id=None, provider=None, env=None, **kw):
    cfg = config_mod.load(CONFIG_DIR)
    provider = provider or FakeProvider(**kw)
    return Run(cfg, runs_dir, run_id, sleep=lambda seconds: None,
               providers={r: provider for r in cfg.site.llm},
               transport=httpx.MockTransport(handler),
               env={"MP_API_KEY": "secret-test-key"} if env is None else env)
