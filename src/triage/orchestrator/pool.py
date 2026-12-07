"""Candidate assembly: database screen, model recall, literature seeding and named materials."""
from ..config import Config
from ..graph.entities import Resolved, Resolver
from ..graph.matrix import database_row
from ..graph.store import EvidenceStore
from ..llm.base import LLM, LLMError
from ..net.client import NetClient, NetworkError
from ..planner.plan import MaterialRef, ScreeningPlan
from ..registry import Registry
from ..scoring import limits
from ..literature.landscape import POOL_ROLES
from ..scoring.score import score
from ..screen import db_screen, families
from ..screen.db_screen import Candidate, element_violation, make_candidate, toxic_blocklist
from ..screen.scope_check import BATCH, out_of_scope

MAX_SCOPE_BATCHES = 6
MAX_ADMITTED = 80
FOUND = "found with values in papers"
SEED_REF = "seed (reference)"
SEED_VARIANT = "seed variant in papers"
PATH = "pointed to by a chain of relations"
CRYSTAL_CLASSES = ("crystalline_inorganic", "mixed", "unspecified")


class PoolBuilder:
    db_top_tie = 0                                    # set by the screen; 0 before it runs

    def __init__(self, plan: ScreeningPlan, registry: Registry, resolver: Resolver,
                 config: Config, store: EvidenceStore, net: NetClient, llm: LLM,
                 mp_key: str, replay: bool, status, snapshots: dict | None = None):
        self.plan, self.registry, self.resolver, self.config = plan, registry, resolver, config
        self.store, self.net, self.llm = store, net, llm
        self.mp_key, self.replay, self.status = mp_key, replay, status
        # Local database snapshots that are installed (screen/snapshots.py), by source id.
        self.snapshots = {k: v for k, v in (snapshots or {}).items() if v.available}
        self.db_pool: dict[str, Candidate] = {}
        self.db_ranked: list[str] = []
        self.suggested: list[Candidate] = []
        self.literature: list[Candidate] = []
        self.cuts: list[dict] = []
        self.notes: list[str] = []
        self.screen_info: dict = {}
        self.misses: list[str] = []
        self.pool_size = 0
        self.scope_unchecked = 0
        self.db_separates = True
        self.db_top_tie = 0                           # forms sharing the best preliminary score
        self.db_failed: dict[str, list[str]] = {}     # screened out by database values
        self.db_failed_examples: list[str] = []       # the ones that came closest
        self.reserve_db: list[Candidate] = []         # passed the scope check, not yet needed
        self.unchecked_db: list[Candidate] = []
        self.reserve_extras: list[Candidate] = []
        self.in_play: set[str] = set()
        self.ranked_extras: list[Candidate] = []
        # formula -> (order listed, id of the form to investigate)
        self.recalled: dict[str, tuple[int, str]] = {}
        self.model_recalled: set[str] = set()   # the ones the model itself suggested
        self.other_forms: dict[str, list[str]] = {}             # chosen id -> forms passed over
        self.recorded: set[str] = set()
        # Materials the literature quotes that were not among the screened forms, and why.
        self.screen_missed: list[dict] = []
        for ref in plan.given_materials + plan.suggested_materials:
            if ref.aliases and self.resolver.resolve(ref.name).formula is None:
                resolver.add_named(ref.name, ref.aliases)
                self.notes.append(f"Aliases for '{ref.name}' were drafted by the model and are "
                                  f"unchecked: {', '.join(ref.aliases)}.")

    def cut(self, cid: str, reason: str, mp_id: str = "") -> None:
        self.cuts.append({"id": cid, "mp_id": mp_id, "reason": reason})

    def _need_key(self) -> str:
        if not self.mp_key and not self.replay:
            raise RuntimeError("MP_API_KEY is not set")
        return self.mp_key

    @property
    def jarvis(self):
        return self.snapshots.get("jarvis")

    def record(self, c: Candidate) -> None:
        if c.id not in self.recorded:
            self.recorded.add(c.id)
            group = c.spacegroup_number or c.given_spacegroup
            if self.jarvis and c.jarvis is None and c.db_source != "jarvis" and c.key and group:
                c.jarvis = self.jarvis.match(c.key, group)
            db_screen.record_claims(self.store, c, self.plan.properties(), self.registry,
                                    self.config)

    # ---- database screen ----------------------------------------------------
    def screen(self) -> None:
        source, queries = db_screen.build_query(self.plan, self.registry, self.config)
        self.screen_info = {"source": source, "queries": queries}
        self.status("db_screen", f"querying Materials Project ({source})")
        docs = db_screen.fetch(self.net, source, queries, self._need_key())
        self.pool_size = len(docs)
        found, cuts = db_screen.to_candidates(docs, source, self.plan, self.registry, self.config)
        self.cuts += cuts
        sources = db_screen.screened_sources(self.plan.properties(), self.plan.scope.working_ion,
                                             self.registry, tuple(self.snapshots))
        for sid in sources[1:]:
            snap = self.snapshots[sid]
            self.status("db_screen", f"screening {snap.label}")
            more, more_cuts, matched = db_screen.snapshot_screen(
                snap, self.plan, self.registry, self.config)
            mp_forms = len(found)
            found = db_screen.merge_screens(found, more, snap)
            self.cuts += more_cuts
            self.pool_size += matched
            self.screen_info.setdefault("snapshots", []).append(
                f"{snap.label} (local; {snap.spec.licence}; doi {snap.spec.doi}): {matched} "
                f"entries pass, {len(more)} forms, {len(found) - mp_forms} of them not in "
                "Materials Project. Each database is held to the limits on its own values.")
        if source == "mp_summary" and "jarvis" not in self.snapshots and any(
                e.source == "jarvis" for p in self.plan.properties()
                for e in self.registry.get(p).db):
            self.notes.append("The JARVIS snapshot is not installed (config/databases.yaml), so "
                              "only Materials Project was screened; JARVIS values are looked up "
                              "online for shortlisted candidates.")
        if not found:
            self.misses = db_screen.nearest_misses(
                self.net, source, queries, self.plan, self.registry, self.config, self.mp_key)
            self.notes.append("No database entry passes all the screen limits.")
        self.db_pool = {c.id: c for c in found}
        props = self.plan.properties()
        matrix = {c.id: database_row(
            db_screen.db_values(c, props, self.registry, self.config), props, self.registry,
            self.config.score_tiers) for c in found}
        scores = {s.id: s.score for s in score(
            matrix, self.plan, self.config.score_tiers, self.config.missing_policy)}
        # A required limit that the database's own values already fail needs no further work.
        for c in found:
            if misses := limits.failed_requirements(
                    matrix[c.id], self.plan, self.config.score_tiers, self.registry):
                self.db_failed[c.id] = misses
                self.cut(c.id, f"database value fails a required limit: {'; '.join(misses)}",
                         c.db_id or "")
        if self.db_failed:
            self.db_failed_examples = sorted(
                self.db_failed, key=lambda i: (len(self.db_failed[i]), -scores[i], i))[:5]
            self.notes.append(f"{len(self.db_failed)} screened materials fail a required limit on "
                              "database values and were not evaluated further.")
            if len(self.db_failed) == len(found):
                near = sorted(found, key=lambda c: (len(self.db_failed[c.id]),
                                                    -scores[c.id], c.id))[:5]
                self.misses += [f"{c.id}: fails {'; '.join(self.db_failed[c.id])}" for c in near]
        member = self._family_members([c for c in found if c.id not in self.db_failed])
        # Members of a structure family the plan names go first. Ties are broken by what is
        # most testable: known to have been made, then most stable.
        order = sorted(found, key=lambda c: (
            c.id not in member, -scores[c.id], c.in_icsd is False,
            c.hull if c.hull is not None else 1e9, c.id))
        self.db_ranked = [c.id for c in order if c.id not in self.db_failed]
        if self.db_ranked:
            first = self.db_ranked[0]
            group = lambda i: (i in member, round(scores[i], 9))
            self.db_top_tie = sum(1 for i in self.db_ranked if group(i) == group(first))
        if len(set(scores.values())) <= 1 and len(found) > 1:
            self.db_separates = False
            self.notes.append(
                f"No database property in this plan separates the {len(found)} materials that "
                "passed the screen. Shortlist places go first to materials with another reason to "
                "be there (model recall or papers); any other database picks are arbitrary, taken "
                "by synthesis record, stability and then name.")
        late = [c.property for c in self.plan.soft() if self.registry.get(c.property).db
                and not db_screen.screen_ranks(self.registry, c.property, sources)]
        if late:
            self.notes.append(f"The preliminary ranking could not use {', '.join(late)}: that data "
                              "is fetched only for shortlisted candidates.")

    def _family_members(self, forms: list[Candidate]) -> set[str]:
        """Screened forms Materials Project labels as members of the structure family the plan
        names (empty when it names none, or the labels cannot be fetched)."""
        family = families.named(self.plan.anchors.family, families.load(self.config.config_dir))
        ids = [c.mp_id for c in forms if c.mp_id]
        if family is None or not ids:
            return set()
        try:
            label = families.labels(self.net, ids, self._need_key())
        except (NetworkError, families.LabelError, KeyError, ValueError, RuntimeError) as e:
            self.notes.append(f"Structure labels could not be fetched ({e}), so screened forms "
                              f"were not sorted by {family.name} membership.")
            return set()
        for c in forms:
            c.structure_type = label.get(c.mp_id or "")
        member = {c.id for c in forms if family.has(c.structure_type)}
        self.screen_info["family"] = family.name
        self.notes.append(
            f"The plan names the {family.name} family: Materials Project labels {len(member)} of "
            f"the {len(forms)} screened forms as {family.name}s, and they are queued first. A "
            "missing label does not rule a form out (distorted members are often unlabelled); "
            "the rest follow, and the scope check still applies to every pick."
            + ("" if len(ids) == len(forms) else
               f" {len(forms) - len(ids)} forms held only by JARVIS have no label."))
        return member

    # ---- named and recalled materials --------------------------------------
    def _lookup(self, c: Candidate) -> list[Candidate]:
        if not c.formula or self.plan.scope.material_class not in CRYSTAL_CLASSES:
            return []
        if not any(self.registry.get(p).source("mp_summary") for p in self.plan.properties()):
            return []
        try:
            return db_screen.lookup(self.net, c.formula, self.plan, self.registry, self._need_key())
        except (NetworkError, db_screen.ScreenError, KeyError, ValueError) as e:
            self.notes.append(f"{c.id}: database lookup failed: {e}")
            return []

    def _attach(self, c: Candidate, entry: Candidate) -> None:
        for field in ("db_source", "doc", "mp_id", "jarvis_id", "jarvis", "hull",
                      "spacegroup_number", "crystal_system", "in_icsd"):
            setattr(c, field, getattr(entry, field))
        if not c.elements:
            c.elements = entry.elements

    def _ref(self, ref: MaterialRef, origin: str) -> Candidate:
        r = self.resolver.resolve(ref.name)
        return make_candidate(r, ref.name, origin, r.phase)

    def _describe_forms(self, entries: list[Candidate], keep: int = 6) -> str:
        seen = list(dict.fromkeys(
            f"{e.crystal_system} #{e.spacegroup_number}" for e in entries))
        return ", ".join(seen[:keep]) + (f" and {len(seen) - keep} more" if len(seen) > keep else "")

    def given(self) -> list[Candidate]:
        out: dict[str, Candidate] = {}
        for ref in self.plan.given_materials:
            c = self._ref(ref, "given")
            if c.id in out:
                continue
            entries = self._lookup(c)
            match = [e for e in entries
                     if c.given_spacegroup and e.spacegroup_number == c.given_spacegroup]
            if match:
                self._attach(c, match[0])
                self.notes.append(f"{c.id}: database values are for space group "
                                  f"{c.given_spacegroup}, entry {match[0].mp_id}.")
            elif entries:
                why = ("the request states no crystal form" if not c.own_form.stated else
                       f"the label '{c.given_phase}' cannot be tied to a database space group")
                self.notes.append(f"{c.id}: no database values applied because {why}. Database "
                                  f"forms of {c.formula}: {self._describe_forms(entries)}.")
            if hit := element_violation(c.elements, self.plan, self.config, bool(c.formula)):
                self.notes.append(f"{c.id} was named in the request but breaks a scope rule: {hit}.")
            out[c.id] = c
        return list(out.values())

    def recall(self) -> None:
        for position, ref in enumerate(self.plan.suggested_materials):
            c = self._ref(ref, "suggested")
            forms = [f for f in self.db_pool.values() if f.key == c.key]
            if c.own_form.stated:
                forms = [f for f in forms
                         if c.given_spacegroup and f.spacegroup_number == c.given_spacegroup]
            if forms:
                best = db_screen.established_form(forms)
                if misses := self.db_failed.get(best.id):
                    # Another form passing the limit must not be presented as the recalled one.
                    self.cut(best.id, "suggested by the model, but the form it most likely means "
                                      f"fails a required limit on database values: {'; '.join(misses)}",
                             best.db_id or "")
                    continue
                self.recalled.setdefault(c.key, (position, best.id))
                self.model_recalled.add(c.key)
                continue
            if any(s.id == c.id for s in self.suggested):
                continue
            if hit := element_violation(c.elements, self.plan, self.config, bool(c.formula)):
                self.cut(c.id, f"suggested by the model, but has {hit}")
                continue
            if any(f.key == c.key for f in self.db_pool.values()):
                self.notes.append(
                    f"{c.id}: recalled by the model. No database form that passes the screen can be "
                    "identified with it, so it is kept without database values.")
            self.suggested.append(c)

    # ---- literature landscape ---------------------------------------------------
    def landscape(self, roles: dict[str, dict]) -> None:
        """Materials the field presents as established, emerging or frontier join the pool.
        A role is stated for a composition (or a named form), so it never moves database values."""
        for key, info in sorted(roles.items()):
            entity, found = info["entity"], info["roles"]
            forms = [f for f in self.db_pool.values() if f.key == key]
            if entity.spacegroup:
                forms = [f for f in forms if f.spacegroup_number == entity.spacegroup]
            if not any(r in POOL_ROLES for r in found):
                for f in forms:
                    f.roles = found          # shown as replaced or abandoned, never added
                continue
            if forms:
                best = db_screen.established_form(forms)
                if best.id in self.db_failed:
                    self.cut(best.id, "in the landscape, but its established form fails a "
                                      "required limit on database values", best.db_id or "")
                    continue
                best.roles = found
                if "landscape" not in best.origins:
                    best.origins.append("landscape")
                self.recalled.setdefault(key, (len(self.plan.suggested_materials), best.id))
                continue
            existing = next((s for s in self.suggested if s.key == key), None)
            if existing:
                existing.roles = found
                if "landscape" not in existing.origins:
                    existing.origins.append("landscape")
                continue
            c, reason = self.admit(entity, info["name"], origin="landscape")
            if c is None:
                self.cut(info["name"], f"in the landscape, but {reason}")
            else:
                c.roles = found

    def mentions(self, found: dict[str, dict], limit: int | None = None) -> None:
        """Materials quoted in the literature join the pool, saying only that they were
        mentioned. No role is claimed, and like any candidate they need property evidence to be
        ranked. They queue behind recalled materials, and the scope check applies to them.

        When a database screen ran, a quoted material it did not pass still joins, because the
        miss may show the query was too narrow (design note §4): one the databases do not hold,
        and one whose database form fails a required limit that values from papers could settle
        (a computed band gap that runs low). It is refused only for the scientist's own rules
        (element rules, material class), or when only database values bear on the failed limit.
        Each such material is listed with the reason (`screen_missed`). `limit` caps how many
        materials the screen did not pass may join."""
        screened = bool(self.screen_info)
        added = 0
        for key, info in sorted(found.items()):
            entity, tag, name = info["entity"], info["tag"], info["name"]
            room = limit is None or added < limit
            forms = [f for f in self.db_pool.values() if f.key == key]
            if entity.spacegroup:
                forms = [f for f in forms if f.spacegroup_number == entity.spacegroup]
            if forms:
                best = db_screen.established_form(forms)
                if best.id in self.db_failed:
                    misses = self.db_failed[best.id]
                    if self._papers_can_settle(misses) and room:
                        self._join(best, tag)
                        added += 1
                        self._missed(name, f"its database form {best.label} fails "
                                     f"{'; '.join(misses)} on database values; added so that "
                                     "values from papers can settle it", True)
                    else:
                        self._missed(name, f"its database form {best.label} fails "
                                     f"{'; '.join(misses)} on database values; "
                                     + ("the limit on quoted materials was reached" if
                                        self._papers_can_settle(misses) else
                                        "values from papers cannot change that"), False)
                    continue
                if tag not in best.origins:
                    best.origins.append(tag)
                self.recalled.setdefault(key, (len(self.plan.suggested_materials), best.id))
                continue
            existing = next((s for s in self.suggested if s.key == key), None)
            if existing:
                if tag not in existing.origins:
                    existing.origins.append(tag)
                continue
            if any(c.key == key for c in self.literature):
                continue
            if screened and not room:
                self._missed(name, "not returned by the database screen; the limit on quoted "
                             "materials was reached", False)
                self.cut(name, f"{tag}, but the limit on quoted materials was reached")
                continue
            if screened and entity.formula and not (hit := element_violation(
                    entity.elements, self.plan, self.config, True)):
                applicable, entries = self._lookup_named(entity)
                if entries:
                    form = db_screen.established_form(entries)
                    misses = self._database_misses(form)
                    if misses and not self._papers_can_settle(misses):
                        self._missed(name, f"in Materials Project as {form.mp_id}, which fails "
                                     f"{'; '.join(misses)}; values from papers cannot change "
                                     "that", False)
                        self.cut(name, f"{tag}, but its database form fails a required limit")
                        continue
                    self._join(form, tag)
                    added += 1
                    self._missed(name, f"in Materials Project as {form.mp_id} ({form.label}), "
                                 + (f"which fails {'; '.join(misses)} on database values; added "
                                    "so that values from papers can settle it" if misses else
                                    "which meets the limits on database values but was not "
                                    "returned by the query"), True)
                    continue
                c, reason = self.admit(entity, name, origin=tag)
                if c is None:
                    self._missed(name, reason, False)
                    self.cut(name, f"{tag}, but {reason}")
                else:
                    added += 1
                    self._missed(name, "not in Materials Project" if applicable else
                                 "not returned by the database screen", True)
                continue
            c, reason = self.admit(entity, name, origin=tag)
            if c is None:
                self.cut(name, f"{tag}, but {reason}")
                if screened:
                    self._missed(name, reason, False)
            else:
                added += 1
                if screened:
                    self._missed(name, "not returned by the database screen (no composition "
                                 "to look up)", True)

    def _missed(self, name: str, why: str, added: bool) -> None:
        self.screen_missed.append({"name": name, "why": why, "added": added})

    def _papers_can_settle(self, misses: list[str]) -> bool:
        """Every failed limit is on a property papers report (failures read 'band_gap >= 5 ...')."""
        props = {m.split(" ", 1)[0] for m in misses}
        return all(p in self.registry and self.registry.get(p).literature for p in props)

    def _join(self, form: Candidate, tag: str) -> None:
        """A database form joins as a quoted material, with its database values."""
        if tag not in form.origins:
            form.origins.append(tag)
        self.cuts = [x for x in self.cuts if x["id"] != form.id]
        if all(c.id != form.id for c in self.literature):
            self.literature.append(form)

    def _lookup_named(self, entity: Resolved) -> tuple[bool, list[Candidate]]:
        """(whether a lookup applies, Materials Project entries) for a composition the screen
        did not return. Electrode screens use another source, so no lookup applies there."""
        if self.screen_info.get("source") != "mp_summary":
            return False, []
        probe = make_candidate(entity, entity.key, "lookup", None)
        if not probe.formula or self.plan.scope.material_class not in CRYSTAL_CLASSES:
            return False, []
        if entity.spacegroup:
            return True, [e for e in self._lookup(probe)
                          if e.spacegroup_number == entity.spacegroup]
        return True, self._lookup(probe)

    def _database_misses(self, form: Candidate) -> list[str]:
        props = self.plan.properties()
        row = database_row(db_screen.db_values(form, props, self.registry, self.config), props,
                           self.registry, self.config.score_tiers)
        return limits.failed_requirements(row, self.plan, self.config.score_tiers, self.registry)

    # ---- literature seeding -------------------------------------------------
    def admit(self, entity: Resolved, name: str, origin: str = FOUND):
        phase = entity.phase if entity.spacegroup else None
        wanted_id = f"{entity.key} [{phase}]" if phase else entity.key
        for c in self.literature:
            if c.id == wanted_id:
                return c, ""
        if entity.formula is None and self.resolver.is_generic(name):
            return None, f"'{name}' does not identify a specific material"
        if self.plan.scope.material_class == "crystalline_inorganic" and entity.kind == "named":
            return None, f"'{name}' is not a recognisable composition"
        if hit := element_violation(entity.elements, self.plan, self.config, bool(entity.formula)):
            return None, f"'{name}' is out of scope: {hit}"
        if len(self.literature) >= MAX_ADMITTED:
            return None, "literature candidate limit reached"
        c = make_candidate(entity, " ".join(name.split()), origin, phase)
        self.literature.append(c)
        return c, ""

    # ---- scope check --------------------------------------------------------
    def _element_rules(self) -> str:
        s = self.plan.scope
        excluded = list(dict.fromkeys(s.exclude_elements + toxic_blocklist(self.plan, self.config)))
        rules = [f"must not contain: {', '.join(excluded)}"] if excluded else []
        if s.require_elements:
            rules.append(f"must contain: {', '.join(s.require_elements)}")
        return "; ".join(rules)

    def _check(self, items: list[Candidate]) -> set[str]:
        """Ids ruled out. A failed check keeps the candidates and says so."""
        ruled_out: dict[str, str] = {}
        for has_formula in (True, False):
            group = [c.id for c in items if bool(c.formula) is has_formula]
            if not group:
                continue
            try:
                ruled_out |= out_of_scope(self.llm, self.plan.scope.description, group,
                                          has_formula, self._element_rules())
            except LLMError as e:
                self.scope_unchecked += len(group)
                self.notes.append(f"Scope was NOT checked for {len(group)} candidates: {e}")
        for cid, why in ruled_out.items():
            self.cut(cid, f"out of scope (model judgment): {why}")
        return set(ruled_out)

    # ---- selection ------------------------------------------------------------
    def _one_form_each(self, support) -> list[Candidate]:
        """One form per formula, in order of the formula's best preliminary rank. The form is
        one with paper evidence; else, for a recalled formula, its established form (synthesis
        record, then energy; never property scores); else the best ranked."""
        grouped: dict[str, list[Candidate]] = {}
        for cid in self.db_ranked:
            grouped.setdefault(self.db_pool[cid].key, []).append(self.db_pool[cid])
        out = []
        for key, forms in grouped.items():
            wanted = self.recalled.get(key, (0, ""))[1]
            best = min(range(len(forms)), key=lambda i: (
                -support(forms[i].id), forms[i].id != wanted, i))
            chosen = forms[best]
            if (chosen.id == wanted and key in self.model_recalled
                    and "suggested" not in chosen.origins):
                chosen.origins.append("suggested")
            if wanted and chosen.id == wanted:
                self.notes.append(
                    f"{chosen.label}: investigated for the recalled formula {key} because it has "
                    "a synthesis record and the lowest energy among forms that passed the screen"
                    + (f" ({len(forms) - 1} other forms)." if len(forms) > 1 else "."))
            self.other_forms[chosen.id] = [f.id for f in forms if f is not chosen]
            out.append(chosen)
        return out

    def _share_places(self, ranked: list[Candidate]) -> list[Candidate]:
        """Literature-led: materials known for the use (suggested by the model or mentioned in
        reviews) and materials a paper happened to give a value take turns, each in its own
        order. Otherwise any material with a value, however off target, goes ahead of all the
        known ones, which are then never searched for. A material with a value that misses a
        place can still join afterwards (`found`); a known one could not."""
        admitted = {c.id for c in self.literature}
        known_ids = {c.id for c in self.suggested}
        first = [c for c in ranked if SEED_REF in c.origins
                 or (c.id in admitted and c.id in known_ids)]
        rest = [c for c in ranked if c not in first]
        known = [c for c in rest if c.id in known_ids]
        papers = [c for c in rest if c.id not in known_ids]
        turns = [c for pair in zip(known, papers) for c in pair]
        n = min(len(known), len(papers))
        return first + turns + known[n:] + papers[n:]

    def select(self, top_n: int, support) -> list[Candidate]:
        """Database picks in preliminary order, with up to half the places for the rest."""
        db_queue = self._one_form_each(support)
        recalled = [c for c in db_queue
                    if c.key in self.recalled and c.id == self.recalled[c.key][1]]
        extras = {c.id: c for c in self.literature}
        for c in [*self.suggested, *recalled]:
            extras.setdefault(c.id, c)
        suggested_ids = {c.id for c in [*self.suggested, *recalled] if "suggested" in c.origins}
        in_both = {c.id for c in self.literature} & suggested_ids
        order = {}                                        # the order the model listed them in
        for i, ref in enumerate(self.plan.suggested_materials):
            order.setdefault(self.resolver.resolve(ref.name).key, i)
        admitted = {c.id: i for i, c in enumerate(self.literature)}
        ranked = sorted(extras.values(), key=lambda c: (
            SEED_REF not in c.origins, c.id not in in_both, -support(c.id), c.id not in suggested_ids,
            order.get(c.key, len(order)), admitted.get(c.id, len(admitted)), c.id))
        if not self.db_pool:
            ranked = self._share_places(ranked)
        ruled_out = self._check(ranked)
        ranked = [c for c in ranked if c.id not in ruled_out]
        # Half the places, unless the database cannot tell its materials apart: no property
        # separates them, or more forms tie at the top than there are places, so any database
        # pick would be taken by synthesis record, stability and then name.
        tied = self.db_separates and self.db_top_tie > top_n
        separates = self.db_separates and not tied
        reserved = min(len(ranked), top_n // 2 if self.db_pool and separates else top_n)
        chosen = ranked[:reserved]
        taken = {c.id for c in chosen}
        queue = [c for c in db_queue if c.id not in taken and c.id not in ruled_out]
        slots = top_n - len(chosen)
        accepted: list[Candidate] = []
        start = 0
        while len(accepted) < slots and start < len(queue) and start < BATCH * MAX_SCOPE_BATCHES:
            batch = queue[start:start + BATCH]
            out = self._check(batch)
            accepted += [c for c in batch if c.id not in out]
            start += BATCH
        picked = accepted[:slots]
        if tied:
            self.notes.append(
                f"{self.db_top_tie} screened forms tie at the top of the preliminary ranking, "
                f"more than the {top_n} places, so the database properties in this plan cannot "
                "choose among them. Places went first to materials with another reason to be "
                "there (model recall or papers)" + (
                    f"; the database picks {', '.join(c.id for c in picked)} were taken from the "
                    "tied forms by synthesis record, stability and then name, so which of them "
                    "were picked is arbitrary." if picked else "."))
        spare = top_n - len(chosen) - len(picked)
        used_extras = reserved + max(spare, 0)
        chosen = picked + chosen + [c for c in ranked[reserved:used_extras]
                                    if c.id not in {p.id for p in picked}]
        chosen = list({c.id: c for c in chosen}.values())
        self.in_play = {c.id for c in chosen}
        self.reserve_db = [c for c in accepted[slots:] if c.id not in self.in_play]
        self.unchecked_db = [c for c in queue[start:] if c.id not in self.in_play]
        self.reserve_extras = [c for c in ranked[used_extras:] if c.id not in self.in_play]
        self.ranked_extras = ranked
        return chosen

    def seed_references(self, seeds: list[str]) -> None:
        """The materials a request asks to resemble or improve on, shown as reference points:
        first in line, never removed by evidence (like named materials)."""
        for name in seeds:
            entity = self.resolver.resolve(name)
            c, why = self.admit(entity, name, origin=SEED_REF)
            if c is None:
                self.notes.append(f"seed material '{name}' was not added: {why}")
            elif SEED_REF not in c.origins:
                c.origins.insert(0, SEED_REF)

    def curated(self, found: list[tuple], limit: int) -> None:
        """Candidates from curated collections, in the collection's order (best documented first),
        through the same element and specificity checks as other admitted materials."""
        added = 0
        for entity, name, label in found:
            if added >= limit:
                break
            c, why = self.admit(entity, name, origin=f"curated collection ({label})")
            if c:
                added += 1
            elif why and "out of scope" in why:
                self.cut(entity.key, why)
        if found:
            self.notes.append(f"{added} candidates taken from curated collections (at most {limit}).")

    def found(self, evaluated: set[str], support, limit: int) -> list[Candidate]:
        """Materials outside the shortlist that papers read for it gave a verified value: screened
        ones and ones admitted while reading. Most supported first, through the scope check, at
        most `limit`. Their values are already stored, so they are not searched for again."""
        cut = {x["id"] for x in self.cuts}
        pool = {c.id: c for c in [*self.db_pool.values(), *self.suggested, *self.literature]}
        ready = sorted((c for c in pool.values() if c.id not in evaluated and c.id not in cut
                        and support(c.id) > 0), key=lambda c: (-support(c.id), c.id))
        chosen: list[Candidate] = []
        for start in range(0, len(ready), BATCH):
            if len(chosen) >= limit:
                break
            batch = ready[start:start + BATCH]
            out = self._check(batch)
            chosen += [c for c in batch if c.id not in out]
        chosen = chosen[:limit]
        for c in chosen:
            if FOUND not in c.origins:
                c.origins.append(FOUND)
            self.in_play.add(c.id)
        return chosen

    def chain_start(self, name: str):
        """A host a verified relation names, as a chain start (design note §5): a composition
        the request's element rules allow. It is not added to the pool; only a material a chain
        then proposes is. Returns (candidate, "") or (None, why not)."""
        entity = self.resolver.resolve(name)
        if entity.formula is None:
            return None, f"'{name}' is not a composition"
        if hit := element_violation(entity.elements, self.plan, self.config, True):
            return None, f"'{name}' is out of scope: {hit}"
        return make_candidate(entity, " ".join(name.split()), PATH, None), ""

    def from_chains(self, names: list[str], evaluated: set[str], limit: int) -> tuple[list, list[str]]:
        """Materials a chain of relations points to (design note §5): admitted, scope-checked,
        at most `limit`. Returns (candidates, reasons others were not added)."""
        chosen, notes = [], []
        for name in names:
            if len(chosen) >= limit:
                notes.append(f"'{name}': chain candidate limit reached")
                continue
            c, why = self.admit(self.resolver.resolve(name), name, origin=PATH)
            if c is None:
                notes.append(f"'{name}': {why}")
            elif c.id not in evaluated and c not in chosen:
                chosen.append(c)
        out = self._check(chosen) if chosen else set()
        notes += [f"'{c.name}': out of scope (scope check)" for c in chosen if c.id in out]
        chosen = [c for c in chosen if c.id not in out]
        for c in chosen:
            if PATH not in c.origins:
                c.origins.append(PATH)
            self.in_play.add(c.id)
        return chosen, notes

    def replacements(self, n: int) -> list[Candidate]:
        """The next candidates in line, after some were removed."""
        out: list[Candidate] = []
        while len(out) < n:
            if not self.reserve_db and self.unchecked_db:
                batch, self.unchecked_db = self.unchecked_db[:BATCH], self.unchecked_db[BATCH:]
                ruled_out = self._check(batch)
                self.reserve_db = [c for c in batch if c.id not in ruled_out]
                continue
            source = self.reserve_db or self.reserve_extras
            if not source:
                break
            c = source.pop(0)
            if c.id not in self.in_play:
                self.in_play.add(c.id)
                out.append(c)
        return out

    def finish_cuts(self) -> None:
        """Record why everything that was never evaluated is absent."""
        done = {x["id"] for x in self.cuts}
        position = {cid: i for i, cid in enumerate(self.db_ranked, 1)}
        for chosen, others in self.other_forms.items():
            if chosen in self.in_play:
                for cid in others:
                    if cid not in self.in_play and cid not in done:
                        self.cut(cid, f"another form of this composition was investigated: {chosen}",
                                 self.db_pool[cid].db_id or "")
                        done.add(cid)
        for cid, i in position.items():
            if cid not in self.in_play and cid not in done:
                self.cut(cid, f"preliminary rank {i}, below the shortlist",
                         self.db_pool[cid].db_id or "")
        for c in self.ranked_extras:
            if c.id not in self.in_play and c.id not in position:
                self.cut(c.id, "no place left in the shortlist")
