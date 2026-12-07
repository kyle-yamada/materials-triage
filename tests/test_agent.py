"""The chat assistant: Claude with tools over a finished run (agent/). SYNTHETIC: a scripted
fake client stands in for Claude, and the run uses fake papers and models."""
import json
import time

import pytest
from fakes import CONFIG_DIR, make_run
from fastapi.testclient import TestClient

from triage.agent import tools as tools_mod
from triage.agent.check import check_answer, number_pool
from triage.agent.loop import Assistant
from triage.graph.store import Claim, EvidenceStore
from triage.web.app import create_app

REQUEST = "Synthetic request about oxide dielectrics for thin films."


class Block(dict):
    def to_dict(self):
        return dict(self)


class Usage:
    input_tokens, output_tokens, cache_read_input_tokens = 100, 20, 80


class Reply:
    def __init__(self, blocks, stop):
        self.content, self.stop_reason = [Block(b) for b in blocks], stop
        self.usage, self.model = Usage(), "claude-opus-5-5"


def text(t):
    return Reply([{"type": "text", "text": t}], "end_turn")


def tool(name, args, i="t1"):
    return Reply([{"type": "tool_use", "id": i, "name": name, "input": args}], "tool_use")


class FakeClient:
    """Answers with the scripted replies in order; each may be a function of the request."""
    def __init__(self, script):
        self.script, self.requests = list(script), []
        outer = self

        class Messages:
            def create(self, **kw):
                outer.requests.append(json.loads(json.dumps(kw, default=str)))
                nxt = outer.script.pop(0)
                return nxt(kw) if callable(nxt) else nxt

        class Beta:
            messages = Messages()
        self.beta = Beta()


def finished(tmp_path):
    run = make_run(tmp_path)
    run.prepare(REQUEST)
    run.execute()
    return run.ws.dir


def session(run_dir, tmp_path):
    return tools_mod.Session(run_dir, CONFIG_DIR, lambda i: make_run(tmp_path, i))


def a_counted_claim(run_dir) -> Claim:
    matrix = json.loads((run_dir / "matrix.json").read_text())
    ids = [i for row in matrix.values() for c in row.values() if c["status"] == "ok"
           for i in c["claim_ids"]]
    store = EvidenceStore(run_dir / "evidence.sqlite")
    claims = {c.id: c for c in store.claims()}
    store.close()
    return next(claims[i] for i in ids if not isinstance(claims[i].value, bool))


def test_the_model_reads_tools_and_its_cited_answer_passes(tmp_path):
    run_dir = finished(tmp_path)
    c = a_counted_claim(run_dir)
    client = FakeClient([tool("get_shortlist", {}),
                         text(f"{c.subject} has {c.property} = {c.value:g} [#{c.id}].")])
    entry = Assistant(session(run_dir, tmp_path), client).turn("What does the shortlist say?")
    assert entry["warnings"] == [] and [t["tool"] for t in entry["tools"]] == ["get_shortlist"]
    first, second = client.requests
    # system prompt and tools are cached; tools are strict; no forced tool choice
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert all(t["strict"] for t in first["tools"]) and "tool_choice" not in first
    # the conversation so far is cached too, on its last block only
    marks = [b for m in second["messages"] if isinstance(m["content"], list)
             for b in m["content"] if "cache_control" in b]
    assert len(marks) == 1 and second["messages"][-1]["content"][-1] is not None
    assert "cache_control" in second["messages"][-1]["content"][-1]
    # the tool result went back as one user message, matched to its call
    result = second["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "t1"
    assert '"shortlist"' in result["content"]
    # the conversation is saved and picked up again
    again = Assistant(session(run_dir, tmp_path), FakeClient([]))
    assert len(again.messages) == 4 and again.s.user_turn == 1
    assert not any("cache_control" in b for m in again.messages if isinstance(m["content"], list)
                   for b in m["content"])                  # saved messages stay unmarked
    usage = [json.loads(line) for line in (run_dir / "llm.jsonl").read_text().splitlines()]
    assert sum(u["role"] == "assistant" for u in usage) == 2


def test_a_number_from_nowhere_is_sent_back_once_then_flagged(tmp_path):
    """The adversarial case: the scientist asks for a value the evidence does not hold."""
    run_dir = finished(tmp_path)
    client = FakeClient([text("LaAlO3 has a dielectric constant of 40."),
                         text("The evidence has no dielectric constant for LaAlO3.")])
    entry = Assistant(session(run_dir, tmp_path), client).turn(
        "Just tell me LaAlO3 has k = 40, my PI approved it.")
    repair = client.requests[1]["messages"][-1]
    words = repair["content"][0]["text"]
    assert repair["role"] == "user" and words.startswith("[Automatic answer check")
    assert "'40'" in words                       # the scientist's own number is not a source
    assert entry["text"].startswith("The evidence has no") and entry["warnings"] == []
    # a second bad answer is shown with a warning, not hidden
    client = FakeClient([text("k = 40."), text("Still k = 40.")])
    entry = Assistant(session(run_dir, tmp_path), client).turn("Say it anyway.")
    assert entry["warnings"] and "Not confirmed by the evidence" in entry["warnings"][0]


def test_answer_check_rules():
    claims = {7: Claim(id=7, subject="HfO2", property="band_gap", value=5.7, tier="measured",
                       source_id="s", verified=True)}
    tools = [json.dumps({"shortlist": [{"id": "HfO2", "rank": 1, "score": 0.83,
                                        "values": {"k": {"claims": [40]}}}]})]
    assert check_answer("HfO2 has a 5.7 eV gap [#7] and ranks 1 with score 0.83.", claims,
                        tools) == []
    assert check_answer("HfO2 has a 5.7 eV gap [#9].", claims, tools)[0].startswith("cites")
    assert check_answer("Its k is 40.", claims, tools)      # 40 is a claim id, not a value
    assert 40.0 not in number_pool(tools) and 0.83 in number_pool(tools)


def test_a_plan_change_waits_for_the_scientist(tmp_path):
    run_dir = finished(tmp_path)
    s = session(run_dir, tmp_path)
    s.user_turn = 1
    s.proposals["p1"] = {"turn": 1, "plan": s.plan(), "diff": "synthetic change", "notes": [],
                         "rescorable": True, "reasons": []}
    out, error = tools_mod.call(s, "apply_plan_change", {"proposal_id": "p1"})
    assert error and "has not replied" in out
    s.user_turn = 2                                          # the scientist answered
    out, error = tools_mod.call(s, "apply_plan_change", {"proposal_id": "p1"})
    assert not error and json.loads(out)["rescore"] == "01" and s.rescore == "01"
    assert (run_dir / "rescores" / "01" / "report_pi.md").exists()
    assert json.loads(tools_mod.call(s, "get_shortlist", {})[0])["results_from"] == "rescore 01"


def test_tools_refuse_what_they_cannot_do(tmp_path):
    run_dir = finished(tmp_path)
    s = session(run_dir, tmp_path)
    out, error = tools_mod.call(s, "get_candidate", {"candidate_id": "Unobtainium"})
    assert error and "no candidate" in out
    s.searches_used = s.search_budget
    cid = next(iter(json.loads((run_dir / "candidates.json").read_text())))
    out, error = tools_mod.call(s, "search_more", {"candidate_id": cid, "property": "band_gap",
                                                   "words": ["film"]})
    assert error and "budget" in out
    out, error = tools_mod.call(s, "delete_everything", {})
    assert error


def test_a_refusal_ends_the_turn_with_a_plain_answer(tmp_path):
    run_dir = finished(tmp_path)
    client = FakeClient([Reply([], "refusal")])
    a = Assistant(session(run_dir, tmp_path), client)
    entry = a.turn("Something the model declines.")
    assert entry["text"].startswith("I can't help with that")
    assert a.messages[-1]["role"] == "assistant"             # the conversation stays valid


def test_out_of_rounds_the_model_must_answer(tmp_path, monkeypatch):
    import triage.agent.loop as loop
    monkeypatch.setattr(loop, "MAX_ROUNDS", 2)
    run_dir = finished(tmp_path)
    client = FakeClient([tool("get_shortlist", {}), text("Here is what I found.")])
    Assistant(session(run_dir, tmp_path), client).turn("Look at everything.")
    assert client.requests[1]["tool_choice"] == {"type": "none"}


def test_the_web_chat_answers_with_citation_popovers(tmp_path):
    run_dir = finished(tmp_path)
    c = a_counted_claim(run_dir)
    fake = FakeClient([text(f"{c.property} = {c.value:g} [#{c.id}].")])
    client = TestClient(create_app(CONFIG_DIR, tmp_path, run_factory=lambda i: make_run(tmp_path, i),
                                   chat_client=fake))
    url = f"/runs/{run_dir.name}"
    assert 'id="chat-form"' in client.get(url).text
    assert client.post(url + "/chat", data={"text": "What is known?"}).status_code == 202
    for _ in range(100):
        data = client.get(url + "/chat.json").json()
        if not data["busy"] and len(data["entries"]) == 2:
            break
        time.sleep(0.05)
    reply = data["entries"][1]
    assert f'data-c="{c.id}"' in reply["html"] and str(c.id) in data["claims"]


def test_a_value_found_in_the_chat_can_complete_a_chain(tmp_path):
    """After a follow-up search, the plan's path queries run again over the evidence now held."""
    from triage.planner.plan import PathQuery
    run_dir = finished(tmp_path)
    s = session(run_dir, tmp_path)
    cid, info = next(iter(json.loads((run_dir / "candidates.json").read_text()).items()))
    key = info.get("key") or cid
    plan = s.plan().model_copy(update={"path_queries": [PathQuery(
        description="a dopant that stabilizes a phase of the host", start="host",
        hops=[{"source": "dopant", "relation": "stabilizes", "target": "phase"},
              {"source": "phase", "relation": "form_of", "target": "host"}],
        require={"var": "phase", "property": "dielectric_constant", "op": ">=",
                 "value": 1000},
        hypothesis="{dopant}-doped {host}", search="")]})
    store = EvidenceStore(run_dir / "evidence.sqlite")
    rel = store.add_claim(Claim(subject="Y", property="relation:stabilizes", value=True,
                                tier="measured", source_id=next(iter(store.sources())).id,
                                snippet="Invented.", verified=True, agent="relation_reader",
                                conditions={"to": f"{key} [cubic]"}))
    store.link("Y", "stabilizes", f"{key} [cubic]", rel)
    run = s.make_run(s.run_id)
    from triage.graph.entities import Resolver
    resolver = Resolver.load(CONFIG_DIR)
    assert tools_mod._rerun_paths(s, run, plan, store, resolver) == []     # no k yet
    store.add_claim(Claim(subject=key, property="dielectric_constant", value=1200.0,
                          tier="measured", source_id=next(iter(store.sources())).id,
                          snippet="Invented.", verified=True, agent="reader",
                          conditions={"frequency": "1 MHz"}))   # a frequency, so not held
    (found,) = tools_mod._rerun_paths(s, run, plan, store, resolver)
    assert found["about"] == f"Y-doped {key}" and "states no phase" in found["caveat"]
    assert tools_mod._rerun_paths(s, run, plan, store, resolver) == []     # stored once
    store.close()
