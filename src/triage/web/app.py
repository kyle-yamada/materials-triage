"""Local web UI: new request -> plan review -> live progress -> reports."""
import asyncio
import contextlib
import json
import threading
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from markdown_it import MarkdownIt

from .. import config as config_mod
from ..orchestrator.run import Run
from ..orchestrator.workspace import RUN_ID
from . import evidence

TERMINAL = ("done", "failed", "declined", "stopped")
# Raw HTML stays off: report text includes strings from papers and models.
_markdown = MarkdownIt("commonmark", {"html": False}).enable("table")


def _num(v) -> str:
    """A matrix value for reading: 4 significant figures, whole numbers without .0, yes/no."""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return f"{v:.4g}" if v != int(v) or abs(v) >= 1e6 else str(int(v))
    return str(v)


def _report_html(text: str, run_dir: Path, extra_ids: set[int] = frozenset()) -> tuple[str, str]:
    """(report HTML with citation superscripts, JSON of the cited claims for the popovers)."""
    marked = evidence.mark_citations(text)
    claims = evidence.claims_for(run_dir, evidence.cited_ids(marked) | set(extra_ids))
    html = evidence.render_citations(_markdown.render(marked), set(claims))
    return html, evidence.script_json(claims)


def _when(run_id: str) -> str:
    """'Dec 2, 11:49' from a run id that starts YYYYMMDD-HHMMSS."""
    import datetime
    try:
        t = datetime.datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S")
    except ValueError:
        return ""
    return f"{t:%b} {t.day}, {t:%H:%M}"


def create_app(config_dir: Path | str, runs_dir: Path | str, run_factory=None,
               chat_client=None) -> FastAPI:
    busy: set[str] = set()

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        # Shutting down: runs this server started cannot go on without it. Record them as
        # stopped, so they do not show as running for ever.
        for run_id in list(busy):
            try:
                run = make_run(run_id)
                run.request_stop()
                run.write_stopped_summary("The server was shut down before this run finished.")
                run.status("stopped", "the server was shut down")
            except Exception:
                pass

    app = FastAPI(title="Materials Triage", lifespan=lifespan)
    app.state.busy = busy                # runs this server is executing
    app.state.closing = threading.Event()  # set on Ctrl+C: live-progress streams end themselves
    views = Jinja2Templates(directory=Path(__file__).parent / "templates")
    views.env.filters["num"] = _num
    views.env.filters["when"] = _when
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def make_run(run_id: str | None = None) -> Run:
        if run_factory:
            return run_factory(run_id)
        return Run(config_mod.load(config_dir), runs_dir, run_id)

    def existing(run_id: str) -> Path:
        if not RUN_ID.match(run_id) or not (runs_dir / run_id / "status.json").exists():
            raise HTTPException(404, "no such run")
        return runs_dir / run_id

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Blocks other sites from driving the local app (CSRF and DNS rebinding).
        host = urlsplit("//" + request.headers.get("host", "")).hostname
        origin = request.headers.get("origin")
        if host not in ("127.0.0.1", "localhost", "testserver") or (
                request.method == "POST" and origin
                and urlsplit(origin).netloc != request.headers.get("host")):
            return HTMLResponse("forbidden", status_code=403)
        return await call_next(request)

    def recent(limit: int = 60) -> list[dict]:
        """Runs for the sidebar, newest first."""
        runs = []
        for d in sorted(runs_dir.iterdir(), reverse=True):
            if len(runs) >= limit:
                break
            if (d / "request.json").exists() and (d / "status.json").exists():
                try:
                    runs.append({"id": d.name,
                                 "request": json.loads((d / "request.json").read_text())["request"],
                                 "state": json.loads((d / "status.json").read_text())["state"]})
                except (ValueError, KeyError):
                    continue                     # a run being written right now
        return runs

    def page(request, name, **ctx):
        ctx.setdefault("run_id", None)
        return views.TemplateResponse(request, name, {"runs": recent(), **ctx})

    @app.get("/")
    def home(request: Request):
        return page(request, "home.html")

    @app.post("/runs")
    def new_run(request: Request, text: str = Form(..., min_length=5, max_length=4000)):
        run = None
        try:
            run = make_run()
            run.prepare(text)
        except Exception as e:
            if run is not None:
                run.status("failed", f"{type(e).__name__}: {e}")
            return page(request, "error.html", message=f"{type(e).__name__}: {e}",
                        request_text=text, run_id=run.ws.id if run is not None else None)
        return RedirectResponse(f"/runs/{run.ws.id}", status_code=303)

    @app.get("/runs/{run_id}")
    def show(request: Request, run_id: str, tab: str = "pi"):
        d = existing(run_id)
        status = json.loads((d / "status.json").read_text())
        request_text = json.loads((d / "request.json").read_text())["request"]
        ctx = dict(run_id=run_id, status=status, request_text=request_text, tab=tab)
        if status["state"] == "awaiting_review":
            r = make_run(run_id)
            return page(request, "review.html", plan=r.load_plan(),
                        max_candidates=r.config.site.budgets.max_candidates, **ctx)
        if status["state"] in ("done", "declined", "stopped"):
            matrix, ranking = None, []
            if (d / "matrix.json").exists():
                matrix = json.loads((d / "matrix.json").read_text())
                ranking = json.loads((d / "ranking.json").read_text())
            report = d / ("report_audit.md" if tab == "audit" else "report_pi.md")
            rescores = sorted(p.name for p in (d / "rescores").iterdir()) \
                if (d / "rescores").exists() else []
            in_matrix = {i for row in (matrix or {}).values() for c in row.values()
                         for i in c.get("claim_ids", [])} if tab == "matrix" else set()
            html, claims = _report_html(report.read_text(), d, in_matrix)
            has_graph = (d / "evidence.sqlite").exists()
            return page(request, "report.html", report=html, claims_json=claims,
                        matrix=matrix, ranking=ranking, rescores=rescores, has_graph=has_graph,
                        **ctx)
        return page(request, "progress.html", stopping=(d / Run.STOP_FILE).exists(), **ctx)

    @app.post("/runs/{run_id}/confirm")
    async def confirm(request: Request, run_id: str):
        d = existing(run_id)
        form = await request.form()
        with lock:
            state = json.loads((d / "status.json").read_text())["state"]
            if state != "awaiting_review" or run_id in busy:
                raise HTTPException(409, "this run is not awaiting review")
            run = make_run(run_id)
            plan = run.load_plan()
            criteria = []
            for i, c in enumerate(plan.criteria):
                if c.kind == "soft" and f"weight_{i}" in form:
                    try:
                        weight = float(form[f"weight_{i}"])
                    except ValueError:
                        raise HTTPException(422, "weights must be numbers")
                    if not 0 <= weight <= 100:
                        raise HTTPException(422, "weights must be between 0 and 100")
                    c = c.model_copy(update={"weight": weight})
                criteria.append(c)
            top_n = plan.top_n
            if "top_n" in form:
                most = make_run(run_id).config.site.budgets.max_candidates
                try:
                    top_n = int(form["top_n"])
                except ValueError:
                    raise HTTPException(422, "the number of candidates must be a whole number")
                if not 1 <= top_n <= most:
                    raise HTTPException(422, f"the number of candidates must be between 1 and {most}")
            if plan.candidate_mode != "given" and not any(
                    c.kind == "soft" and c.weight for c in criteria):
                raise HTTPException(422, "at least one weight must be above zero")
            run.save_plan(plan.model_copy(update={"criteria": criteria, "top_n": top_n}))
            run.status("queued")
            busy.add(run_id)

        def work():
            try:
                run.execute()
            except Exception:
                pass                       # execute() records the failure in the run status
            finally:
                busy.discard(run_id)

        threading.Thread(target=work, daemon=True).start()
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.post("/runs/{run_id}/stop")
    def stop(run_id: str):
        d = existing(run_id)
        with lock:
            state = json.loads((d / "status.json").read_text())["state"]
            if state in TERMINAL or state == "awaiting_review":
                raise HTTPException(409, "this run is not running")
            run = make_run(run_id)
            run.request_stop()
            if run_id not in busy:
                # Not running in this server (it was shut down or killed): nothing will pick up
                # the request, so record the stop now.
                run.write_stopped_summary("This run was interrupted before it finished.")
                run.status("stopped", "stopped by the user")
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.post("/runs/{run_id}/edit")
    def edit(request: Request, run_id: str,
             instruction: str = Form(..., min_length=3, max_length=1000), apply: str = Form("")):
        from ..orchestrator.rescore import edit_run
        d = existing(run_id)
        status = json.loads((d / "status.json").read_text())
        if status["state"] not in ("awaiting_review", "done") or run_id in busy:
            raise HTTPException(409, "the plan can be edited before the run or after it, not during")
        try:
            result, message = edit_run(make_run(run_id), instruction, bool(apply))
        except Exception as e:
            return page(request, "error.html", message=f"{type(e).__name__}: {e}")
        if apply and message.startswith("rescored"):
            n = sorted((d / "rescores").iterdir())[-1].name
            return RedirectResponse(f"/runs/{run_id}/rescores/{n}", status_code=303)
        if apply and status["state"] == "awaiting_review":
            return RedirectResponse(f"/runs/{run_id}", status_code=303)
        request_text = json.loads((d / "request.json").read_text())["request"]
        return page(request, "edit.html", run_id=run_id, status=status, result=result,
                    instruction=instruction, request_text=request_text)

    @app.get("/runs/{run_id}/rescores/{n}")
    def show_rescore(request: Request, run_id: str, n: str):
        d = existing(run_id)
        if not n.isdigit() or not (d / "rescores" / n / "report_pi.md").exists():
            raise HTTPException(404, "no such rescore")
        status = json.loads((d / "status.json").read_text())
        request_text = json.loads((d / "request.json").read_text())["request"]
        html, claims = _report_html((d / "rescores" / n / "report_pi.md").read_text(), d)
        return page(request, "report.html", run_id=run_id, status=status, tab="pi",
                    claims_json=claims,
                    request_text=request_text, matrix=None, ranking=[], rescores=[],
                    report=html)

    # ---- the chat assistant (agent/): Claude with tools over a finished run ----------------
    @app.post("/runs/{run_id}/chat")
    def chat(run_id: str, text: str = Form(..., min_length=1, max_length=4000)):
        from ..agent.loop import Assistant, assistant_for
        d = existing(run_id)
        if json.loads((d / "status.json").read_text())["state"] != "done":
            raise HTTPException(409, "the assistant answers about finished runs")
        turn_lock = Assistant.lock_for(run_id)
        if not turn_lock.acquire(blocking=False):
            raise HTTPException(409, "the assistant is still answering the last message")

        def work():
            try:
                run = make_run(run_id)
                assistant_for(d, run.config, make_run, chat_client).turn(text.strip())
            except Exception as e:          # e.g. no API key: say so in the chat
                path = d / "chat.json"
                data = json.loads(path.read_text()) if path.exists() else \
                    {"messages": [], "log": [], "state": {}}
                data["log"] += [{"role": "user", "text": text.strip()},
                                {"role": "assistant", "text": "The assistant is unavailable.",
                                 "warnings": [f"{type(e).__name__}: {str(e)[:300]}"], "tools": []}]
                data["busy"] = False
                path.write_text(json.dumps(data, default=str))
            finally:
                turn_lock.release()

        threading.Thread(target=work, daemon=True).start()
        return JSONResponse({"ok": True}, status_code=202)

    @app.get("/runs/{run_id}/chat.json")
    def chat_log(run_id: str):
        from ..agent.loop import Assistant
        d = existing(run_id)
        path = d / "chat.json"
        data = json.loads(path.read_text()) if path.exists() else {"log": [], "busy": False}
        entries, claims = [], {}
        for e in data["log"]:
            if e["role"] == "user":
                entries.append({"role": "user", "text": e["text"]})
                continue
            marked = evidence.mark_citations(e["text"])
            found = evidence.claims_for(d, evidence.cited_ids(marked))
            claims.update(found)
            entries.append({"role": "assistant",
                            "html": evidence.render_citations(_markdown.render(marked), set(found)),
                            "warnings": e.get("warnings", []),
                            "tools": [t["tool"] for t in e.get("tools", [])],
                            "rescore": e.get("rescore")})
        busy = data.get("busy", False) or Assistant.lock_for(run_id).locked()
        return {"entries": entries, "claims": claims, "busy": busy}

    @app.get("/runs/{run_id}/graph.json")
    def graph(run_id: str):
        """The run's evidence graph and every claim in it, for the graph view."""
        d = existing(run_id)
        state = json.loads((d / "status.json").read_text())["state"]
        if state not in ("done", "stopped"):
            raise HTTPException(409, "the graph is shown once the run has finished")
        return JSONResponse({**evidence.graph_data(d), "claims": evidence.claims_for(d)})

    @app.get("/runs/{run_id}/events")
    async def events(run_id: str):
        d = existing(run_id)

        async def stream():
            sent = 0
            while True:
                path = d / "events.jsonl"
                lines = path.read_text().splitlines() if path.exists() else []
                for line in lines[sent:]:
                    yield f"data: {line}\n\n"
                sent = len(lines)
                if json.loads((d / "status.json").read_text())["state"] in TERMINAL:
                    yield "event: end\ndata: {}\n\n"
                    return
                for _ in range(4):
                    if app.state.closing.is_set():
                        return             # the server is shutting down: let it go quickly
                    await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app
