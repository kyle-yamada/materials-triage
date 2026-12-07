import argparse
import sys
from pathlib import Path

from . import config as config_mod
from .env import load_dotenv
from .orchestrator.run import Run, replay


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="triage")
    ap.add_argument("--config", default="config")
    ap.add_argument("--runs", default="runs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="plan a request, confirm, then run it")
    p.add_argument("request")
    p.add_argument("--yes", action="store_true", help="accept the plan without asking")
    p = sub.add_parser("replay", help="re-run from cache and compare rankings")
    p.add_argument("run_id")
    p = sub.add_parser("serve", help="start the web UI on localhost")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("eval", help="run queries from evals/query_set.yaml (needs live API keys)")
    p.add_argument("names", nargs="*", help="query ids; default is the whole set")
    p.add_argument("--shared-cache", metavar="DIR",
                   help="reuse model responses across eval runs (a rerun pays only for changed requests)")
    p.add_argument("--ignore-quota", action="store_true",
                   help="run all chosen queries even if the worst case exceeds today's quota")
    sub.add_parser("quota", help="show model requests counted today")
    p = sub.add_parser("edit", help="edit a run's plan in plain language (shown as a diff)")
    p.add_argument("run_id")
    p.add_argument("instruction")
    p.add_argument("--apply", action="store_true",
                   help="apply it: replace a plan awaiting review, or rescore a finished run")
    p = sub.add_parser("chat", help="talk with the assistant about a finished run")
    p.add_argument("run_id")
    a = ap.parse_args(argv)
    load_dotenv()

    if a.cmd == "serve":
        import uvicorn
        from .web.app import create_app
        app = create_app(a.config, a.runs)
        # Open live-progress pages hold a connection. On Ctrl+C they are told to finish, and
        # anything still open after 2 s is closed anyway, so one Ctrl+C always shuts down.
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port,
                                               timeout_graceful_shutdown=2))
        handle_exit = server.handle_exit

        def on_exit(sig, frame):
            app.state.closing.set()
            handle_exit(sig, frame)

        server.handle_exit = on_exit
        server.run()
        return 0
    if a.cmd == "replay":
        same, run = replay(Path(a.runs) / a.run_id, Path(a.config))
        print(f"replay {run.ws.id}: ranking {'identical' if same else 'DIFFERS'}")
        return 0 if same else 1
    if a.cmd == "quota":
        from .llm.quota import Ledger
        cfg = config_mod.load(a.config)
        ledger = Ledger(cfg.site.daily_request_limits)
        for model in sorted({s.model for s in cfg.site.llm.values()}):
            left = ledger.remaining(model)
            print(f"{model}: {ledger.used(model)} requests counted today, "
                  + ("no limit configured" if left is None else f"{left} left"))
        return 0
    if a.cmd == "edit":
        from .orchestrator.rescore import edit_run
        run = Run(config_mod.load(a.config), a.runs, a.run_id)
        result, message = edit_run(run, a.instruction, a.apply)
        print(result.diff)
        for n in result.notes:
            print(f"- {n}")
        if result.reasons:
            print("A new run is needed: " + "; ".join(result.reasons))
        print(message)
        return 0
    if a.cmd == "chat":
        from .agent.loop import assistant_for
        config = config_mod.load(a.config)
        run = Run(config, a.runs, a.run_id)
        if run.ws.read_json("status.json")["state"] != "done":
            print("The assistant answers about finished runs.")
            return 1
        bot = assistant_for(run.ws.dir, config, lambda i: Run(config, a.runs, i))
        print(f"Chat about run {a.run_id}. An empty line ends it.")
        while True:
            try:
                text = input("\nyou> ").strip()
            except EOFError:
                break
            if not text:
                break
            entry = bot.turn(text)
            print("\n" + entry["text"])
            for w in entry["warnings"]:
                print(f"[!] {w}")
            if entry["tools"]:
                print("(looked up: " + ", ".join(t["tool"] for t in entry["tools"]) + ")")
        return 0
    if a.cmd == "eval":
        from .evaluation import run_evals
        return run_evals(a.config, a.runs, a.names, ignore_quota=a.ignore_quota,
                         shared_cache=a.shared_cache)

    run = Run(config_mod.load(a.config), a.runs)
    if run.prepare(a.request) is None:
        print(run.ws.path("report_pi.md").read_text())
        return 0
    print(run.ws.path("plan.yaml").read_text())
    if not a.yes and input("Run this plan? [y/N] ").strip().lower() != "y":
        print(f"Not run. Plan saved in {run.ws.dir}")
        return 0
    run.execute()
    print(run.ws.path("report_pi.md").read_text())
    print(f"Run folder: {run.ws.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
