"""Command line: `dispatchvoice demo`, `chat`, `seed`, `inspect`, `serve`, `eval`."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from dispatchvoice.agent.session import DispatchVoiceEngine
from dispatchvoice.data.tms import DEFAULT_DB_PATH

DEMO_SCRIPT = [
    (
        "DRV-101",
        "LD-4821",
        [
            "What's my ETA?",
            "Stuck in traffic near Satara, make it 8:30 PM instead of 7:30",
            "Can you tell the shipper?",
            "yes go ahead",
            "How much detention do I get if they keep me waiting?",
        ],
    ),
    (
        "DRV-101",
        "LD-4821",
        [
            "Hi, checking in again. What's my ETA?",
            "What did we talk about last time?",
            "Actually I'll be there by 8 PM",
        ],
    ),
    (
        "DRV-105",
        "LD-5105",
        [
            "I've been waiting three hours, can you log detention?",
            "no, wait",
            "What do I do if the reefer alarm goes off?",
        ],
    ),
]


async def _demo(args: argparse.Namespace) -> None:
    engine = DispatchVoiceEngine(args.db, args.llm, reset=not args.keep)
    for driver, load, turns in DEMO_SCRIPT:
        s = engine.session(memory_enabled=not args.no_memory, rag_enabled=not args.no_rag)
        r = await s.start_call(driver, load)
        print(f"\n=== Call from {driver} about {load} (memory={not args.no_memory}, rag={not args.no_rag})")
        print(f"AGENT: {r.reply_text}")
        for u in turns:
            await s.on_partial_transcript(u[: max(4, len(u) // 2)])
            r = await s.handle_utterance(u)
            writes = await s.collect_memory_writes(r)
            print(f"DRIVER: {u}")
            print(f"AGENT: {r.reply_text}")
            extra = []
            if r.tool_calls:
                extra.append("tools=" + ", ".join(f"{t.tool_name}:{t.status}" for t in r.tool_calls))
            if writes:
                extra.append("memory=" + ", ".join(f"{w.action}:{w.fact.key}={w.fact.value}" for w in writes))
            if r.rag_hits:
                extra.append(f"cite={r.rag_hits[0].source_section}")
            extra.append(f"{r.latency_breakdown_ms.get('total', 0):.1f}ms")
            print("   [" + " | ".join(extra) + "]")
        ep = await s.end_call()
        print(f"--- call summary: {((ep.summary if ep else None) or '')[:200]}...")
    st = engine.session().get_inspector_state("DRV-101", "LD-4821")
    print("\n=== Memory inspector for DRV-101 / LD-4821")
    for f in st["active_facts"]:
        print(f"  ACTIVE     {f['entity_id']} {f['category']}/{f['key']} = {f['value']}")
    for f in st["superseded_history"]:
        print(f"  {f['status'].upper():10} {f['entity_id']} {f['category']}/{f['key']} = {f['value']}")


async def _chat(args: argparse.Namespace) -> None:
    engine = DispatchVoiceEngine(args.db, args.llm)
    s = engine.session(memory_enabled=not args.no_memory, rag_enabled=not args.no_rag)
    drivers = ", ".join(f"{d.driver_id} ({d.name})" for d in engine.store.list_drivers())
    driver = args.driver or input(f"Driver id [{drivers}]: ").strip() or "DRV-101"
    r = await s.start_call(driver, args.load)
    print(f"AGENT: {r.reply_text}")
    print("(type /barge <heard prefix> to simulate a barge-in, /inspect, /quit)")
    while True:
        try:
            u = input("DRIVER: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            continue
        if u in ("/quit", "/exit"):
            break
        if u == "/inspect":
            print(json.dumps(s.get_inspector_state(), indent=2, default=str)[:4000])
            continue
        if u.startswith("/barge"):
            heard = u[len("/barge") :].strip()
            print(await s.on_barge_in(heard, "", 500))
            continue
        r = await s.handle_utterance(u)
        await s.collect_memory_writes(r)
        print(f"AGENT: {r.reply_text}")
    ep = await s.end_call()
    if ep:
        print(f"Call ended. Summary: {ep.summary}")


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=argparse.SUPPRESS, help="SQLite path (default: ./dispatchvoice.db)")
    common.add_argument("--llm", default=argparse.SUPPRESS, choices=["mock", "local", "auto", "gemini", "groq", "openrouter"])
    common.add_argument("--no-memory", action="store_true", default=argparse.SUPPRESS)
    common.add_argument("--no-rag", action="store_true", default=argparse.SUPPRESS)
    p = argparse.ArgumentParser(prog="dispatchvoice", description="DispatchVoice core engine", parents=[common])
    p.set_defaults(db=str(DEFAULT_DB_PATH), llm="mock", no_memory=False, no_rag=False)
    sub = p.add_subparsers(dest="cmd")
    d = sub.add_parser("demo", help="run a scripted multi-call demo (no keys needed with --llm mock)", parents=[common])
    d.add_argument("--keep", action="store_true", help="don't reset the DB first")
    c = sub.add_parser("chat", help="interactive text chat", parents=[common])
    c.add_argument("--driver")
    c.add_argument("--load")
    sv = sub.add_parser("serve", help="run the browser voice console (FastAPI + WebSocket)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--reload", action="store_true")
    sub.add_parser(
        "eval",
        help="run the simulated-caller benchmark (options: python -m dispatchvoice.eval --help)",
        add_help=False,
    )
    sub.add_parser("seed", help="reset and reseed the database", parents=[common])
    i = sub.add_parser("inspect", help="print memory inspector JSON for a driver", parents=[common])
    i.add_argument("driver")
    i.add_argument("--load")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "eval":
        from dispatchvoice.eval.runner import main as eval_main

        return int(eval_main(argv[1:]) or 0)
    args = p.parse_args(argv)
    cmd = args.cmd or "demo"
    if cmd == "demo":
        if not hasattr(args, "keep"):
            args.keep = False
        asyncio.run(_demo(args))
    elif cmd == "chat":
        asyncio.run(_chat(args))
    elif cmd == "serve":
        try:
            import uvicorn
        except ImportError:
            print("serve needs the web extras: pip install 'dispatchvoice[voice]'", file=sys.stderr)
            return 1
        print(f"DispatchVoice console: http://{args.host}:{args.port}/  (also /ui)")
        uvicorn.run("dispatchvoice.web.server:app", host=args.host, port=args.port, reload=args.reload)
    elif cmd == "seed":
        DispatchVoiceEngine(args.db, "mock", reset=True)
        print(f"Seeded {args.db}")
    elif cmd == "inspect":
        engine = DispatchVoiceEngine(args.db, "mock")
        print(json.dumps(engine.session().get_inspector_state(args.driver, args.load), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
