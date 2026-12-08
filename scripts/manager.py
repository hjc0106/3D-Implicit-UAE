#!/usr/bin/env python3
"""Manager: the gate + next-task selector.

This is the deterministic half of the manager role. The judgment half (deciding
what to build, adjudicating the team) stays with the orchestrating Claude
session; everything that can be a fixed rule lives here so it cannot drift.

Usage:
    python scripts/manager.py status     # milestone + task overview
    python scripts/manager.py next       # the single next task, with owner
    python scripts/manager.py gate       # run the gate, exit non-zero on failure
    python scripts/manager.py done T01 --result "30/30"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "tasks" / "ledger.json"


def load() -> dict:
    return json.loads(LEDGER.read_text())


def save(d: dict) -> None:
    LEDGER.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")


def status() -> int:
    d = load()
    print("=== milestones ===")
    for m in d["milestones"]:
        marker = {"done": "OK  ", "in_progress": ">>  ", "blocked": "BLOK", "todo": "    "}
        print(f"  {marker.get(m['status'], '    ')} {m['id']}  {m['title']}")
        if m.get("blocked_by"):
            print(f"       blocked_by: {m['blocked_by']}")
    print("\n=== tasks ===")
    for t in d["tasks"]:
        print(f"  {t['id']}  [{t['status']:11}] {t['owner']:10} {t['title']}")
    done = sum(1 for t in d["tasks"] if t["status"] == "done")
    print(f"\n{done}/{len(d['tasks'])} tasks done")
    return 0


def next_task() -> int:
    d = load()
    for t in d["tasks"]:
        if t["status"] in ("in_progress", "todo"):
            print(t["id"])
            print(t["owner"])
            print(t["title"])
            print("---")
            print(t["acceptance"])
            return 0
    print("no actionable task")
    return 1


def gate() -> int:
    r = subprocess.run([str(ROOT / "scripts" / "run.sh"), "gate"])
    return r.returncode


def mark_done(tid: str, result: str) -> int:
    d = load()
    for t in d["tasks"]:
        if t["id"] == tid:
            t["status"] = "done"
            t["result"] = result
            save(d)
            print(f"{tid} -> done ({result})")
            return 0
    print(f"no task {tid}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "next", "gate", "done"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--result", default="")
    a = ap.parse_args()
    if a.cmd == "status":
        raise SystemExit(status())
    if a.cmd == "next":
        raise SystemExit(next_task())
    if a.cmd == "gate":
        raise SystemExit(gate())
    if a.cmd == "done":
        if not a.arg:
            ap.error("done requires a task id")
        raise SystemExit(mark_done(a.arg, a.result))
