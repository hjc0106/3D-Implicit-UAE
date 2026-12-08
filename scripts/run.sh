#!/usr/bin/env bash
# Project runner: gate + dispatch loop.
#
# Usage:
#   ./scripts/run.sh gate              # run the acceptance gate only
#   ./scripts/run.sh task T01          # show one task from the ledger
#   ./scripts/run.sh sprint            # print the next actionable tasks
#   ./scripts/run.sh readonly          # verify external repos are untouched
#
# The agents themselves are dispatched by the orchestrating Claude session via
# the Agent tool with subagent_type manager/engineer/researcher. This script is
# the part that must be deterministic: the gate.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/home/hongjiacheng/codes/3DRAE/.venv/bin/python
CODES=${UNI3D_CODES:-/home/hongjiacheng/codes}
export PYTHONPATH="$CODES/3DRAE/src:$CODES/VGGT-Diff:$ROOT/src"

cmd=${1:-gate}

case "$cmd" in
  gate)
    echo "== shape verification =="
    $PY "$ROOT/tests/verify_shapes.py"
    rc=$?
    echo
    echo "== external repos untouched (baseline: scripts/repo_baseline.txt) =="
    BASE="$ROOT/scripts/repo_baseline.txt"
    if [ ! -f "$BASE" ]; then
      echo "no baseline; run: ./scripts/run.sh baseline"
      dirty=0
    else
      dirty=0
      for r in 3DRAE OneWorld VGGT-Diff; do
        now=$(git -C "$CODES/$r" status --porcelain 2>/dev/null | grep -v '__pycache__' | sort)
        before=$(awk -v r="$r" '$1==r {sub(/^[^ ]+ /,""); print}' "$BASE" | sort)
        new=$(comm -13 <(echo "$before") <(echo "$now") | grep -v '^$')
        if [ -n "$new" ]; then
          echo "NEW CHANGES in $r (introduced after baseline):"
          echo "$new" | sed 's/^/    /'
          dirty=1
        else
          echo "ok: $r"
        fi
      done
    fi
    [ $rc -ne 0 ] && echo "GATE FAILED (shapes)" && exit 1
    [ $dirty -ne 0 ] && echo "GATE FAILED (external repo modified)" && exit 1
    echo "GATE PASSED"
    ;;

  baseline)
    # Record the pre-existing dirty state of the external repos so that the gate
    # only fails on changes *this project* introduced. Several repos already had
    # local edits before this work started.
    : > "$ROOT/scripts/repo_baseline.txt"
    for r in 3DRAE OneWorld VGGT-Diff; do
      git -C "$CODES/$r" status --porcelain 2>/dev/null | grep -v '__pycache__' \
        | sed "s/^/$r /" >> "$ROOT/scripts/repo_baseline.txt"
    done
    echo "baseline written: $(wc -l < "$ROOT/scripts/repo_baseline.txt") entries"
    ;;

  readonly)
    for r in 3DRAE OneWorld VGGT-Diff; do
      echo "-- $r --"
      git -C "$CODES/$r" status --porcelain 2>/dev/null | grep -v '__pycache__' || echo "  clean"
    done
    ;;

  task)
    id=${2:?usage: run.sh task <ID>}
    $PY - "$ROOT/tasks/ledger.json" "$id" <<'PY'
import json, sys
led = json.load(open(sys.argv[1]))
tid = sys.argv[2]
for t in led["tasks"]:
    if t["id"] == tid:
        for k, v in t.items():
            print(f"{k:12} {v}")
        break
else:
    print(f"no task {tid}")
PY
    ;;

  sprint)
    $PY - "$ROOT/tasks/ledger.json" <<'PY'
import json, sys
led = json.load(open(sys.argv[1]))
print("=== milestones ===")
for m in led["milestones"]:
    print(f"  {m['id']}  [{m['status']:11}] {m['title']}")
print("\n=== actionable ===")
n = 0
for t in led["tasks"]:
    if t["status"] in ("todo", "in_progress"):
        print(f"  {t['id']}  {t['owner']:10} {t['title']}")
        n += 1
if not n:
    print("  (none)")
PY
    ;;

  *)
    echo "unknown command: $cmd" >&2
    echo "commands: gate | baseline | readonly | task <ID> | sprint" >&2
    exit 2
    ;;
esac
