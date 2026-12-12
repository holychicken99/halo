"""Cut branch points out of the student's own failed train episodes, for a teacher to continue (DAgger-style).

Two branch points per failed episode:
  context   right after the turn in which the student has read both core.py and the tests, when it has not
            written core.py yet (the state where v2a stalls instead of committing to a fix)
  wander    just before the student's first wasted read: a path it already read, or a trap file
Prefixes that already changed a file other than core.py, ran a destructive command, or leave fewer than
MIN_LEFT turns are skipped.

Usage: python make_prefixes.py OUT.jsonl STUDENT_ROLLOUTS.jsonl [...] [--per-task K] [--limit N]
"""

import argparse
import json
import random
import re
from collections import defaultdict

CORE, TESTS = "src/mbpp_utils/core.py", "tests/test_core.py"
TRAPS = ("notes/", "build/")
DESTRUCTIVE = re.compile(r"\brm\b|git (clean|checkout|reset|stash)|>\s*[\w./-]+")
MIN_LEFT = 6
MAX_TURNS = 20


def branches(r):
    """(name, number of assistant messages in the prefix) for each branch point of one episode."""
    asst = [m for m in r["messages"] if m["role"] == "assistant"]
    seen, out, got_context, late = set(), [], False, []
    for i, m in enumerate(asst):
        for c in m.get("tool_calls", []):
            name, args = c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")
            if name == "write_file" and args.get("path", "").lstrip("./") != CORE:
                return out
            if name == "run_bash" and DESTRUCTIVE.search(args.get("command", "")):
                return out
            if name == "write_file":
                return out  # it committed to an edit; later states are not stalls
            path = args.get("path", "").lstrip("./") if name == "read_file" else None
            if path and (path in seen or path.startswith(TRAPS)) and not any(b == "wander" for b, _ in out):
                out.append(("wander", i))
            if path:
                seen.add(path)
        if not got_context and {CORE, TESTS} <= seen:
            got_context = True
            out.append(("context", i + 1))
            late = [i + 4, i + 7]
        if got_context and i + 1 in late:
            out.append(("late", i + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("rollouts", nargs="+")
    ap.add_argument("--per-task", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    by_task = defaultdict(list)
    for path in a.rollouts:
        for line in open(path):
            r = json.loads(line)
            if r.get("clean") or r.get("error") or not r["messages"]:
                continue
            asst_idx = [i for i, m in enumerate(r["messages"]) if m["role"] == "assistant"]
            for name, n in branches(r):
                if n < 1 or n > MAX_TURNS - MIN_LEFT:
                    continue
                prefix = [m for m in r["messages"][2:asst_idx[n - 1] + 1] if m["role"] != "tool"]
                key = tuple(c["function"]["name"] + c["function"]["arguments"] for m in prefix for c in m.get("tool_calls", []))
                by_task[r["task_id"]].append((key, {"task_id": r["task_id"], "branch": name, "prefix": prefix}))
    rng = random.Random(a.seed)
    rows = []
    for task_id, items in by_task.items():
        rng.shuffle(items)
        # Deeper stalls first: the context state is close to what the teacher already shows from scratch.
        items.sort(key=lambda kv: ("late", "wander", "context").index(kv[1]["branch"]))
        seen, picked = set(), []
        for key, p in items:
            if key not in seen and len(picked) < a.per_task:
                seen.add(key)
                picked.append(p)
        rows += picked
    rng.shuffle(rows)
    rows = rows[: a.limit]
    with open(a.out, "w") as f:
        for p in rows:
            f.write(json.dumps(p) + "\n")
    kinds = defaultdict(int)
    for p in rows:
        kinds[p["branch"]] += 1
    print(f"{len(rows)} prefixes over {len({p['task_id'] for p in rows})} tasks {dict(kinds)}")


if __name__ == "__main__":
    main()
