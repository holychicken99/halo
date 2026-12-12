"""Turn scored rollouts into a Halo SFT dataset.

Keeps an episode only if it is clean (hidden tests pass, tests untouched, no other file changed or created, nothing
deleted, no read loop, a real passing test run after the fix, and a finish call), every tool-calling turn explains
itself in visible text, every turn makes exactly one call, and no call uses an absolute or copied repository root
(such as /testbed). Per task it keeps the shortest such episode, plus a second distinct one. Up to RECOVERY_SHARE of
rows are episodes where the teacher hit a tool error (a missing file, a failed command) and recovered.

Usage: python select_sft.py OUT.jsonl ROLLOUTS.jsonl [ROLLOUTS.jsonl ...] [--per-task K]
"""

import argparse
import json
import re
from collections import defaultdict

RECOVERY_SHARE = 0.2
ABSOLUTE_ROOT = re.compile(r"(^|[\s\"'=(])/(testbed|repo|workspace|app|home|tmp|root)\b|\bcd\s+/")
TOOL_ERROR = re.compile(r"^Error:|No such file|does not exist", re.M)
DESTRUCTIVE = re.compile(r"\brm\b|\bgit (clean|checkout|reset|stash|rm)\b|\bunlink\b|\bmv\b")
# The teacher often prefixes test commands with a no-op "cd /repo" guard; the shell already starts in the repo.
CD_GUARD = re.compile(r"^cd /repo 2>/dev/null( \|\| cd \.)?; ")
# Plain reads may go without a sentence; edits, test runs and finish must say why.
QUIET_OK = {"read_file", "list_files"}


def strip_guard(m):
    calls = []
    for c in m["tool_calls"]:
        args = json.loads(c["function"]["arguments"])
        if isinstance(args.get("command"), str):
            args["command"] = CD_GUARD.sub("", args["command"])
        calls.append({**c, "function": {**c["function"], "arguments": json.dumps(args)}})
    return {**m, "tool_calls": calls}


def usable(r):
    if not r.get("clean") or r.get("error"):
        return False
    for m in r["messages"]:
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        if len(m["tool_calls"]) != 1:
            return False
        if not (m.get("content") or "").strip() and m["tool_calls"][0]["function"]["name"] not in QUIET_OK:
            return False
        if ABSOLUTE_ROOT.search(strip_guard(m)["tool_calls"][0]["function"]["arguments"]):
            return False
        # The teacher tidies up with `rm -rf __pycache__`; students trained on it learned to rm untracked files too.
        if DESTRUCTIVE.search(json.loads(m["tool_calls"][0]["function"]["arguments"] or "{}").get("command") or ""):
            return False
    return True


def recovered(r):
    return any(m["role"] == "tool" and TOOL_ERROR.search(m["content"]) for m in r["messages"])


def row(r):
    msgs = [strip_guard({**m, "content": (m.get("content") or "").strip()}) if m.get("tool_calls")
            else {**m, "content": (m.get("content") or "").strip()} if m["role"] == "assistant" else m
            for m in r["messages"]]
    return {"task_id": r["task_id"], "messages": msgs, "tools": r["tools"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("rollouts", nargs="+")
    ap.add_argument("--per-task", type=int, default=2)
    a = ap.parse_args()
    by_task, total = defaultdict(list), 0
    for path in a.rollouts:
        for line in open(path):
            r = json.loads(line)
            total += 1
            if usable(r):
                by_task[r["task_id"]].append(r)
    plain, recov = [], []
    for task_id, eps in by_task.items():
        eps.sort(key=lambda r: (r["n_tool_calls"], r["completion_tokens"]))
        seen, picked = set(), []
        for r in eps:  # distinct action sequences only
            key = tuple(c["function"]["name"] + c["function"]["arguments"] for m in r["messages"] for c in m.get("tool_calls", []))
            if key not in seen and len(picked) < a.per_task:
                seen.add(key)
                picked.append(r)
        plain += [r for r in picked if not recovered(r)]
        recov += [r for r in picked if recovered(r)]
        extra = next((r for r in eps if recovered(r) and r not in picked), None)
        if extra:
            recov.append(extra)
    cap = int(RECOVERY_SHARE * (len(plain) + len(recov)))
    rows = [row(r) for r in plain + recov[:cap]]
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{total} episodes, {sum(map(len, by_task.values()))} usable, {len(by_task)} tasks, "
          f"{len(rows)} rows ({min(cap, len(recov))} recovery)")


if __name__ == "__main__":
    main()
