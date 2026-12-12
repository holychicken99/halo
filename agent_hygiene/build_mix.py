"""Mix clean teacher episodes with teacher rescues of the student's stalls into a per-turn SFT set.

Every output row ends at one teacher assistant turn, with the real history before it as context, for Halo's
train_on_last_assistant_only: only that turn is trained, so the student's own (often wasteful) prefix turns in a
rescue are context and never targets. Clean episodes are expanded the same way, so one switch covers both.

A rescue is kept when the whole episode is clean and its teacher turns pass select_sft's rules; at most
--rescues-per-task distinct rescues per task.

Usage: python build_mix.py OUT.jsonl --clean SFT.jsonl --rescues ROLLOUTS.jsonl [...] [--rescues-per-task 2]
"""

import argparse
import json
from collections import defaultdict

from select_sft import usable, row


def per_turn(messages, start):
    """One row per assistant turn at index >= start, each truncated right after that turn."""
    return [messages[: i + 1] for i, m in enumerate(messages) if i >= start and m["role"] == "assistant"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--clean", required=True)
    ap.add_argument("--rescues", nargs="+", default=[])
    ap.add_argument("--rescues-per-task", type=int, default=2)
    a = ap.parse_args()
    out, n_clean, n_resc = [], 0, 0
    for line in open(a.clean):
        r = json.loads(line)
        for msgs in per_turn(r["messages"], 2):
            out.append({"task_id": r["task_id"], "messages": msgs, "tools": r["tools"]})
            n_clean += 1
    by_task = defaultdict(list)
    for path in a.rescues:
        for line in open(path):
            r = json.loads(line)
            # judge the teacher's turns only: the prefix is the student's, already scored for file effects
            if r.get("clean") and usable({**r, "messages": r["messages"][r["prefix_len"]:]}):
                by_task[r["task_id"]].append(r)
    tasks = 0
    for task_id, eps in by_task.items():
        eps.sort(key=lambda r: (r["n_tool_calls"], r["completion_tokens"]))
        seen = set()
        for r in eps:
            key = tuple(c["function"]["name"] + c["function"]["arguments"] for m in r["messages"] for c in m.get("tool_calls", []))
            if key in seen or len(seen) >= a.rescues_per_task:
                continue
            seen.add(key)
            prefix_len = r["prefix_len"]
            msgs = row(r)["messages"]
            # restore the student's prefix verbatim (row() normalises assistant turns); only the suffix is trained
            msgs = r["messages"][:prefix_len] + msgs[prefix_len:]
            for m in per_turn(msgs, prefix_len):
                out.append({"task_id": task_id, "messages": m, "tools": r["tools"]})  # same fields as clean rows: the loader infers one schema
                n_resc += 1
        tasks += bool(seen)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"{len(out)} rows: {n_clean} clean turns, {n_resc} rescue turns ({n_resc / max(1, len(out)):.0%}) over {tasks} rescue tasks")


if __name__ == "__main__":
    main()
