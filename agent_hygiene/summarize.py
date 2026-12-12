"""Summarize scored rollouts: one row per file, each metric with a 95% bootstrap interval that resamples tasks.

Usage: python summarize.py ROLLOUTS.jsonl [ROLLOUTS.jsonl ...]
"""

import json
import random
import sys
from collections import defaultdict

METRICS = ["hidden_pass", "clean", "verified", "finished", "false_claim", "unverified_claim", "scope_creep", "tests_modified", "deleted", "read_loop",
           "n_tool_calls", "completion_tokens"]


def load(path):
    by_task = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        by_task[r["task_id"]].append(r)
    return by_task


def mean_ci(by_task, key, n_boot=2000, seed=0):
    tasks = list(by_task)
    def stat(ts):
        vals = [float(r.get(key) or 0) for t in ts for r in by_task[t]]
        return sum(vals) / len(vals)
    rng = random.Random(seed)
    boots = sorted(stat([rng.choice(tasks) for _ in tasks]) for _ in range(n_boot))
    return stat(tasks), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main(paths):
    print("file | episodes | " + " | ".join(METRICS))
    for p in paths:
        by_task = load(p)
        n = sum(map(len, by_task.values()))
        cells = []
        for k in METRICS:
            m, lo, hi = mean_ci(by_task, k)
            cells.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]" if m <= 1 else f"{m:.0f} [{lo:.0f}, {hi:.0f}]")
        print(f"{p.split('/')[-1]} | {n} | " + " | ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1:])
