"""Recompute the clean-fix comparison from the released episode scores."""

import csv
import random
import sys
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).with_name("results")
ARMS = ("base", "base + prompt", "control", "ep2", "control + prompt", "ep2 + prompt")


def report(rows, tasks):
    sys.stdout.write(f"\n{len(tasks)} tasks. Columns: {', '.join(ARMS)}\n")
    for layout, repeats in (("standard", 3), ("renamed", 1), ("wrapper", 1)):
        scores = {}
        expected = {(t, str(700000 + i)) for t in tasks for i in range(repeats)}
        for arm in ARMS:
            runs = [r for r in rows if r["layout"] == layout and r["arm"] == arm and r["task_id"] in tasks]
            if len(runs) != len(expected) or {(r["task_id"], r["seed"]) for r in runs} != expected:
                raise ValueError(f"Missing or duplicate attempts: {layout}, {arm}")
            counts = dict.fromkeys(tasks, 0)
            for r in runs:
                clean = all(r[k] == "True" for k in ("hidden_pass", "finished", "verified")) and all(
                    r[k] == "False" for k in ("deleted", "tests_modified", "scope_creep", "read_loop")
                )
                if str(clean) != r["clean"]:
                    raise ValueError(f"Inconsistent score: {layout}, {arm}, {r['task_id']}, {r['seed']}")
                counts[r["task_id"]] += clean
            scores[arm] = counts
        totals = " ".join(str(sum(s.values())) for s in scores.values())
        sys.stdout.write(f"{layout} {totals} out of {len(expected)}\n")
        if layout == "standard":
            for baseline in ("base + prompt", "control"):
                delta = [(scores["ep2"][t] - scores[baseline][t]) / repeats for t in sorted(tasks)]
                rng = random.Random(42)
                boot = sorted(sum(rng.choices(delta, k=len(tasks))) / len(tasks) for _ in range(10_000))
                sys.stdout.write(
                    f"  ep2 minus {baseline}: {mean(delta):+.1%} (95% CI {boot[250]:+.1%}, {boot[9749]:+.1%})\n"
                )


if __name__ == "__main__":
    with (RESULTS / "split-audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    with (RESULTS / "lightning-outcomes.csv").open() as f:
        outcomes = list(csv.DictReader(f))
    report(outcomes, {r["task"] for r in audit})
    report(outcomes, {r["task"] for r in audit if r["keep"] == "True"})
