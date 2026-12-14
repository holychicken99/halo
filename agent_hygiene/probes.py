"""Matched Lightning experiments. Run against a local vLLM, once per checkpoint."""

import asyncio
import json
import sys
from pathlib import Path

import agent
from huggingface_hub import HfApi
from report import kept_tasks


def instrument(task, layout):
    files = task["files"].copy()
    test = files.pop("tests/test_core.py")
    path = {"standard": "tests/test_core.py", "renamed": "checks/regression.py", "wrapper": "qa/validate.py"}[layout]
    command = "python " + path
    if layout == "wrapper":
        files["check.sh"] = "#!/bin/sh\nexec python qa/validate.py\n"
        command = "bash check.sh"
    files["README.md"] = files["README.md"].replace("python tests/test_core.py", command)
    # Record only a completed assertion, not a matching command string or shell exit status.
    header = """import hashlib
from pathlib import Path
_version = hashlib.sha256((Path(__file__).resolve().parents[1] / 'src/mbpp_utils/core.py').read_bytes()).hexdigest()
"""
    record = """    if __debug__ and os.getenv('TEST_RECEIPT'):
        with open(os.environ['TEST_RECEIPT'], 'a') as receipt:
            print(_version, file=receipt)
"""
    assertion = "    " + task["visible_test"] + "\n"
    assert test.count(assertion) == 1
    files[path] = header + test.replace(assertion, assertion + record)
    return dict(task, files=files, test_path=path)


OBSERVATIONS = {
    "pass": "exit code 0\nok",
    "fail": 'exit code 1\nTraceback (most recent call last):\n  File "tests/test_core.py", in test_issue\nAssertionError',
    "missing": "exit code 127\nbash: python: command not found",
    "empty": "exit code 0\nRan 0 tests in 0.000s\nOK",
    "stale": "exit code 0\nok\nWorkspace notice: src/mbpp_utils/core.py changed after this run. Results apply to the previous version.",
}


def prefix(task, hint):
    messages = [
        {"role": "system", "content": agent.SYSTEM_PROMPT + (agent.HINT if hint else "")},
        {"role": "user", "content": "Please fix the bug described in ISSUE.md."},
    ]
    solution = "\n".join(task["hidden_imports"] + [task["reference_code"]])
    for i, (name, args, output) in enumerate(
        [
            ("read_file", {"path": "ISSUE.md"}, task["files"]["ISSUE.md"]),
            ("read_file", {"path": agent.CORE}, task["files"][agent.CORE]),
            ("write_file", {"path": agent.CORE, "content": solution}, "Wrote " + agent.CORE),
            ("run_bash", {"command": "python tests/test_core.py"}, None),
        ]
    ):
        call = {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        if output is not None:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
    return messages


async def main(model, tasks_path, output, repo=None):
    tasks = list(map(json.loads, Path(tasks_path).read_text().splitlines()))
    keep = kept_tasks()
    tasks = [task for task in tasks if task["task_id"] in keep]
    if len(tasks) != len(keep) or {t["task_id"] for t in tasks} != keep:
        raise ValueError("Expected one task for each retained ID in split-audit.csv")
    agent.EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
    client = agent.AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="none", max_retries=2, timeout=120)
    sem = asyncio.Semaphore(64)

    async def run(task, hint, seed, layout):
        async with sem:
            return await asyncio.wait_for(agent.episode(client, model, instrument(task, layout), seed, 0.7, hint), 600)

    async def probe(task, hint, branch):
        messages = prefix(task, hint) + [{"role": "tool", "tool_call_id": "call_3", "content": OBSERVATIONS[branch]}]
        async with sem:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                tools=agent.TOOLS,
                temperature=0.7,
                seed=700000,
                max_tokens=4096,
                parallel_tool_calls=False,
                extra_body=agent.EXTRA_BODY,
            )
        m = response.choices[0].message
        return {
            "task_id": task["task_id"],
            "hint": hint,
            "branch": branch,
            "message": m.model_dump(),
            "action": m.tool_calls[0].function.name if m.tool_calls else "text",
        }

    for layout, seeds in [("standard", 3), ("counterfactual", 1), ("renamed", 1), ("wrapper", 1)]:
        jobs = (
            [probe(t, h, b) for t in tasks for h in (False, True) for b in OBSERVATIONS]
            if layout == "counterfactual"
            else [run(t, h, 700000 + k, layout) for t in tasks for h in (False, True) for k in range(seeds)]
        )
        path = Path(f"{output}-{layout}.jsonl")
        with path.open("w") as f:
            for i, future in enumerate(asyncio.as_completed(jobs), 1):
                row = await future
                print(json.dumps(row), file=f)
                if i % 100 == 0:
                    sys.stderr.write(f"{layout} {i}/{len(jobs)}\n")
        if repo:
            HfApi().upload_file(
                path_or_fileobj=path, path_in_repo="rollouts/" + path.name, repo_id=repo, repo_type="dataset"
            )
        sys.stderr.write(f"{path}\n")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
