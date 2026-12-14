# The better coder was the worse agent

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Best-use tracks: none
- Team lead: @holychicken99 (Akki Singh, SFU). Team: Rian Butala (UCLA), Avinash Senthil (Cornell).
- Branch of the public fork that holds the final code: agent-hygiene
- Writeup: https://huggingface.co/spaces/hc99/agent-hygiene · X post: https://x.com/Holychicken99/status/2132377467046510975

## What changed and why

We used Halo SFT to teach Nemotron to verify a patch before handing it over. The adapter learned from successful demonstrations and teacher continuations after a smaller agent stalled. We matched the source hash at the passing project test to the final file. A clean fix also passes hidden checks, stays in scope, preserves other files and finishes without repeated read loops.

## Result

Prompted base vs adapter without reminders, on one H200. Training used seed 0, length 8192, microbatch 1 and accumulation 32. We evaluated at temperature 0.7 on 76 retrospectively screened bugs. The original model runs were separate.

- Paired rerun, standard: **160 vs 204 clean fixes** out of 228. Seeds 700000–700002: 62 vs 65, 69 vs 68, 29 vs 71. Hidden checks: 208 vs 206.
- Paired rerun, seed 700000: moved test 25 vs 63 clean out of 76 (hidden 69 vs 64), shell 36 vs 66 (hidden 69 vs 68).
- Original runs: standard 157 vs 192 clean (hidden 207 vs 197), moved 28 vs 65 (hidden 67 vs 68), shell 44 vs 66. Before screening: 199 vs 239 standard clean out of 282.
- On bugs both agents solved in every layout at seed 700000, clean across all layouts: 12 vs 51 of 53 originally, 9 vs 51 of 52 in the rerun. This subset was retrospective.

## How to reproduce

Recompute the saved counts from either checkout, without a GPU:

```bash
python -c 'import json; from huggingface_hub import hf_hub_download as get; print({arm:sum(r["clean"] for r in map(json.loads,open(get("hc99/agent-hygiene-eval",f"rerun/{arm}/probe-standard.jsonl",repo_type="dataset",revision="72c2ee17bf5530565934c3965f7fb31e9480beee"))) if r["hint"] == (arm=="base")) for arm in ("base","trained")})'
```

For fresh attempts run `bash agent_hygiene/eval.sh base` and `bash agent_hygiene/eval.sh trained` in separate disposable vLLM environments. Compare base rules with trained neutral.

## What it builds on

We drew on [DSM-AE](https://www.arcyleung.com/dsm-ae/) by Leung, Yang, Chen and Hassan for prompt reminders, scripted histories and the read-loop threshold. We adapted its scope and verification checks to single-file fixes and final-source tests. [Kim et al.](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/kim-tse-2014.pdf) motivated the review question.

We adapted [sanitized MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) tasks (Austin et al., CC BY 4.0) and [Halo’s](https://github.com/whitecircle/halo) SFT recipe for [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16). [DeepSeek](https://www.deepseek.com/) supplied demonstrations and continuations of [Qwen](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) histories.

## Limits

We reused seeds across tasks and turns. The adapter passed fewer standard hidden checks and made worse cleanup decisions in synthetic scenarios. We did not measure human merge decisions.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @holychicken99, 2026-12-12
