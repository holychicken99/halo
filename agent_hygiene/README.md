# The better coder was the worse agent

Of the 53 bugs both agents solved across all three layouts, the prompted agent delivered a clean fix every time on **12**. Our fine-tuned agent did so on **51**. In a rerun on the same 76 tasks, the overlap was 52 bugs and the counts were 9 and 51. This retrospective comparison uses the one shared seed, 700000. The title refers to the observed ranking on these bugs.

[Interactive writeup](https://huggingface.co/spaces/hc99/agent-hygiene) · [Mixed adapter](https://huggingface.co/hc99/nemotron-lightning-agent-hygiene-lora) · [Control](https://huggingface.co/hc99/nemotron-lightning-hygiene-control) · [Matched scores](results/cross-layout.csv) · [All rerun seeds](results/rerun.csv)

We moved a Python test and updated the README. **Fine-tuned Nemotron 3.5 Lightning delivered 65 clean fixes in 76 attempts. The same model with eight explicit rules delivered 28.** Hidden tests alone barely separated them: 68 versus 67 correct patches.

On one bug, both agents fixed an inverted palindrome check. The prompted agent tried its own examples. The trained agent also found and ran `checks/regression.py` on the final code.

## Moving the test exposed the difference

Each cell counts clean fixes. We ran three seeds per bug on the standard layout and one on each alternative. The bugs and assertions stayed the same.

| Layout | Base | Base + rules | Demos | Mixed | Demos + rules | Mixed + rules |
|---|---:|---:|---:|---:|---:|---:|
| Standard, 228 attempts | 85 | 157 | 181 | 192 | 188 | **197** |
| Renamed test, 76 attempts | 1 | 28 | 66 | 65 | 63 | **67** |
| Shell script, 76 attempts | 4 | 44 | 58 | **66** | 64 | 65 |

Mixed means demonstrations plus recoveries. We drew on [DSM-AE by Leung, Yang, Chen and Hassan](https://www.arcyleung.com/dsm-ae/) for the reminder baseline, read-loop threshold and probes with scripted histories. We adapted the scope check to one allowed source file and tied verification to the final code.

A clean fix passes hidden checks and the project test. We record the source hash when the test starts and save it only if the assertion passes. It must match the final code. The agent must finish, leave tests and unrelated files unchanged, delete nothing and read no path more than three times.

On the standard layout, **43 correct patches lacked a matching test pass with prompting, versus 4 after training**. But the prompted model passed more hidden checks overall (207 versus 197). The gain was in verification, with a possible cost to coding accuracy.

## What training changed

We used Halo 1.3.0 and one H200 to fine-tune Lightning with rank-32 LoRA. DeepSeek supplied 2,870 demonstration turns and 1,604 continuations after Qwen3-4B stalled. Only the final teacher turn in each example contributed to the loss. The control repeated demonstrations to match the training budget.

The full recipe beat prompting by 15.4 percentage points on the standard layout (95% paired task bootstrap: +7.0 to +23.7). Its advantage over demonstrations alone was uncertain: +4.8 points (−0.9 to +10.5). We reused seeds across tasks and turns, so first actions can be correlated. Intervals describe task variation at fixed seeds. Original standard counts by seed were 54 → 65, 68 → 64 and 35 → 63.

## File ownership remains a problem

In synthetic choices, the trained model picked the module loaded by the test 106/128 times, up from 71/128. It picked the right temporary file to delete only 17/128 times, down from 37/128. It restored the exact JSON file while preserving user edits in 14/64 cases, down from 20/64. These are repeated variations of templates, not independent repository runs. In one live shell-script run it deleted three source files.

## Check the numbers

We screened 94 MBPP-derived tasks **after** evaluation. We excluded 18 that shared a function name with training or development, or scored at least 0.80 on normalized issue or reference-token similarity. This is a sensitivity check, not a fresh benchmark. On all 94 tasks, the standard counts in table order were 109, 199, 229, 239, 232 and 240 out of 282. Earlier Qwen experiments used the same task family during development.

Run `python agent_hygiene/report.py` from the repository root to recompute both tables from saved scores without a GPU. In the CSV, `control` means demonstrations only and `ep2` means demonstrations plus recoveries.

We replaced a command-name heuristic with a passing assertion tied to the final source hash. `old_clean` gives the previous score (12 vs 18 on the moved test), and `clean` gives the receipt-based score (28 vs 65). Neither training set contained `checks/regression.py` or `check.sh`.

## Did the result repeat?

We ran both policies in one H200 job on the same retained tasks and seeds. Clean fixes rose from 160 to 204 on the standard layout, 25 to 63 on the moved test and 36 to 66 on the shell script. Standard hidden passes fell from 208 to 206. The standard clean counts by seed were 62 → 65, 69 → 68 and 29 → 71. Most of the gain came from the last seed. These are repeat attempts, not new tasks.

## Run the experiment

For fresh scores use one H200 with vLLM 0.35.0, OpenAI's Python client, curl and room for both base and merged weights. Use a fresh disposable environment per command, without secrets or personal files. The agent runs generated shell commands. Set `TMPDIR` to a large scratch volume.

```bash
bash agent_hygiene/eval.sh base
bash agent_hygiene/eval.sh trained
bash agent_hygiene/eval.sh control
```

Each command prints the episode directory and scores both prompts. Compare `rules` for the base with `neutral` for the adapters. The script uses the 76 retained IDs. For a CPU replay of [saved episodes](https://huggingface.co/datasets/hc99/agent-hygiene-eval), run `python agent_hygiene/report.py /path/to/transcripts/probe-base` and repeat with `probe-ep2` and `probe-control`.

For the paired rerun, use the same report command with prefixes `rerun/base/probe` and `rerun/trained/probe` in the evaluation download.

To retrain, mount [train.jsonl](https://huggingface.co/datasets/hc99/agent-hygiene-sft) as `/data/sft.jsonl` in the Halo 1.3.0 Hopper image. Use `control.jsonl` instead for the demonstration control.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py agent_hygiene/sft_nemotron_lightning_agent_lora.yaml
```

[Per-attempt scores](results/lightning-outcomes.csv) · [Split audit](results/split-audit.csv) · [All workspace checks](results/workspace-results.csv) · [Training config](sft_nemotron_lightning_agent_lora.yaml) · [Evaluation](probes.py) · [Earlier Qwen results](https://github.com/holychicken99/halo/blob/055c675cd9231ae54e7accf490e25d2ed03496ed/agent_hygiene/README.md)
