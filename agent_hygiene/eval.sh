#!/bin/bash
# Competition eval_command. Serves the trained model (base + LoRA, merged) with vLLM, runs the agent on the 94
# held-out tasks x 3 seeds, and prints the per-check table against the same base model's run.
# Usage (1x H100/H200): bash agent_hygiene/eval.sh [nemotron|qwen]     default: nemotron
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /tmp/ah/tasks && cp tasks/heldout.jsonl /tmp/ah/tasks/heldout.jsonl && ln -sfn "$PWD" /tmp/ah/agent_hygiene
export LOCAL_DIR=/tmp/ah WORK_REPO=
case "${1:-nemotron}" in
  nemotron)
    export MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 LORA=hc99/nemotron-lightning-agent-hygiene-lora
    export VLLM_PIP="vllm==0.35.0" NOTHINK=1
    export VLLM_ARGS="--trust-remote-code --mamba-ssm-cache-dtype float32 --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3" ;;
  qwen)
    export MODEL=Qwen/Qwen3-4B-Instruct-2507 LORA=hc99/qwen3-4b-agent-hygiene-lora-v2e-lr5@checkpoint-207 NOTHINK=0 ;;
esac
pip install -q huggingface_hub safetensors
for who in base trained; do
  L="$LORA"; [ $who = base ] && L=
  LORA="$L" PHASES="$who:heldout.jsonl:3:700:0::$NOTHINK" bash run_rollouts.sh
  pkill -f "vllm serve" || true; sleep 10
done
python analysis.py /tmp/base.jsonl /tmp/trained.jsonl
