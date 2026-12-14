#!/bin/bash
# One policy per disposable vLLM 0.35.0 environment. The agent runs shell commands.
set -euo pipefail
cd "$(dirname "$0")"
export MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
export WORK_REPO= LORA=
case "${1:-trained}" in
  base|"$MODEL") ;;
  trained|hc99/nemotron-lightning-agent-hygiene-lora) LORA=hc99/nemotron-lightning-agent-hygiene-lora ;;
  control|hc99/nemotron-lightning-hygiene-control) LORA=hc99/nemotron-lightning-hygiene-control ;;
  *) echo 'Usage: bash agent_hygiene/eval.sh [base|trained|control]' >&2; exit 2 ;;
esac
if curl -sS localhost:8000/health >/dev/null 2>&1; then
  echo 'Port 8000 already in use. Start in a clean environment.' >&2
  exit 1
fi
EVAL_DIR=$(mktemp -d "${TMPDIR:-/tmp}/hygiene.XXXXXXXX")
export EVAL_DIR
echo "Scoring ${LORA:-$MODEL}. Logs and episodes: $EVAL_DIR"
export VLLM_ARGS="--trust-remote-code --mamba-ssm-cache-dtype float32 --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3"
exec bash run_rollouts.sh
