#!/bin/bash
# HF Jobs entry point: serve MODEL with vLLM, run the agent for each phase, upload each result file.
# Env: MODEL, WORK_REPO (HF dataset repo), LORA (optional HF repo of a LoRA adapter, owner/repo[@subfolder], merged into MODEL),
#      PHASES: space-separated runs, each OUT_NAME:TASKS:SAMPLES:SEED:HINT(0|1)[:LIMIT[:NOTHINK(0|1)]]
#      VLLM_PIP, VLLM_ARGS: engine pins and server flags (defaults serve Qwen3)
set -euo pipefail
apt-get update -qq && apt-get install -y -qq gcc git curl >/dev/null
pip install -q ${VLLM_PIP:-vllm==0.10.1.1 transformers==4.56.2} openai
# Without WORK_REPO, run from a local checkout (LOCAL_DIR holds agent_hygiene/ and tasks/) and keep results in /tmp.
if [ -n "${WORK_REPO:-}" ]; then
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["WORK_REPO"], repo_type="dataset", local_dir="/work", allow_patterns=["agent_hygiene/*", "tasks/*"])
PY
else
  mkdir -p /work && ln -sfn "$LOCAL_DIR/agent_hygiene" /work/agent_hygiene && ln -sfn "$LOCAL_DIR/tasks" /work/tasks
fi
SERVED="$MODEL"
EXTRA=()
WEIGHTS="$MODEL"
if [ -n "${LORA:-}" ]; then
  # Merge the adapter into the base weights and serve the merged model. vLLM's LoRA path produced looping,
  # off-policy outputs for this adapter while PEFT and the merged model agreed with each other. The merge streams the
  # hub shards (W += alpha/r * B @ A) instead of using PEFT, which refuses LoRA on Mamba out_proj (Nemotron-H); every
  # other tensor, the MTP head included, is copied unchanged.
  python - <<'PY'
import glob, json, os, shutil, torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
base = snapshot_download(os.environ["MODEL"])
repo, _, sub = os.environ["LORA"].partition("@")  # LORA=owner/repo[@checkpoint-N]
ad = os.path.join(snapshot_download(repo), sub)
cfg = json.load(open(f"{ad}/adapter_config.json"))
assert not cfg.get("use_rslora") and not cfg.get("use_dora"), cfg
scale = cfg["lora_alpha"] / cfg["r"]
A = load_file(f"{ad}/adapter_model.safetensors")
pairs = {k[len("base_model.model."):-len(".lora_A.weight")]: (A[k], A[k.replace("lora_A", "lora_B")])
         for k in A if k.endswith(".lora_A.weight")}
assert pairs and any(b.abs().sum() > 0 for _, b in pairs.values()), "adapter is empty or untrained"
os.makedirs("/merged", exist_ok=True)
for f in os.listdir(base):
    if not f.endswith(".safetensors") and os.path.isfile(os.path.join(base, f)):
        shutil.copy(os.path.join(base, f), "/merged/" + f)
done = set()
for shard in sorted(glob.glob(f"{base}/*.safetensors")):
    t = load_file(shard)
    for k in list(t):
        m = k[:-len(".weight")] if k.endswith(".weight") else None
        for cand in (m, m and m.replace("backbone.", "model.", 1)):  # Nemotron-H stores the trunk under backbone.*
            if cand in pairs:
                a, b = pairs[cand]
                t[k] = (t[k].float() + scale * (b.float() @ a.float())).to(t[k].dtype)
                done.add(cand)
                break
    save_file(t, "/merged/" + os.path.basename(shard), metadata={"format": "pt"})
missing = set(pairs) - done
assert not missing, f"{len(missing)} adapter modules matched no weight, e.g. {sorted(missing)[:3]}"
print(f"merged {len(done)} LoRA modules (scale {scale}) from", os.environ["LORA"])
PY
  WEIGHTS=/merged
  EXTRA=(--served-model-name policy)
  SERVED=policy
fi
vllm serve "$WEIGHTS" --max-model-len 32768 --enable-auto-tool-choice ${VLLM_ARGS:---tool-call-parser hermes} \
  --gpu-memory-utilization 0.9 "${EXTRA[@]}" > /tmp/vllm.log 2>&1 &
for i in $(seq 1 360); do curl -sf localhost:8000/health >/dev/null && break; sleep 5; done
curl -sf localhost:8000/health >/dev/null || { tail -50 /tmp/vllm.log; exit 1; }
cd /work/agent_hygiene
for phase in $PHASES; do
  IFS=: read -r OUT_NAME TASKS SAMPLES SEED HINT LIMIT NOTHINK <<< "$phase"
  echo "== $OUT_NAME"
  HINT_FLAG=""; [ "$HINT" = 1 ] && HINT_FLAG=--hint
  [ "${NOTHINK:-0}" = 1 ] && HINT_FLAG="$HINT_FLAG --no-think"
  # partial results every 2 minutes, so a stuck run never hides the finished ones
  [ -n "${WORK_REPO:-}" ] && ( while sleep 120; do OUT_NAME="$OUT_NAME" python -c "
import os; from huggingface_hub import HfApi; n=os.environ['OUT_NAME']
HfApi().upload_file(path_or_fileobj=f'/tmp/{n}.jsonl', path_in_repo=f'rollouts/{n}.partial.jsonl', repo_id=os.environ['WORK_REPO'], repo_type='dataset')
" >/dev/null 2>&1 || true; done ) &
  UPLOADER=$!; [ -n "${WORK_REPO:-}" ] || UPLOADER=
  python agent.py "/work/tasks/$TASKS" "/tmp/$OUT_NAME.jsonl" --model "$SERVED" --samples "$SAMPLES" --seed "$SEED" \
    $HINT_FLAG ${LIMIT:+--limit "$LIMIT"}
  [ -n "$UPLOADER" ] && kill $UPLOADER 2>/dev/null
  echo "results: /tmp/$OUT_NAME.jsonl"
  [ -n "${WORK_REPO:-}" ] || continue
  OUT_NAME="$OUT_NAME" python - <<'PY'
import os
from huggingface_hub import HfApi
name = os.environ["OUT_NAME"]
HfApi().upload_file(path_or_fileobj=f"/tmp/{name}.jsonl", path_in_repo=f"rollouts/{name}.jsonl",
                    repo_id=os.environ["WORK_REPO"], repo_type="dataset")
print("uploaded", name)
PY
done
