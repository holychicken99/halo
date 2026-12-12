#!/bin/bash
# HF Jobs entry point, run inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 (Halo code in /workspace).
# Env: WORK_REPO (HF dataset repo holding agent_hygiene/ and sft/<SFT_FILE>), ADAPTER_REPO (HF model repo to push to),
#      SFT_FILE (default sft.jsonl), CONFIG (file in agent_hygiene/, default sft_qwen3_4b_agent_lora.yaml), EXTRA_ARGS (optional overrides passed to sft.py, e.g. --max_steps=5)
set -euo pipefail
python - <<'EOF'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["WORK_REPO"], repo_type="dataset", local_dir="/work", allow_patterns=["agent_hygiene/*", "sft/*"])
EOF
mkdir -p /data && cp "/work/sft/${SFT_FILE:-sft.jsonl}" /data/sft.jsonl
cd /workspace
export PYTHONPATH=/workspace:/workspace/src:${PYTHONPATH:-}
python /work/agent_hygiene/check_masking.py /data/sft.jsonl /work/agent_hygiene/${CONFIG:-sft_qwen3_4b_agent_lora.yaml}
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py /work/agent_hygiene/${CONFIG:-sft_qwen3_4b_agent_lora.yaml} ${EXTRA_ARGS:-}
# Push every saved checkpoint: the final one at the repo root, earlier ones under checkpoint-N/ (picked on dev).
python - <<'EOF'
import glob, os
from huggingface_hub import HfApi
api, repo = HfApi(), os.environ["ADAPTER_REPO"]
ckpts = sorted({os.path.dirname(p) for p in glob.glob("/tmp/ckpt/**/adapter_model.safetensors", recursive=True)},
               key=lambda d: int(d.rsplit("-", 1)[-1]) if d.rsplit("-", 1)[-1].isdigit() else 1 << 30)
print("checkpoints:", ckpts)
api.create_repo(repo, private=True, exist_ok=True)
for d in ckpts[:-1]:
    api.upload_folder(folder_path=d, repo_id=repo, path_in_repo=os.path.basename(d), ignore_patterns=["optimizer.pt", "*.pth"])
api.upload_folder(folder_path=ckpts[-1], repo_id=repo, ignore_patterns=["optimizer.pt", "*.pth"])
api.upload_file(path_or_fileobj="/work/agent_hygiene/" + os.environ.get("CONFIG", "sft_qwen3_4b_agent_lora.yaml"), path_in_repo="halo_config.yaml", repo_id=repo)
print("pushed", repo)
EOF
