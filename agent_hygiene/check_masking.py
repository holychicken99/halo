"""Pre-training check: with Halo's own marker search, every assistant turn of every SFT row must be found, and the
trained spans must contain every tool call. Exits non-zero otherwise. Runs inside the Halo image.

Usage: python check_masking.py SFT.jsonl CONFIG.yaml
"""

import json
import sys

import yaml
from transformers import AutoTokenizer

from halo.data.completion_spans import _find_response_starts
from halo.data.turn_markers import tokenize_response_template


def main(data_path, config_path):
    cfg = yaml.safe_load(open(config_path))
    tok = AutoTokenizer.from_pretrained(cfg["model_name_or_path"])
    marker = tokenize_response_template(cfg["assistant_message_template"], tok)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    rows = [json.loads(l) for l in open(data_path)]
    last_only = cfg.get("train_on_last_assistant_only", False)

    def encode(r):
        text = tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False)
        return tok(text, add_special_tokens=False)["input_ids"]

    turns = found = calls = calls_trained = too_long = 0
    for r in rows:
        ids = encode(r)
        too_long += len(ids) > cfg["max_length"]
        starts = _find_response_starts(ids, marker)
        msgs = r["messages"]
        if last_only:  # only the final turn is trained; it must be the row's last message and be found
            starts, msgs = starts[-1:], [m for m in msgs[-1:] if m["role"] == "assistant"]
        n_asst = sum(m["role"] == "assistant" for m in msgs)
        turns += n_asst
        found += len(starts)
        trained = "".join(tok.decode(ids[s:ids.index(end, s) + 1]) for s in starts)
        for m in msgs:
            for c in m.get("tool_calls", []):
                calls += 1
                name = c["function"]["name"]  # Qwen renders JSON calls, Nemotron XML ones
                calls_trained += f'"name": "{name}"' in trained or f"<function={name}>" in trained
    print(f"rows={len(rows)} assistant_turns={turns} found={found} tool_calls={calls} in_trained_spans={calls_trained} "
          f"rows_over_max_length={too_long}")
    r = rows[0]
    ids = encode(r)
    s = _find_response_starts(ids, marker)[-1]
    print("last trained span of row 0:\n" + tok.decode(ids[s:ids.index(end, s) + 1]))
    if found != turns or calls_trained != calls or too_long:
        sys.exit("masking check failed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
