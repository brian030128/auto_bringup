"""Write README.md and LICENSE.md for the packaged rollouts.  Usage: rollouts_card.py <packaged dir> [prompts dir]"""
import json, shutil, sys
out = sys.argv[1]; prompts = sys.argv[2] if len(sys.argv) > 2 else "data/prompts"
st = json.load(open(f"{out}/stats.json")); src = open(f"{prompts}/README.md").read()
sources = src[src.index("| `source` | Conversations | Upstream dataset"):].strip()
E = ("low", "medium", "xhigh")
def n(x): return f"{x:,}"
splits = "\n".join(f"| {s} | {n(d['conversations'])} | {n(d['turns'])} | {n(d['generated_tokens'])} | {n(d['truncated'])} | {n(d.get('dropped_tool_call', 0))} |"
                   for s, d in st.items())
efforts = "\n".join(f"| {e} | {n(d['turns'])} | {d['mean']:,.0f} | {d['p50']:,.0f} | {d['p90']:,.0f} | {d['p99']:,.0f} |"
                    for e in E for d in [st["train"]["by_effort"][e]])
total = sum(d["conversations"] for d in st.values())
open(f"{out}/README.md", "w").write(f"""---
license: other
license_name: apache-2.0-outputs-upstream-prompts
license_link: LICENSE.md
pretty_name: Muse Glimmer 1.5 30B QAD Self-Outputs
language: [en, de, es, fr, it, ja, zh]
task_categories: [text-generation]
tags: [distillation, quantization-aware-distillation, synthetic, reasoning]
size_categories: [100K<n<1M]
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: heldout
    path: data/heldout-*
---

# Muse Glimmer 1.5 30B QAD Self-Outputs

Answers from [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (BF16, revision `4bc2b40`)
to the prompts of [shadowpa0327/QAD-Rollout-Prompts](https://huggingface.co/datasets/shadowpa0327/QAD-Rollout-Prompts)
(revision `9d6cba8`), for quantization-aware distillation of the same model. Every assistant message, its reasoning and
the exact token ids are included. All text in assistant messages is machine generated.

| Split | Conversations | Assistant turns | Generated tokens | Truncated | Dropped (tool call) |
| --- | ---: | ---: | ---: | ---: | ---: |
{splits}

{n(total)} of the 125,400 prompt conversations are included. The rest ended in a tool call and were dropped (see below).
No conversation is missing.

## Generation

| Setting | Value |
| --- | --- |
| Engine | vLLM 0.35.0, BF16, one NVIDIA H200 per server, `max_model_len` 131,072 |
| Sampling | temperature 1.0, top-p 0.95, top-k 64; seed per turn `zlib.crc32(f"{{id}}#{{turn}}") & 0x7fffffff` |
| Prompt | the model's chat template with `reasoning_effort` from the prompt row and `current_date` fixed to 2026-12-20 |
| Token cap per turn | 16,384 for `low` and `medium`, 32,768 for `xhigh` |
| Multi-turn | each user turn is appended to the previous prompt and completion ids, so every turn continues the exact token history |

Engine check: on 16 rollouts, vLLM prompt logprobs matched the transformers reference (mean NLL difference at most 0.0033,
top-1 agreement 98.5–100%).

Completion length per assistant turn (train):

| `reasoning_effort` | Turns | Mean | p50 | p90 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
{efforts}

## Fields

| Field | Description |
| --- | --- |
| `id`, `source`, `subset`, `reasoning_effort` | From the prompt dataset |
| `num_user_turns` | User messages in the prompt conversation |
| `messages` | Optional `system`, then alternating `user` / `assistant`. Assistant messages carry `content` (the answer) and `reasoning_content` (text sent to the model's own `self` channel) |
| `turns` | One per assistant turn: `prompt_token_ids`, `completion_token_ids`, `finish_reason` (`stop` or `length`), and `other_messages` (messages addressed to other recipients, here `commentary`) |
| `truncated` | A turn hit the token cap; later user turns were not sent |
| `stopped_early` | `null` (all user turns answered), `length` (token cap), `context` (context limit) or `end_of_text` (the model ended the conversation) |

- `heldout` is the prompt dataset's split, `zlib.crc32(id.encode()) % 100 == 0`. Keep it out of training.
- Completions keep their end token: `<|eot|>` (200008) or `<|end_of_text|>` (200001) when `finish_reason` is `stop`.

## Known limitations

- **Tool calls dropped.** No tools were provided or executed. When the model called one anyway (mostly `python` on math
  prompts), it stopped without an answer, so those conversations are excluded and counted in `stats.json` as
  `dropped_tool_call`. Turns that only send a `commentary` message still have an answer and are kept.
- 17 train conversations end with an empty answer even though they were not truncated.
- Truncated conversations are kept and marked; filter on `truncated` if you need complete answers.
- Outputs are one sample per prompt at temperature 1.0 and were not checked for correctness.
- Prompt caveats from the source card apply: some prompts are adversarial (WildGuard, LMSYS-Chat-1M), and not all
  sources were decontaminated against public benchmarks.

## License

- Model outputs: generated with Muse Glimmer 1.5, released under Apache-2.0. Use is subject to the
  [Muse Glimmer acceptable use policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md),
  which among other things forbids presenting its outputs as human generated.
- Prompts stay under their upstream terms, listed per source below (copied from the prompt dataset card).

{sources}
""")
open(f"{out}/LICENSE.md", "w").write(open(f"{prompts}/LICENSE.md").read().rstrip() + """

The assistant messages, reasoning and token ids were generated with meta-models/Muse-Glimmer-1.5-30B, which is released
under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Their use is subject to the Muse Glimmer
acceptable use policy: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md
""")
print(f"wrote {out}/README.md and {out}/LICENSE.md")
