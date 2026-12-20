import re, json
src = open("data/source/nemochonk/README.md").read(); st = json.load(open("data/prompts/stats.json"))
table = src[src.index("| `source` | Conversations | Upstream dataset"):src.index("## Data format")].strip()
E = ("low", "medium", "xhigh"); rows = "\n".join(f"| {s} | {d['rows']:,} | {d['turns']:,} | " + " | ".join(f"{d['effort_'+e]:,}" for e in E) + " |" for s, d in st.items())
open("data/prompts/README.md", "w").write(f"""---
license: other
license_name: upstream-prompt-terms
license_link: LICENSE.md
pretty_name: QAD Rollout Prompts
language: [en, de, es, fr, it, ja, zh]
task_categories: [text-generation]
tags: [prompts, distillation, quantization-aware-distillation, speculative-decoding]
size_categories: [100K<n<1M]
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: heldout
    path: data/heldout-*
---

# QAD Rollout Prompts

The system and user messages of [shadowpa0327/NemoChonk-Nano-QAD-SelfOutputs](https://huggingface.co/datasets/shadowpa0327/NemoChonk-Nano-QAD-SelfOutputs)
(revision `7420a09`), for rolling out other teacher models. **No model outputs are included**: assistant messages,
reasoning and all token ids were dropped.

| Split | Conversations | User turns | low | medium | xhigh |
| --- | ---: | ---: | ---: | ---: | ---: |
{rows}

## Fields

| Field | Description |
| --- | --- |
| `id`, `source`, `subset` | Unchanged from the source dataset |
| `reasoning_effort` | `low` / `medium` / `xhigh`: the original prompt label. The source dataset sent these to its model as `low` / `high` / `max`; that mapping is undone here |
| `num_user_turns` | Number of user messages |
| `source_truncated` | The source conversation ended at a token limit. The source card reports that 115 multi-turn conversations lost their later user turns this way; those turns are missing here too |
| `messages` | Optional `system` message, then the `user` messages in order. Generate an answer after each user message |

- `heldout` is the same split as in the source: `zlib.crc32(id.encode()) % 100 == 0`. Keep it out of training.
- Rows are in a fixed pseudo-random order (the source is ordered by generation finish time).
- Some prompts are adversarial (WildGuard, LMSYS-Chat-1M), and not all sources were decontaminated against public benchmarks.
  See the source card.

## Prompt sources and licenses

Prompts stay under their upstream terms. This table is copied from the source card.

{table}
""")
open("data/prompts/LICENSE.md", "w").write("The prompts remain under the licenses of their upstream datasets, listed per source in README.md.\nThey include CC-BY-4.0, CC-BY-SA-4.0, ODC-BY-1.0, Apache-2.0 and MIT material. No single license covers the whole set.\n")
