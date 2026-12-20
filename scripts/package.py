"""Rollout shards (jsonl) -> parquet dataset + stats. Refuses incomplete input unless --partial.

Conversations with a tool call (a message to anyone but "self", "user" or "commentary") are dropped and counted in
stats as dropped_tool_call: no tools were run, so the model stopped there without an answer. --keep-tool-calls keeps them.
"""
import argparse, collections, glob, json, os
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
ap = argparse.ArgumentParser(); ap.add_argument("--rollouts", required=True); ap.add_argument("--prompts", default="data/prompts")
ap.add_argument("--out", required=True); ap.add_argument("--partial", action="store_true")
ap.add_argument("--keep-tool-calls", action="store_true"); a = ap.parse_args()
S, I, L = pa.string(), pa.int32(), pa.list_
SCHEMA = pa.schema([("id", S), ("source", S), ("subset", S), ("reasoning_effort", S), ("truncated", pa.bool_()), ("stopped_early", S),
    ("num_user_turns", I), ("messages", L(pa.struct([("role", S), ("content", S), ("reasoning_content", S)]))),
    ("turns", L(pa.struct([("prompt_token_ids", L(I)), ("completion_token_ids", L(I)), ("finish_reason", S),
                           ("other_messages", L(pa.struct([("recipient", S), ("content", S)])))])))])
EOT = 200008; os.makedirs(f"{a.out}/data", exist_ok=True); stats = {}
for split in ("train", "heldout"):
    want = {r["id"]: r for r in pq.read_table(f"{a.prompts}/data/{split}-00000-of-00001.parquet").to_pylist()}
    seen, c, lens, part, buf, w = set(), collections.Counter(), collections.defaultdict(list), 0, [], None
    paths = []
    def flush():
        global w
        if buf: w.write_table(pa.Table.from_pylist(buf, SCHEMA)); buf.clear()
    for n, f in enumerate(sorted(glob.glob(f"{a.rollouts}/{split}-*.jsonl"))):
        if n % 150 == 0:
            flush(); w and w.close(); paths.append(f"{a.out}/data/{split}-{len(paths):05d}.tmp"); w = pq.ParquetWriter(paths[-1], SCHEMA, compression="zstd")
        for line in open(f):
            if not line.endswith("\n"): continue  # write in progress
            r = json.loads(line)
            if r["id"] in seen: c["duplicate"] += 1; continue
            p = want[r["id"]]; seen.add(r["id"])
            sent = [m["content"] for m in r["messages"] if m["role"] != "assistant"]
            assert sent == [m["content"] for m in p["messages"]][:len(sent)], r["id"]
            if not a.keep_tool_calls and any(o["recipient"] != "commentary" for t in r["turns"] for o in t["other_messages"]):
                c["dropped_tool_call"] += 1; continue
            prev = []
            for t in r["turns"]:
                assert t["prompt_token_ids"][:len(prev)] == prev and t["completion_token_ids"], r["id"]
                prev = t["prompt_token_ids"] + t["completion_token_ids"]
                assert 0 <= min(prev) and max(prev) < 202048, r["id"]
                assert (t["finish_reason"] == "stop") == (t["completion_token_ids"][-1] in (EOT, 200001)), r["id"]
                lens[r["reasoning_effort"]].append(len(t["completion_token_ids"])); c["other_recipient_turns"] += bool(t["other_messages"])
            last = r["messages"][-1]
            c["conversations"] += 1; c["turns"] += len(r["turns"]); c["truncated"] += r["truncated"]; c["stopped_" + str(r["stopped_early"])] += 1
            c["empty_answer_not_truncated"] += (not r["truncated"]) and not last["content"].strip()
            buf.append({k: r[k] for k in SCHEMA.names})
            if len(buf) >= 1000: flush()
    flush(); w and w.close(); w = None
    for i, p in enumerate(paths): os.rename(p, f"{a.out}/data/{split}-{i:05d}-of-{len(paths):05d}.parquet")
    miss = len(want) - len(seen); print(split, dict(c), "missing", miss)
    if miss and not a.partial: raise SystemExit(f"{split}: {miss} conversations missing")
    stats[split] = dict(c, generated_tokens=int(sum(map(sum, lens.values()))), missing=miss,
        by_effort={e: dict(turns=len(v), tokens=int(sum(v)), mean=float(np.mean(v)), **{f"p{q}": float(np.percentile(v, q)) for q in (50, 90, 99)}) for e, v in lens.items()})
json.dump(stats, open(f"{a.out}/stats.json", "w"), indent=1); print(json.dumps(stats, indent=1))
