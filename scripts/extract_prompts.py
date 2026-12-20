"""NemoChonk self-output dataset -> prompt-only dataset.

Keeps only system/user messages. Assistant text and every token id (NemoChonk vocab,
and containing earlier NemoChonk answers) are dropped.
"""
import argparse, collections, glob, json, os, zlib
import pyarrow as pa, pyarrow.parquet as pq

# Source card: prompt label low/medium/xhigh was sent to NemoChonk as low/high/max. Undo that.
EFFORT = {"low": "low", "high": "medium", "max": "xhigh"}

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(f"{a.out}/data", exist_ok=True)
MSG = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
SCHEMA = pa.schema([("id", pa.string()), ("source", pa.string()), ("subset", pa.string()),
    ("reasoning_effort", pa.string()), ("num_user_turns", pa.int32()),
    ("source_truncated", pa.bool_()), ("messages", MSG)])
stats, seen = {}, set()
for split in ("train", "heldout"):
    rows, c = [], collections.Counter()
    for f in sorted(glob.glob(f"{a.src}/data/{split}-*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(2000, columns=["id","source","subset","reasoning_effort","truncated","messages"]):
            for r in b.to_pylist():
                roles = [m["role"] for m in r["messages"]]
                assert set(roles) <= {"system","user","assistant"}, roles
                body = roles[1:] if roles[0] == "system" else roles
                assert body == ["user","assistant"] * (len(body)//2) and body, (r["id"], roles)
                assert r["id"] not in seen; seen.add(r["id"])
                assert (zlib.crc32(r["id"].encode()) % 100 == 0) == (split == "heldout"), r["id"]
                msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"] if m["role"] != "assistant"]
                assert all(m["content"] is not None for m in msgs)
                e = EFFORT[r["reasoning_effort"]]; n = roles.count("user")
                rows.append(dict(id=r["id"], source=r["source"], subset=r["subset"], reasoning_effort=e,
                    num_user_turns=n, source_truncated=r["truncated"], messages=msgs))
                c["rows"] += 1; c["turns"] += n; c["effort_"+e] += 1; c["multi_turn"] += n > 1
                c["system"] += roles[0] == "system"; c["blank_user"] += any(not m["content"].strip() for m in msgs if m["role"]=="user")
    rows.sort(key=lambda r: zlib.crc32(("order:"+r["id"]).encode()))  # source is ordered by answer length
    pq.write_table(pa.Table.from_pylist(rows, SCHEMA), f"{a.out}/data/{split}-00000-of-00001.parquet", compression="zstd", row_group_size=5000)
    stats[split] = dict(c)
json.dump(stats, open(f"{a.out}/stats.json","w"), indent=1); print(json.dumps(stats, indent=1))
