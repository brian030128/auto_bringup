"""Roll out Muse Glimmer on the prompt dataset against a local vLLM server.

Any number of workers may run at once. Work is split into fixed shards; a worker owns a shard while it keeps
<shard>.lock fresh. Rows are appended as conversations finish, so a killed worker loses only what was in flight.
"""
import argparse, asyncio, json, os, signal, socket, time, zlib
import aiohttp, pyarrow.parquet as pq
from transformers import AutoTokenizer
import chat

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--url", default="http://127.0.0.1:8000"); ap.add_argument("--concurrency", type=int, default=256)
ap.add_argument("--shard-size", type=int, default=250); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max-model-len", type=int, default=131072)
ap.add_argument("--date", default="2026-12-20", help="fixed current_date for the system prompt")
a = ap.parse_args()
CAP = {"low": 16384, "medium": 16384, "high": 16384, "xhigh": 32768}
STALE = 600
ME = f"{socket.gethostname()}:{os.environ.get('SLURM_JOB_ID','-')}:{os.getpid()}"
tok = AutoTokenizer.from_pretrained(a.model)
EOT = tok.convert_tokens_to_ids("<|eot|>"); EOS = tok.convert_tokens_to_ids("<|end_of_text|>")
assert None not in (EOT, EOS) and EOT != EOS
os.makedirs(a.out, exist_ok=True)

shards = {}
for split in ("heldout", "train"):
    for f in [f"{a.prompts}/data/{split}-00000-of-00001.parquet"]:
        rows = pq.read_table(f).to_pylist()
        if a.limit: rows = rows[:a.limit]
        for i in range(0, len(rows), a.shard_size): shards[f"{split}-{i//a.shard_size:05d}"] = rows[i:i+a.shard_size]

def P(name, ext): return f"{a.out}/{name}.{ext}"
def claim(name):
    if os.path.exists(P(name, "done")): return False
    lock = P(name, "lock")
    try:
        if time.time() - os.stat(lock).st_mtime < STALE: return False
        os.rename(lock, f"{lock}.stale.{os.getpid()}.{socket.gethostname()}")  # only one worker wins this
    except FileNotFoundError: pass
    try: fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError: return False
    os.write(fd, ME.encode()); os.close(fd); return True
def owned(name):
    try: return open(P(name, "lock")).read() == ME
    except FileNotFoundError: return False
def finished(name):
    """Ids on disk; drops a half-written last line left by a kill."""
    p, ids, good = P(name, "jsonl"), set(), 0
    if os.path.exists(p):
        with open(p, "rb+") as f:
            for line in f:
                try: assert line.endswith(b"\n"); ids.add(json.loads(line)["id"])
                except Exception: break
                good += len(line)
            f.truncate(good)
    return ids

stat = dict(conv=0, tok=0, trunc=0, err=0)
async def complete(s, ids, max_tokens, seed):
    body = dict(model="muse", prompt=ids, max_tokens=min(max_tokens, a.max_model_len - len(ids) - 1), temperature=1.0, top_p=0.95, top_k=64,
                seed=seed, stop_token_ids=[EOT, EOS], skip_special_tokens=False, return_token_ids=True)
    for k in range(6):
        try:
            async with s.post(a.url + "/v1/completions", json=body) as r:
                if r.status == 200:
                    c = (await r.json())["choices"][0]; return c["token_ids"], c["finish_reason"]
                msg = (await r.text())[:500]
                if r.status < 500: raise ValueError(f"{r.status} {msg}")
        except aiohttp.ClientError as e: msg = repr(e)
        print("retry", k, msg, flush=True); await asyncio.sleep(2 ** k)
    raise RuntimeError("server unavailable")

async def converse(s, row):
    todo = list(row["messages"]); head = []
    if todo[0]["role"] == "system": head.append(todo.pop(0))
    msgs, turns, ids, why = list(head), [], None, None
    for n, u in enumerate(todo):
        if ids is None: ids = chat.first_prompt(tok, head + [u], row["reasoning_effort"], a.date)
        else: ids = ids + chat.next_user(tok, u["content"])
        if len(ids) + 1024 > a.max_model_len: why = "context"; break
        out, fin = await complete(s, ids, CAP[row["reasoning_effort"]], zlib.crc32(f"{row['id']}#{n}".encode()) & 0x7fffffff)
        if fin == "stop" and (not out or out[-1] not in (EOT, EOS)): raise ValueError(f"stop without end token: {out[-3:]}")
        think, ans, other = chat.parse(tok.decode(out, skip_special_tokens=False))
        msgs += [u, {"role": "assistant", "content": ans, "reasoning_content": think}]
        turns.append(dict(prompt_token_ids=ids, completion_token_ids=out, finish_reason=fin, other_messages=other))
        stat["tok"] += len(out); ids = ids + out
        if fin != "stop": why = "length"; break
        if out[-1] != EOT: why = "end_of_text"; break
    return dict(id=row["id"], source=row["source"], subset=row["subset"], reasoning_effort=row["reasoning_effort"],
                truncated=why == "length", stopped_early=why, num_user_turns=len(todo), messages=msgs, turns=turns)

async def main():
    q, left, files = asyncio.Queue(a.concurrency), {}, {}
    dead = asyncio.Event()
    async def produce():
        while True:
            got = False
            for name, rows in shards.items():
                if not claim(name): continue
                got = True; done = finished(name); todo = [r for r in rows if r["id"] not in done]
                left[name] = len(todo); files[name] = open(P(name, "jsonl"), "a")
                if not todo: close(name)
                for r in todo: await q.put((name, r))
            if all(os.path.exists(P(n, "done")) or n in left for n in shards): break
            if not got: await asyncio.sleep(60)  # others hold the rest; wait in case one dies
        for _ in range(a.concurrency): await q.put(None)
    def close(name):
        files[name].close()
        n = len(finished(name)); ok = n == len(shards[name])
        if ok: open(P(name, "done"), "w").write(str(n))
        else: print(f"{name}: {n}/{len(shards[name])} rows, left open for a retry run", flush=True)
        if owned(name): os.remove(P(name, "lock"))
    async def work(s):
        while (item := await q.get()) is not None:
            name, row = item
            try:
                res = await converse(s, row)
                files[name].write(json.dumps(res, ensure_ascii=False) + "\n"); files[name].flush()
                stat["conv"] += 1; stat["trunc"] += res["truncated"]
            except RuntimeError: dead.set(); raise
            except Exception as e: stat["err"] += 1; print("ERR", row["id"], repr(e)[:400], flush=True)
            left[name] -= 1
            if left[name] == 0: close(name)
    async def beat():
        t0, last = time.time(), 0
        while True:
            await asyncio.sleep(60)
            for n, k in left.items():
                if k > 0:
                    if not owned(n): print("lost lock", n, flush=True); os._exit(3)
                    os.utime(P(n, "lock"))
            print(time.strftime("%F %T"), json.dumps(stat), f"{(stat['tok']-last)/60:.0f} tok/s now, {stat['tok']/(time.time()-t0):.0f} avg", flush=True); last = stat["tok"]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=7200), connector=aiohttp.TCPConnector(limit=0)) as s:
        hb = asyncio.create_task(beat())
        async with asyncio.TaskGroup() as g:
            g.create_task(produce())
            for _ in range(a.concurrency): g.create_task(work(s))
        hb.cancel()
    print("finished", json.dumps(stat), flush=True)
asyncio.run(main())
