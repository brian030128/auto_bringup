"""Compare vLLM prompt logprobs with the transformers reference on real rollouts.
  vllm: run while the server is up;  hf: run after, on the free GPU."""
import sys, json, glob, os, urllib.request
mode, out, port = sys.argv[1], sys.argv[2], os.environ["PORT"]
rows = [json.loads(l) for f in sorted(glob.glob(f"{out}/*.jsonl")) for l in open(f)]
seqs = []
for r in rows:
    t = r["turns"][-1]; ids = t["prompt_token_ids"] + t["completion_token_ids"]
    if len(ids) <= 6000: seqs.append((r["id"], len(t["prompt_token_ids"]), ids))
seqs = sorted(seqs, key=lambda s: -len(s[2]))[:6] + sorted(seqs)[:10]
f = f"{out}/verify_vllm.json"
if mode == "vllm":
    res = []
    for i, n, ids in seqs:
        b = json.dumps(dict(model="muse", prompt=ids, max_tokens=1, temperature=0, prompt_logprobs=1)).encode()
        c = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", b, {"Content-Type": "application/json"})))["choices"][0]
        lp = c["prompt_logprobs"]
        res.append(dict(id=i, n=n, ids=ids, lp=[lp[k][str(ids[k])]["logprob"] for k in range(n, len(ids))],
                        top=[min(lp[k], key=lambda t: lp[k][t]["rank"]) for k in range(n, len(ids))]))
    json.dump(res, open(f, "w"))
else:
    import torch; from transformers import AutoModelForImageTextToText
    m = AutoModelForImageTextToText.from_pretrained("models/Muse-Glimmer-1.5-30B", dtype=torch.bfloat16, device_map="cuda").eval()
    for r in json.load(open(f)):
        ids = torch.tensor([r["ids"]]).cuda()
        with torch.no_grad(): lg = m(input_ids=ids).logits[0, r["n"]-1:-1].float().log_softmax(-1)
        h = lg.gather(1, ids[0, r["n"]:, None])[:, 0].cpu(); v = torch.tensor(r["lp"])
        top = (lg.argmax(-1).cpu() == torch.tensor([int(x) for x in r["top"]])).float().mean()
        print(f"{r['id'][:48]:48s} len {len(r['ids']):5d} nll vllm {-v.mean():.4f} hf {-h.mean():.4f} mean|d| {(v-h).abs().mean():.4f} top1 agree {top:.4f}")
