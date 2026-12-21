"""Teacher-forced KL(reference || candidate) on held-out rollouts.

Runs both models over the same token sequences (the last turn of each held-out conversation: prompt + completion) and
compares their next-token distributions at the completion positions, i.e. on the reference model's own answers.
Reports the mean KL per token, top-1 agreement and each model's NLL of the actual tokens, overall and per
reasoning effort. The reference goes on cuda:0, the candidate on cuda:1 (or both on cuda:0 with --one-gpu).
"""
import argparse, collections, glob, json, zlib

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForImageTextToText

ap = argparse.ArgumentParser()
ap.add_argument("--reference", default="models/Muse-Glimmer-1.5-30B")
ap.add_argument("--candidate", required=True)
ap.add_argument("--rollouts", default="data/muse_rollouts")
ap.add_argument("--samples", type=int, default=256)
ap.add_argument("--max-tokens", type=int, default=8192)
ap.add_argument("--chunk", type=int, default=1024, help="positions per logits chunk")
ap.add_argument("--one-gpu", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = [r for f in glob.glob(f"{a.rollouts}/data/heldout-*.parquet")
        for r in pq.read_table(f, columns=["id", "reasoning_effort", "turns"]).to_pylist()]
rows = sorted(rows, key=lambda r: zlib.crc32(f"eval:{r['id']}".encode()))[:a.samples]
devs = ("cuda:0", "cuda:0" if a.one_gpu else "cuda:1")
models = [AutoModelForImageTextToText.from_pretrained(p, dtype=torch.bfloat16, attn_implementation="sdpa").to(d).eval()
          for p, d in zip((a.reference, a.candidate), devs)]
tc = models[0].config.text_config
mult, cap = tc.output_multiplier, tc.final_logit_softcapping


def logprobs(m, h):
    z = m.lm_head(h).float() * mult
    return torch.log_softmax(torch.tanh(z / cap) * cap, -1)


tot = collections.defaultdict(lambda: collections.Counter())
with torch.no_grad():
    for n, r in enumerate(rows):
        t = r["turns"][-1]
        ids = (t["prompt_token_ids"] + t["completion_token_ids"])[:a.max_tokens]
        start = len(t["prompt_token_ids"]) - 1  # position predicting the first completion token
        if start + 1 >= len(ids):
            continue
        hs = [m.model(input_ids=torch.tensor([ids], device=d)).last_hidden_state[0] for m, d in zip(models, devs)]
        target = torch.tensor(ids[1:], device=devs[0])
        for c in range(start, len(ids) - 1, a.chunk):
            e = min(c + a.chunk, len(ids) - 1)
            p = logprobs(models[0], hs[0][c:e])
            q = logprobs(models[1], hs[1][c:e]).to(devs[0])
            y = target[c:e]
            kl = (p.exp() * (p - q)).sum(-1)
            for key in ("all", r["reasoning_effort"]):
                s = tot[key]
                s["tokens"] += e - c; s["kl"] += kl.sum().item()
                s["agree"] += (p.argmax(-1) == q.argmax(-1)).sum().item()
                s["nll_ref"] -= p.gather(1, y[:, None]).sum().item(); s["nll_cand"] -= q.gather(1, y[:, None]).sum().item()
        if n % 32 == 0:
            s = tot["all"]; print(n, f"KL {s['kl'] / s['tokens']:.4f} agree {s['agree'] / s['tokens']:.4f}", flush=True)

res = {k: dict(tokens=s["tokens"], kl=s["kl"] / s["tokens"], top1_agreement=s["agree"] / s["tokens"],
               nll_reference=s["nll_ref"] / s["tokens"], nll_candidate=s["nll_cand"] / s["tokens"]) for k, s in tot.items()}
res["config"] = vars(a)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
