"""GPTQ of Muse Glimmer's text linears into sharar's W3 format (3-bit Lloyd codebook, E4M3 scale per 32 weights).

The matrix-level fit is sharar's `hibana.weights.w3_calibration.quantize`, used unchanged (put the sharar checkout on
PYTHONPATH). This script supplies the per-matrix input covariances: it runs the BF16 text model one decoder layer at
a time over calibration samples taken from the model's own rollouts, and fits each layer in four steps, each from
inputs that already include the previous steps' 3-bit weights:
  1. q/k/v and the attention output gate  2. o  3. MLP gate/up  4. down
Embeddings, lm_head and the vision tower stay BF16.

Outputs (--out):
  w3/layer_NN.safetensors  packed W3 matrices (planes as int32, scales as uint8 E4M3, row_scale FP32)
  report.json              settings, samples, and per-matrix relative output error (GPTQ and nearest rounding)
  bf16/                    with --dequantized: the full checkpoint with the 3-bit weights dequantized to BF16, for
                           evaluation in vLLM/transformers (BF16 rounding of the scale products adds ~0.1% error)
"""
import argparse, glob, json, os, shutil, time, zlib

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from hibana.kernels import w3
from hibana.weights.w3_calibration import quantize

STEPS = (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"),
         ("self_attn.o_proj",), ("mlp.gate_proj", "mlp.up_proj"), ("mlp.down_proj",))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/Muse-Glimmer-1.5-30B")
ap.add_argument("--rollouts", default="data/muse_rollouts", help="packaged rollouts; only the train split is read")
ap.add_argument("--out", required=True)
ap.add_argument("--samples", type=int, default=512)
ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--layers", type=int, default=0, help="fit only the first N layers (development)")
ap.add_argument("--damping", type=float, default=0.01)
ap.add_argument("--codebook", default="lloyd")
ap.add_argument("--dequantized", action="store_true")
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
dev = torch.device("cuda")
os.makedirs(f"{a.out}/w3", exist_ok=True)
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.0f}s]", *x, flush=True)


def calibration_samples():
    """The --samples train conversations with the smallest crc32("w3cal:" + id), each the full token sequence of its
    last turn (prompt + completion), cut to --max-tokens."""
    files = sorted(glob.glob(f"{a.rollouts}/data/train-*.parquet"))
    keys = [(zlib.crc32(f"w3cal:{i}".encode()), i) for f in files for i in pq.read_table(f, columns=["id"])["id"].to_pylist()]
    want = {i for _, i in sorted(keys)[:a.samples]}
    out = {}
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(256, columns=["id", "turns"]):
            for r in b.to_pylist():
                if r["id"] in want:
                    t = r["turns"][-1]
                    out[r["id"]] = (t["prompt_token_ids"] + t["completion_token_ids"])[:a.max_tokens]
    assert len(out) == len(want), (len(out), len(want))
    return [out[i] for i in sorted(out)]


ids = calibration_samples()
log(f"{len(ids)} samples, {sum(map(len, ids)):,} tokens, max {max(map(len, ids))}")
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
lm = model.model.language_model
cfg = lm.config
n_layers = a.layers or cfg.num_hidden_layers


@torch.no_grad()
def layer_inputs(x, layer_idx):
    """The kwargs MuseGlimmerTextModel.forward passes decoder layer `layer_idx` for one unpadded sample."""
    pos = torch.arange(x.shape[1], device=dev)[None]
    mk = dict(config=cfg, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos)
    mask = (create_causal_mask if cfg.layer_types[layer_idx] == "full_attention" else create_sliding_window_causal_mask)(**mk)
    rope = lm.rotary_emb(x, pos) if cfg.layer_rope_theta[layer_idx] else None
    return dict(attention_mask=mask, position_embeddings=rope, position_ids=pos)


with torch.no_grad():
    hidden = [lm.embed_tokens(torch.tensor([s], device=dev)).cpu() for s in ids]

report = dict(model=a.model, samples=len(ids), tokens=sum(map(len, ids)), max_tokens=a.max_tokens, damping=a.damping,
              codebook=a.codebook, levels=list(w3._codebook(a.codebook)), group_size=w3.GROUP, layers={})
for li in range(n_layers):
    layer = lm.layers[li]
    packed, errs = {}, {}
    for step in STEPS:
        mods = [layer.get_submodule(n) for n in step]
        k = mods[0].in_features
        cov = torch.zeros(k, k, device=dev, dtype=torch.float32)
        def hook(_, inp, __):
            x = inp[0].reshape(-1, k).float()
            cov.addmm_(x.T, x)
        h = mods[0].register_forward_hook(hook)
        with torch.no_grad():
            for x in hidden:
                x = x.to(dev, non_blocking=True)
                layer(x, **layer_inputs(x, li))
        h.remove()
        for name, m in zip(step, mods):
            W = m.weight.data.float()
            q, _ = quantize(W, cov, damping=a.damping, codebook=a.codebook)
            D = w3.dequantize(q)
            N = w3.dequantize(w3.pack(W, codebook=a.codebook, fit_scales=True))
            base = (W @ cov * W).sum()
            err = lambda A: ((W - A) @ cov * (W - A)).sum().div(base).item()
            errs[name] = dict(gptq=err(D), nearest=err(N), weight=((W - D).norm() / W.norm()).item())
            m.weight.data.copy_(D.to(m.weight.dtype))
            packed[name] = q
            del W, D, N
        del cov
    with torch.no_grad():
        for i, x in enumerate(hidden):
            x = x.to(dev)
            hidden[i] = layer(x, **layer_inputs(x, li)).cpu()
    tensors = {}
    for name, q in packed.items():
        p = f"model.language_model.layers.{li}.{name}"
        tensors[p + ".planes"] = q.planes.view(torch.int32).contiguous().cpu()
        tensors[p + ".scales"] = q.scales.contiguous().cpu()
        tensors[p + ".row_scale"] = q.row_scale.contiguous().cpu()
    save_file(tensors, f"{a.out}/w3/layer_{li:02d}.safetensors")
    report["layers"][li] = errs
    json.dump(report, open(f"{a.out}/report.json", "w"), indent=1)
    worst = max(errs.items(), key=lambda kv: kv[1]["gptq"])
    log(f"layer {li}: mean output error gptq {sum(e['gptq'] for e in errs.values()) / len(errs):.4f} "
        f"nearest {sum(e['nearest'] for e in errs.values()) / len(errs):.4f}; worst {worst[0]} {worst[1]['gptq']:.4f}")

if a.dequantized:
    dst = f"{a.out}/bf16"; os.makedirs(dst, exist_ok=True)
    for f in os.listdir(a.model):
        if not f.endswith(".safetensors") and os.path.isfile(f"{a.model}/{f}"):
            shutil.copy(f"{a.model}/{f}", dst)
    sd = {k: v for k, v in model.state_dict().items()}
    for f in sorted(glob.glob(f"{a.model}/*.safetensors")):
        shard = load_file(f)
        save_file({k: (sd[k].cpu().contiguous() if k in sd else v) for k, v in shard.items()}, f"{dst}/{os.path.basename(f)}",
                  metadata={"format": "pt"})
    log("wrote", dst)
log("done")
