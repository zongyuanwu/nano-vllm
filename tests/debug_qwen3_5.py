"""Localize the numerical bug: per-layer hidden norms + top logits on a real prompt."""
import sys, os, types
import torch
import torch.nn.functional as F

# SDPA stub (prefill only needed here)
def varlen(q, k, v, max_seqlen_q, cu_seqlens_q, max_seqlen_k, cu_seqlens_k, softmax_scale, causal=True, block_table=None, **kw):
    cu = cu_seqlens_q.tolist(); rep = q.shape[1] // k.shape[1]; outs = []
    for i in range(len(cu) - 1):
        s, e = cu[i], cu[i + 1]
        qi = q[s:e].transpose(0, 1).unsqueeze(0).float(); ki = k[s:e].transpose(0, 1).unsqueeze(0).float(); vi = v[s:e].transpose(0, 1).unsqueeze(0).float()
        if rep > 1: ki = ki.repeat_interleave(rep, 1); vi = vi.repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(qi, ki, vi, is_causal=causal, scale=softmax_scale)
        outs.append(o.squeeze(0).transpose(0, 1).to(q.dtype))
    return torch.cat(outs, 0)
fa = types.ModuleType("flash_attn"); fa.flash_attn_varlen_func = varlen; fa.flash_attn_with_kvcache = None
sys.modules["flash_attn"] = fa

from transformers import AutoTokenizer
from nanovllm.config import Config
from nanovllm.models import get_model_cls
from nanovllm.utils.loader import load_model
from nanovllm.utils.context import set_context, reset_context

MODEL = os.path.expanduser("../models/Qwen3.5-0.8B")


def main():
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    cfg = Config(MODEL); hf = cfg.hf_config
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = get_model_cls(cfg.architecture)(hf).eval()
    load_model(model, MODEL)

    msgs = [{"role": "user", "content": "What is the capital of France?"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    print("prompt tokens:", len(ids), "->", ids[:12], "...")
    input_ids = torch.tensor(ids, dtype=torch.int64)
    positions = torch.arange(len(ids), dtype=torch.int64)
    cu = torch.tensor([0, len(ids)], dtype=torch.int32)
    set_context(is_prefill=True, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=len(ids), max_seqlen_k=len(ids))

    lm = model.model.language_model
    with torch.inference_mode():
        h = lm.embed_tokens(input_ids); print(f"embed         norm/tok={h.float().norm(dim=-1).mean():.2f}")
        residual = None
        for i, layer in enumerate(lm.layers):
            h, residual = layer(positions, h, residual)
            kind = "lin" if layer.is_linear else "FULL"
            print(f"layer {i:2d} {kind} norm/tok={h.float().norm(dim=-1).mean():8.2f} max={h.float().abs().max():8.2f}")
        h, _ = lm.norm(h, residual)
        logits = model.compute_logits(h)
    reset_context()
    print("final logits last-tok: min/max/mean", float(logits.min()), float(logits.max()), float(logits.float().mean()))
    top = logits[-1].float().topk(10)
    for v, idx in zip(top.values.tolist(), top.indices.tolist()):
        print(f"   {idx:7d} {v:8.2f}  {tok.decode([idx])!r}")


if __name__ == "__main__":
    main()
