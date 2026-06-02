"""End-to-end Qwen3.5-0.8B generation through the real LLMEngine.

Uses SDPA reference stubs for the flash-attn kernels when flash_attn is unavailable,
so the full scheduler / dual-cache / GDN-state pipeline can be validated regardless
of the flash-attn build. When flash_attn is installed it is used directly.
"""
import sys, os, types
import torch
import torch.nn.functional as F


def _install_flash_attn_stub():
    try:
        import flash_attn  # noqa: F401
        print("[using real flash_attn]")
        return
    except Exception:
        pass

    def varlen(q, k, v, max_seqlen_q, cu_seqlens_q, max_seqlen_k, cu_seqlens_k,
               softmax_scale, causal=True, block_table=None, **kw):
        cu = cu_seqlens_q.tolist()
        rep = q.shape[1] // k.shape[1]
        outs = []
        for i in range(len(cu) - 1):
            s, e = cu[i], cu[i + 1]
            qi = q[s:e].transpose(0, 1).unsqueeze(0).float()
            ki = k[s:e].transpose(0, 1).unsqueeze(0).float()
            vi = v[s:e].transpose(0, 1).unsqueeze(0).float()
            if rep > 1:
                ki = ki.repeat_interleave(rep, 1); vi = vi.repeat_interleave(rep, 1)
            o = F.scaled_dot_product_attention(qi, ki, vi, is_causal=causal, scale=softmax_scale)
            outs.append(o.squeeze(0).transpose(0, 1).to(q.dtype))
        return torch.cat(outs, 0)

    def with_kvcache(q, k_cache, v_cache, cache_seqlens=None, block_table=None,
                     softmax_scale=None, causal=True, **kw):
        # q: [B, 1, Hq, D]; *_cache: [num_blocks, block_size, Hkv, D]
        B, _, Hq, D = q.shape
        bs, Hkv = k_cache.shape[1], k_cache.shape[2]
        rep = Hq // Hkv
        outs = []
        for i in range(B):
            L = int(cache_seqlens[i])
            nblk = (L + bs - 1) // bs
            blocks = block_table[i, :nblk].tolist()
            ks = torch.cat([k_cache[b] for b in blocks], dim=0)[:L]
            vs = torch.cat([v_cache[b] for b in blocks], dim=0)[:L]
            qi = q[i].transpose(0, 1).unsqueeze(0).float()       # [1, Hq, 1, D]
            ki = ks.transpose(0, 1).unsqueeze(0).float()         # [1, Hkv, L, D]
            vi = vs.transpose(0, 1).unsqueeze(0).float()
            if rep > 1:
                ki = ki.repeat_interleave(rep, 1); vi = vi.repeat_interleave(rep, 1)
            o = F.scaled_dot_product_attention(qi, ki, vi, scale=softmax_scale)
            outs.append(o.squeeze(0).transpose(0, 1))            # [1, Hq, D]
        return torch.stack(outs, 0).to(q.dtype)                  # [B, 1, Hq, D]

    fa = types.ModuleType("flash_attn")
    fa.flash_attn_varlen_func = varlen
    fa.flash_attn_with_kvcache = with_kvcache
    sys.modules["flash_attn"] = fa
    print("[using SDPA stub for flash_attn]")


def main():
    _install_flash_attn_stub()
    from nanovllm import LLM, SamplingParams

    model = os.path.expanduser("../models/Qwen3.5-0.8B")
    llm = LLM(model, enforce_eager=True, max_model_len=2048,
              gpu_memory_utilization=0.4, max_num_seqs=8)

    prompts = ["The capital of France is", "Q: What is 2 + 2?\nA:"]
    sp = SamplingParams(temperature=0.6, max_tokens=24)
    outs = llm.generate(prompts, sp)
    for p, o in zip(prompts, outs):
        print("PROMPT :", repr(p))
        print("OUTPUT :", repr(o["text"]))
        print("-" * 60)


if __name__ == "__main__":
    main()
