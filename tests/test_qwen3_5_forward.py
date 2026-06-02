"""Phase 2 end-to-end-ish: load real Qwen3.5-0.8B weights and run a prefill forward."""
import sys, glob, os, types
import torch
import torch.nn.functional as F

# Until flash-attn finishes building, provide an SDPA-based varlen stub so we can
# validate the model wiring/weights/forward independently of the kernel build.
if "flash_attn" not in sys.modules:
    try:
        import flash_attn  # noqa: F401
    except Exception:
        def _varlen(q, k, v, max_seqlen_q, cu_seqlens_q, max_seqlen_k, cu_seqlens_k,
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
        fa = types.ModuleType("flash_attn")
        fa.flash_attn_varlen_func = _varlen
        fa.flash_attn_with_kvcache = None
        sys.modules["flash_attn"] = fa
        print("[using SDPA stub for flash_attn]")

from safetensors import safe_open

from nanovllm.config import Config
from nanovllm.models import get_model_cls
from nanovllm.utils.loader import load_model
from nanovllm.utils.context import set_context, reset_context

MODEL = os.path.expanduser("../models/Qwen3.5-0.8B")


def main():
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    cfg = Config(MODEL)
    hf = cfg.hf_config
    model = get_model_cls(cfg.architecture)(hf)
    model.eval()

    # --- weight coverage check ---
    model_params = {n for n, _ in model.named_parameters()}
    skip = getattr(model, "skip_substrings", ())
    ckpt = set()
    for fpath in glob.glob(os.path.join(MODEL, "*.safetensors")):
        with safe_open(fpath, "pt", "cpu") as f:
            ckpt |= {k for k in f.keys() if not any(s in k for s in skip)}
    extra = ckpt - model_params               # in checkpoint, no param -> loader would crash
    missing = model_params - ckpt             # param with no checkpoint weight (tied lm_head ok)
    print("checkpoint tensors (text):", len(ckpt))
    print("model params             :", len(model_params))
    print("extra (ckpt w/o param)   :", sorted(extra)[:8])
    print("missing (param w/o ckpt) :", sorted(missing)[:8])
    assert not extra, f"checkpoint weights with no matching param: {sorted(extra)[:5]}"

    load_model(model, MODEL)
    print("load_model               : OK")

    # --- prefill forward on a single sequence ---
    T = 16
    input_ids = torch.arange(1, T + 1, dtype=torch.int64)
    positions = torch.arange(T, dtype=torch.int64)
    cu = torch.tensor([0, T], dtype=torch.int32)
    set_context(is_prefill=True, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=T, max_seqlen_k=T)
    with torch.inference_mode():
        hidden = model(input_ids, positions)
        logits = model.compute_logits(hidden)
    reset_context()

    print("hidden shape             :", tuple(hidden.shape))
    # compute_logits slices to the last token per sequence (1 seq here)
    print("logits shape             :", tuple(logits.shape), "(vocab", hf.vocab_size, ")")
    print("logits finite            :", torch.isfinite(logits).all().item())
    print("argmax(last token)       :", logits[-1].argmax(-1).item())
    ok = logits.shape == (1, hf.vocab_size) and torch.isfinite(logits).all().item()
    print("FORWARD                  :", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
