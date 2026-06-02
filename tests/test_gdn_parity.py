"""GDN correctness: chunked prefill must equal step-by-step recurrent decode."""
import sys, types
# GDN does not need flash_attn; stub it so importing the package never requires it.
if "flash_attn" not in sys.modules:
    fa = types.ModuleType("flash_attn")
    fa.flash_attn_varlen_func = fa.flash_attn_with_kvcache = None
    sys.modules["flash_attn"] = fa

import torch
import nanovllm.layers.gated_deltanet as gdn_mod
from nanovllm.layers.gated_deltanet import GatedDeltaNet
from nanovllm.utils.context import set_context, reset_context


class Cfg:
    hidden_size = 1024
    linear_num_value_heads = 16
    linear_num_key_heads = 16
    linear_key_head_dim = 128
    linear_value_head_dim = 128
    linear_conv_kernel_dim = 4
    rms_norm_eps = 1e-6


def main():
    torch.manual_seed(0)
    dev, dtype = "cuda", torch.float32
    cfg = Cfg()
    layer = GatedDeltaNet(cfg, 0).to(dev, dtype)
    # realistic decay params
    with torch.no_grad():
        layer.A_log.copy_(torch.rand(cfg.linear_num_value_heads, device=dev).mul(16).clamp_min(1e-3).log())
        layer.dt_bias.uniform_(-2, 0)

    T = 48
    hidden = torch.randn(T, cfg.hidden_size, device=dev, dtype=dtype)

    # --- prefill (chunked scan), stateless ---
    set_context(is_prefill=True, cu_seqlens_q=torch.tensor([0, T], dtype=torch.int32, device=dev))
    out_prefill = layer(hidden)
    reset_context()

    # --- step-by-step recurrent decode, one token at a time, from zero state ---
    # force the explicit conv fallback so the conv math is reasoned/verified here
    saved = gdn_mod.causal_conv1d_update
    gdn_mod.causal_conv1d_update = None
    try:
        conv_dim = layer.conv_dim
        layer.conv_cache = torch.zeros(1, conv_dim, cfg.linear_conv_kernel_dim - 1, device=dev, dtype=dtype)
        layer.recurrent_cache = torch.zeros(
            1, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim,
            device=dev, dtype=torch.float32,
        )
        slots = torch.tensor([0], dtype=torch.int32, device=dev)
        outs = []
        for t in range(T):
            set_context(is_prefill=False, state_slots=slots)
            outs.append(layer(hidden[t:t+1]))
            reset_context()
        out_decode = torch.cat(outs, dim=0)
    finally:
        gdn_mod.causal_conv1d_update = saved

    diff = (out_prefill - out_decode).abs()
    rel = (diff / (out_prefill.abs() + 1e-4)).mean().item()
    print(f"shapes        : prefill {tuple(out_prefill.shape)}  decode {tuple(out_decode.shape)}")
    print(f"max abs diff  : {diff.max().item():.3e}")
    print(f"mean rel diff : {rel:.3e}")
    print(f"finite        : {torch.isfinite(out_prefill).all().item()} / {torch.isfinite(out_decode).all().item()}")
    ok = torch.allclose(out_prefill, out_decode, atol=2e-3, rtol=2e-3)
    print("PARITY        :", "OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
