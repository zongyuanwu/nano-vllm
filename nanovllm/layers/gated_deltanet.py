import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.utils.context import get_context

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
except Exception:    # pragma: no cover - fla optional
    chunk_gated_delta_rule = fused_recurrent_gated_delta_rule = None

try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except Exception:    # pragma: no cover - causal_conv1d optional (decode fast path)
    causal_conv1d_fn = causal_conv1d_update = None


class GatedRMSNorm(nn.Module):
    """RMSNorm gated by silu(z), matching transformers Qwen3NextRMSNormGated."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = self.weight * x.to(dtype)
        x = x * F.silu(gate.float())
        return x.to(dtype)


class GatedDeltaNet(nn.Module):
    """Qwen3.5 Gated DeltaNet (linear attention) layer.

    Ported from transformers `Qwen3NextGatedDeltaNet`, adapted to the qwen3.5
    checkpoint's split projections (`in_proj_qkv/z/a/b`) and nano-vllm's flat,
    context-driven runtime. Recurrent/conv state lives in per-sequence pools
    bound externally (see ModelRunner); empty pools => stateless prefill.
    """

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.head_ratio = self.num_v_heads // self.num_k_heads

        hidden_size = config.hidden_size
        self.in_proj_qkv = nn.Linear(hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, bias=False,
            kernel_size=self.conv_kernel_size, groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = GatedRMSNorm(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

        # per-sequence state pools, bound by ModelRunner.allocate_kv_cache (Phase 3).
        # conv_cache: [max_seqs, conv_dim, conv_kernel_size-1]
        # recurrent_cache: [max_seqs, num_v_heads, head_k_dim, head_v_dim] (fp32)
        self.conv_cache = torch.tensor([])
        self.recurrent_cache = torch.tensor([])

    def _gate(self, hidden_states: torch.Tensor):
        a = self.in_proj_a(hidden_states).float()
        beta = self.in_proj_b(hidden_states).float().sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a + self.dt_bias.float())
        return g, beta

    def _split_heads(self, conv_out: torch.Tensor, length: int):
        q, k, v = conv_out.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.view(1, length, self.num_k_heads, self.head_k_dim)
        k = k.view(1, length, self.num_k_heads, self.head_k_dim)
        v = v.view(1, length, self.num_v_heads, self.head_v_dim)
        if self.head_ratio > 1:
            q = q.repeat_interleave(self.head_ratio, dim=2)
            k = k.repeat_interleave(self.head_ratio, dim=2)
        return q, k, v

    def _out(self, core: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # core: [T, num_v_heads, head_v_dim]; z: [T, value_dim]
        core = self.norm(core.reshape(-1, self.head_v_dim),
                         z.reshape(-1, self.head_v_dim))
        return self.out_proj(core.view(-1, self.value_dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.is_prefill:
            return self._forward_prefill(hidden_states, context)
        return self._forward_decode(hidden_states, context)

    def _forward_prefill(self, hidden_states, context):
        qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states)
        g, beta = self._gate(hidden_states)
        state_slots = getattr(context, "state_slots", None)
        state_is_new = getattr(context, "state_is_new", None)
        use_state = self.recurrent_cache.numel() > 0 and state_slots is not None
        slots = state_slots.tolist() if use_state else None
        news = state_is_new.tolist() if (use_state and state_is_new is not None) else None
        weight = self.conv1d.weight                              # [conv_dim, 1, k]
        pad = self.conv_kernel_size - 1

        cu = context.cu_seqlens_q
        bounds = cu.tolist() if cu is not None else [0, hidden_states.shape[0]]
        outs = []
        for i in range(len(bounds) - 1):
            s, e = bounds[i], bounds[i + 1]
            length = e - s
            seg = qkv[s:e].transpose(0, 1)                       # [conv_dim, L]
            init_state = None
            if use_state and (news is not None and not news[i]):
                slot = slots[i]
                hist = self.conv_cache[slot]                     # carry conv history across chunks
                init_state = self.recurrent_cache[slot].unsqueeze(0)
            else:
                hist = seg.new_zeros(self.conv_dim, pad)
            # causal depthwise conv with explicit left context (no auto-pad): out length == L
            xin = torch.cat([hist, seg], dim=-1).unsqueeze(0)    # [1, conv_dim, pad+L]
            x = F.silu(F.conv1d(xin, weight, groups=self.conv_dim))  # [1, conv_dim, L]
            x = x.squeeze(0).transpose(0, 1)                     # [L, conv_dim]
            q, k, v = self._split_heads(x, length)
            gg = g[s:e].view(1, length, self.num_v_heads)
            bb = beta[s:e].view(1, length, self.num_v_heads)
            core, last = chunk_gated_delta_rule(
                q, k, v, g=gg, beta=bb, initial_state=init_state,
                output_final_state=use_state, use_qk_l2norm_in_kernel=True,
            )
            if use_state:
                slot = slots[i]
                self.recurrent_cache[slot].copy_(last.squeeze(0))
                self.conv_cache[slot].copy_(xin[0, :, -pad:])   # last `pad` raw qkv inputs
            outs.append(core.squeeze(0))
        core = torch.cat(outs, dim=0)
        return self._out(core, z)

    def _forward_decode(self, hidden_states, context):
        assert self.recurrent_cache.numel() > 0, "decode requires bound GDN state pool"
        slots = context.state_slots
        qkv = self.in_proj_qkv(hidden_states)                   # [B, conv_dim]
        z = self.in_proj_z(hidden_states)
        g, beta = self._gate(hidden_states)
        conv_state = self.conv_cache[slots]                     # [B, conv_dim, k-1]
        if causal_conv1d_update is not None:
            qkv = causal_conv1d_update(
                qkv, conv_state, self.conv1d.weight.squeeze(1), self.conv1d.bias, "silu",
            )
        else:
            x = torch.cat([conv_state, qkv.unsqueeze(-1)], dim=-1)   # [B, conv_dim, k]
            self.conv_cache[slots] = x[..., 1:]
            qkv = F.silu((x * self.conv1d.weight.squeeze(1)).sum(-1))
        B = qkv.shape[0]
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.view(B, 1, self.num_k_heads, self.head_k_dim)
        k = k.view(B, 1, self.num_k_heads, self.head_k_dim)
        v = v.view(B, 1, self.num_v_heads, self.head_v_dim)
        if self.head_ratio > 1:
            q = q.repeat_interleave(self.head_ratio, dim=2)
            k = k.repeat_interleave(self.head_ratio, dim=2)
        init_state = self.recurrent_cache[slots]
        core, last = fused_recurrent_gated_delta_rule(
            q, k, v, g=g.view(B, 1, self.num_v_heads), beta=beta.view(B, 1, self.num_v_heads),
            initial_state=init_state, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        self.recurrent_cache[slots] = last
        return self._out(core.reshape(B, self.num_v_heads, self.head_v_dim), z)
