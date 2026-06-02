import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import GemmaRMSNorm as RMSNorm
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.gated_deltanet import GatedDeltaNet
from nanovllm.utils.context import get_context


class Qwen3_5Attention(nn.Module):
    """Gated GQA attention with q/k head-norm and partial RoPE."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        bias = getattr(config, "attention_bias", False)

        # q_proj is double width: per head [query | gate]
        self.q_proj = nn.Linear(hidden_size, self.q_size * 2, bias=bias)
        self.k_proj = nn.Linear(hidden_size, self.kv_size, bias=bias)
        self.v_proj = nn.Linear(hidden_size, self.kv_size, bias=bias)
        self.o_proj = nn.Linear(self.q_size, hidden_size, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        rope = config.rope_parameters
        rope_theta = getattr(rope, "rope_theta", 10000.0)
        partial = getattr(rope, "partial_rotary_factor", 1.0)
        rotary_dim = int(self.head_dim * partial)
        self.rotary_emb = get_rope(self.head_dim, rotary_dim, config.max_position_embeddings, rope_theta)
        self.attn = Attention(self.num_heads, self.head_dim, self.head_dim ** -0.5, self.num_kv_heads)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        n = hidden_states.shape[0]
        q, gate = self.q_proj(hidden_states).view(n, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        q = self.q_norm(q)
        k = self.k_norm(self.k_proj(hidden_states).view(n, self.num_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(n, self.num_kv_heads, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v).reshape(n, self.q_size)
        o = o * torch.sigmoid(gate.reshape(n, self.q_size))
        return self.o_proj(o)


class Qwen3_5MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.hidden_act == "silu"
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5DecoderLayer(nn.Module):

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.is_linear = config.layer_types[layer_idx] == "linear_attention"
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, residual):
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if self.is_linear:
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3_5TextModel(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3_5Model(nn.Module):
    # matches checkpoint nesting: model.language_model.*
    def __init__(self, config):
        super().__init__()
        self.language_model = Qwen3_5TextModel(config)


class Qwen3_5ForCausalLM(nn.Module):
    # weights under these prefixes belong to the vision tower / MTP head — skipped in text-only mode
    skip_substrings = ("visual", "mtp.")
    packed_modules_mapping = {}

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Qwen3_5Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def forward(self, input_ids, positions):
        return self.model.language_model(input_ids, positions)

    def compute_logits(self, hidden_states):
        context = get_context()
        if context.is_prefill and context.cu_seqlens_q is not None:
            hidden_states = hidden_states[context.cu_seqlens_q[1:] - 1]    # last token per seq
        return self.lm_head(hidden_states)
