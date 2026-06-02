# Plan: Qwen3.5 (text-only) support in nano-vllm

Status: proposal. Target model verified against `../models/Qwen3.5-0.8B`.

## 0. Scope

Add inference support for the **language model** of `Qwen3_5ForConditionalGeneration`
(`model_type: qwen3_5`). The 0.8B checkpoint is a vision-language model, but the
weights split cleanly into `model.language_model.*` (the LLM) and `model.visual.*`
(a ViT). This plan covers **text-only** generation — load `language_model` + tied
`lm_head`, ignore the vision tower, MTP head, and (absent at this size) MoE.

Deferred to later milestones: vision tower, MTP / speculative decode, MoE, CUDA
graphs for the linear-attention path.

## 1. Architecture (ground truth from config.json + weight shapes)

LLM core ≈ **Qwen3-Next, dense**. 24 layers, repeating `3× linear → 1× full`
(`full_attention_interval=4`), full-attention layers at indices 3,7,11,15,19,23.

Shared per layer: `input_layernorm`, `post_attention_layernorm` (RMSNorm, eps 1e-6),
dense SiLU MLP (`gate/up/down_proj`, intermediate 3584). hidden 1024, vocab 248320,
tied embeddings, dtype bf16.

**Full attention (gated GQA), 6 layers** — verified shapes:
- `q_proj [4096,1024]` = 8 heads × 256 **× 2** → query (2048) **+ output gate (2048)**, `attn_output_gate=true`.
- `k_proj/v_proj [512,1024]` = 2 KV heads × 256. GQA 8/2, `head_dim=256`.
- `o_proj [1024,2048]`. `q_norm/k_norm [256]` RMSNorm over head_dim.
- **Partial RoPE**: `partial_rotary_factor=0.25` → rotate first **64** of 256 dims.
  `rope_theta=1e7`. mRoPE (`mrope_section=[11,11,10]`) is multimodal-only; for
  text all three position channels are equal so it reduces to standard RoPE.

**Linear attention = Gated DeltaNet (Mamba2-style), 18 layers** — verified shapes:
- `in_proj_qkv [6144,1024]` → q,k,v each 16 heads × 128 (`linear_num_*_heads=16`,
  `linear_*_head_dim=128`). 6144 = 3 × 2048.
- `conv1d [6144,1,4]` depthwise causal conv (kernel `linear_conv_kernel_dim=4`)
  over the concatenated qkv, followed by SiLU.
- `in_proj_a [16,1024]`, `in_proj_b [16,1024]` → per-head decay input / β (write strength).
- `A_log [16]`, `dt_bias [16]` → per-head SSM decay params, **state in fp32** (`mamba_ssm_dtype`).
- `in_proj_z [2048,1024]` → output gate; `norm.weight [128]` gated RMSNorm over value head dim.
- `out_proj [1024,2048]`.

This matches HF `Qwen3NextGatedDeltaNet` and vLLM's Qwen3-Next layer — use both as
reference implementations rather than deriving kernels from scratch.

## 2. Key design decisions / constraints

1. **Two cache types.** Only the 6 full-attention layers use the existing paged KV
   cache. The 18 linear layers carry **fixed-size per-sequence recurrent + conv
   state** (size independent of sequence length), managed in a separate pool with
   one slot per active sequence.
2. **Prefix caching OFF for v1.** Cross-sequence KV reuse (`BlockManager` hash
   reuse → `num_cached_tokens > 0`) cannot reconstruct the GDN recurrent state, so
   it would silently corrupt linear layers. Disable it globally for this model.
   (Chunked prefill *within* one sequence is fine — see below.)
3. **Chunked prefill stays ON and drives state persistence.** A long prompt is
   prefilled in chunks; the GDN layer must persist its recurrent state between
   chunks of the same sequence. The forward decides init-vs-continue from
   `num_cached_tokens == 0`.
4. **Preemption = recompute.** The scheduler already preempts by deallocating and
   re-prefilling from scratch. That works for GDN: free the state slot on preempt,
   reallocate + rebuild on re-prefill. No state swap needed.
5. **Eager first.** Get correctness with `enforce_eager=True`; defer CUDA-graph
   capture of the linear path.
6. **New deps:** `flash-linear-attention` (`fla`) and `causal-conv1d` for the GDN
   kernels (chunked scan, recurrent step, conv update).

---

## Phase 1 — Architecture dispatch + config plumbing

Goal: select the model class from `config.architectures`, and read the nested
`text_config`. No behavior change for existing Qwen3.

### 1a. `nanovllm/config.py`
The hf_config for qwen3_5 is nested. Surface `text_config` as the working config and
disable prefix caching for hybrid models.

```diff
     def __post_init__(self):
         assert os.path.isdir(self.model)
         assert self.kvcache_block_size % 256 == 0
         assert 1 <= self.tensor_parallel_size <= 8
         self.hf_config = AutoConfig.from_pretrained(self.model)
-        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
+        # VLM/nested configs (e.g. qwen3_5) keep LM hyperparams under text_config
+        if hasattr(self.hf_config, "text_config"):
+            self.hf_config = self.hf_config.text_config
+        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
```
Add a field `enable_prefix_cache: bool = True`; set it False when
`getattr(hf_config, "layer_types", None)` contains `"linear_attention"`.

### 1b. New `nanovllm/models/__init__.py` — registry
```python
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.qwen3_5 import Qwen3_5ForCausalLM

MODEL_REGISTRY = {
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
    "Qwen3_5ForConditionalGeneration": Qwen3_5ForCausalLM,  # text-only subset
}

def get_model_cls(hf_config):
    arch = hf_config.architectures[0]
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"unsupported architecture: {arch}")
    return MODEL_REGISTRY[arch]
```
Note `architectures` lives on the *outer* config; read it before unwrapping
`text_config`, or stash it onto the inner config in 1a.

### 1c. `nanovllm/engine/model_runner.py`
```diff
-from nanovllm.models.qwen3 import Qwen3ForCausalLM
+from nanovllm.models import get_model_cls
...
-        self.model = Qwen3ForCausalLM(hf_config)
+        self.model = get_model_cls(config.outer_hf_config)(hf_config)
```

**Checkpoint:** `Qwen3-0.6B` still loads and generates identically.

---

## Phase 2 — New layers

### 2a. Partial RoPE — `nanovllm/layers/rotary_embedding.py`
Relax the `rotary_dim == head_size` assumption; rotate only the first `rotary_dim`
dims and pass the rest through.

```diff
-    assert rotary_dim == head_size
+    self.rotary_dim = rotary_dim   # may be < head_size (partial rotary)
...
 def forward(self, positions, query, key):
     cos_sin = self.cos_sin_cache[positions]
     cos, sin = cos_sin.chunk(2, dim=-1)
-    query = apply_rotary_emb(query, cos, sin)
-    key = apply_rotary_emb(key, cos, sin)
+    q_rot, q_pass = query[..., :self.rotary_dim], query[..., self.rotary_dim:]
+    k_rot, k_pass = key[..., :self.rotary_dim], key[..., self.rotary_dim:]
+    q_rot = apply_rotary_emb(q_rot, cos, sin)
+    k_rot = apply_rotary_emb(k_rot, cos, sin)
+    query = torch.cat((q_rot, q_pass), dim=-1)
+    key = torch.cat((k_rot, k_pass), dim=-1)
     return query, key
```
`get_rope(head_size=256, rotary_dim=64, max_position, base=1e7)`. (mRoPE deferred —
standard positions are correct for text-only.)

### 2b. Gated full attention — in `models/qwen3_5.py`
Like current `Qwen3Attention` but:
- `q_proj` width = `2 × num_heads × head_dim`; split output into `q` and `gate`.
- After attention, before `o_proj`: `o = o * silu(gate)` (gated output).
- q/k RMSNorm on head_dim (same as Qwen3), partial RoPE from 2a.
- `qkv_bias=False`. Reuse `QKVParallelLinear` for k/v; q+gate via a column-parallel
  linear of width `2*q_size`, or a dedicated `q_proj`. (Keep q/gate separate from
  the GQA QKV pack for clarity.)

### 2c. Gated DeltaNet — new `nanovllm/layers/gated_deltanet.py`
The core new layer. Structure (follow HF `Qwen3NextGatedDeltaNet` for exact math):

```
mixed = in_proj_qkv(x)                       # [T, 6144]
mixed = causal_conv1d(mixed, conv1d.weight)  # depthwise, kernel 4
mixed = silu(mixed)
q, k, v = split(mixed, 3, -1)                # each [T, 16, 128]
q, k = l2norm(q), l2norm(k)                  # per-head
a    = in_proj_a(x)                          # [T, 16]
beta = in_proj_b(x).sigmoid()               # [T, 16]
g    = -exp(A_log) * softplus(a + dt_bias)   # per-head decay, fp32
z    = in_proj_z(x)                          # [T, 2048] output gate

# prefill: chunked scan; decode: single recurrent step
o, new_state = gated_delta_rule(q, k, v, g, beta,
                                initial_state=state_in, ...)
o = gated_rmsnorm(o, z, norm.weight)         # gate by silu(z)
return out_proj(o.flatten(-2))               # [T, 1024]
```
Kernels:
- prefill: `fla.ops.chunk_gated_delta_rule(...)` returning final state.
- decode: `fla.ops.fused_recurrent_gated_delta_rule(...)` (single step, in/out state).
- conv: `causal_conv1d_fn` (prefill) / `causal_conv1d_update` (decode), reading and
  writing the per-sequence conv state.

The layer reads `state_in` and which rows are "new sequences" from the `Context`
(Phase 4), and writes updated state back into the pool slots.

TP note: 16 heads shard cleanly; conv1d and projections shard on the head/channel
dim. For v1, validate at `tensor_parallel_size=1` first.

### 2d. Assemble `nanovllm/models/qwen3_5.py`
- `Qwen3_5DecoderLayer`: picks `GatedDeltaNet` or `GatedFullAttention` by
  `config.layer_types[layer_idx]`; same pre/post RMSNorm + residual flow and dense
  MLP as today's `Qwen3DecoderLayer`.
- `Qwen3_5Model` / `Qwen3_5ForCausalLM`: mirror the Qwen3 versions.
- `packed_modules_mapping`: gate/up packing for MLP; full-attn q/k/v are **separate
  tensors** in this checkpoint (`q_proj/k_proj/v_proj`), so either keep them
  unpacked or add a qkv pack mapping. GDN `in_proj_*` are separate — no packing.
- Loader must **strip the `model.language_model.` prefix** and **skip** `model.visual.*`,
  `mtp.*` (Phase 3 loader change).

---

## Phase 3 — Dual cache / state management

### 3a. Linear-state pool — new `nanovllm/engine/state_manager.py`
Pre-allocate, sized to `max_num_seqs`:
- `conv_state`:      `[n_linear_layers, max_num_seqs, conv_dim=6144, kernel-1=3]`
- `recurrent_state`: `[n_linear_layers, max_num_seqs, 16, 128, 128]` fp32

A free-list of slot ids `0..max_num_seqs-1`. `acquire(seq) -> slot`, `release(seq)`.
Memory note: recurrent state is ~1 MB/layer/seq → ~18 MB/seq → may bound
`max_num_seqs`; document and let it be tuned.

### 3b. `model_runner.allocate_kv_cache` — count only full-attention layers
```diff
-        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * itemsize
+        n_full = sum(t == "full_attention" for t in getattr(hf_config, "layer_types",
+                     ["full_attention"] * hf_config.num_hidden_layers))
+        block_bytes = 2 * n_full * self.block_size * num_kv_heads * head_dim * itemsize
...
-        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, num_blocks, ...)
+        self.kv_cache = torch.empty(2, n_full, num_blocks, ...)
...
-        for module in self.model.modules():
-            if hasattr(module, "k_cache") ...:
-                module.k_cache = self.kv_cache[0, layer_id]; layer_id += 1
+        # attach KV only to full-attention Attention modules (layer_id over full layers),
+        # and bind GDN modules to their state-pool slices (layer_id over linear layers)
```
Build the state pool here too (after KV sizing, from remaining free memory).

### 3c. `Sequence` — carry a state slot
Add `self.state_slot: int | None = None`; include in `__getstate__/__setstate__` so
TP workers see it.

### 3d. `BlockManager` / `Scheduler`
- On admit/allocate: `state_slot = state_manager.acquire(seq)`.
- On `deallocate` (finish **and** preempt): `state_manager.release(seq)`.
- When `config.enable_prefix_cache` is False: force `can_allocate` to return 0
  cached blocks and `allocate` to skip hash reuse (every prefill starts at token 0).

---

## Phase 4 — Context + runner wiring

### 4a. `nanovllm/utils/context.py`
Add fields: `state_slots: torch.Tensor | None`, `state_is_new: torch.Tensor | None`
(bool per seq: `num_cached_tokens == 0`), plus the cu_seqlens already present (GDN
prefill needs per-sequence boundaries).

### 4b. `model_runner.prepare_prefill` / `prepare_decode`
Populate `state_slots` (gathered from `seq.state_slot`) and `state_is_new`. GDN reads
these via `get_context()` exactly as `Attention` reads `slot_mapping` today. Decode
passes single-token slots; prefill passes cu_seqlens for the chunked scan.

**Checkpoint (end of P2–P4):** with `enforce_eager=True`, `tensor_parallel_size=1`,
prefix cache off — generate from Qwen3.5-0.8B and match HF `transformers`
greedy output token-for-token on a few prompts (see Phase 5).

---

## Phase 5 — Validation

1. **Layer parity:** unit-test `GatedDeltaNet` and `GatedFullAttention` against HF
   `modeling_qwen3_5`/`qwen3_next` module outputs on random input (atol ~1e-2 bf16).
2. **End-to-end greedy parity:** `temperature=0`, compare nano-vllm vs HF
   `model.generate` for ~10 prompts; require identical token ids.
3. **Chunked-prefill parity:** force a small `max_num_batched_tokens` so a long
   prompt is chunked; output must be unchanged vs unchunked (proves GDN state
   persists across chunks).
4. **Batch/decode:** multi-sequence batch with varied lengths; check no
   cross-sequence state bleed (state slots correct).
5. `bench.py` smoke for throughput sanity.

---

## Phase 6 — Deferred milestones (separate efforts)

- **CUDA graphs** for the linear path: capture with static state-pool pointers; until
  then `enforce_eager=True` is required for qwen3_5.
- **Tensor parallelism** validation/sharding for GDN (heads + conv channels).
- **Vision tower**: ViT in `model.visual.*`, image/video preprocessing,
  `image_token_id`/`video_token_id` splicing into embeddings, full mRoPE positions.
- **MTP / speculative decoding** (`mtp.*`).
- **MoE** for larger Qwen3.5 sizes (router + experts + expert-aware loader).
- **Prefix caching** for hybrid models (requires storing/replaying GDN state — hard).

---

## Dependencies to add
- `flash-linear-attention` (`fla`) — gated delta rule kernels.
- `causal-conv1d` — short causal conv (prefill + decode update).
- `transformers` ≥ version defining `qwen3_5` (checkpoint says `4.57.0.dev0`).

## Primary risks
1. **GDN kernel correctness** (decay sign/scale, l2norm placement, β gating) — the
   most likely source of subtle wrong-output bugs. Mitigate with Phase 5.1 parity.
2. **State persistence across chunked prefill** — off-by-one between
   `num_cached_tokens` and the scan's state continuation.
3. **State-slot lifecycle** under preemption (double-free / leak) — cover with the
   batch test and assertions in `state_manager`.
4. **Memory**: recurrent state forces a lower `max_num_seqs` than a pure-attention
   model of similar size.

## Suggested order of work
P1 (dispatch, safe) → P2c+P2d GDN/model in **eager** → P3 caches → P4 wiring →
P5 parity → then P6 items as needed. Land P1 first as its own PR.
