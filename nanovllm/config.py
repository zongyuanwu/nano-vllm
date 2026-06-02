import os
import json
from dataclasses import dataclass

import torch
from transformers import AutoConfig


_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "half": torch.float16,
    "float": torch.float32,
}


class DictConfig:
    """Attribute-access config built straight from config.json, for models the
    installed transformers does not recognize yet (e.g. qwen3_5)."""

    def __init__(self, data: dict):
        for k, v in data.items():
            setattr(self, k, DictConfig(v) if isinstance(v, dict) else v)
        dtype = getattr(self, "dtype", getattr(self, "torch_dtype", None))
        if isinstance(dtype, str):
            self.dtype = _DTYPE_MAP.get(dtype, torch.bfloat16)


def load_hf_config(model: str):
    try:
        return AutoConfig.from_pretrained(model)
    except ValueError:
        # transformers does not know this model_type yet; parse config.json directly
        with open(os.path.join(model, "config.json")) as f:
            return DictConfig(json.load(f))


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    architecture: str = ""
    enable_prefix_cache: bool = True

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        hf_config = load_hf_config(self.model)
        self.architecture = hf_config.architectures[0]
        # VLM / nested configs (e.g. qwen3_5) keep the LM hyperparams under text_config
        if hasattr(hf_config, "text_config"):
            hf_config = hf_config.text_config
        self.hf_config = hf_config
        if "linear_attention" in getattr(hf_config, "layer_types", []):
            # GDN recurrent state cannot be reconstructed from cached KV blocks
            self.enable_prefix_cache = False
            # CUDA-graph capture of the linear-attention path is deferred; run eager
            self.enforce_eager = True
        self.max_model_len = min(self.max_model_len, hf_config.max_position_embeddings)
