"""Reference greedy generations from vLLM (authoritative qwen3_5 impl) -> JSON."""
import os, json
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = os.path.expanduser("../models/Qwen3.5-0.8B")
OUT = os.path.expanduser("~/.tmp_triton/qwen3_5_ref.json")

PROMPTS = [
    "What is the capital of France?",
    "What is 2 + 2?",
    "Name three primary colors.",
    "Write one sentence about the sun.",
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    token_prompts = [
        tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True)
        for p in PROMPTS
    ]
    llm = LLM(model=MODEL, max_model_len=2048, gpu_memory_utilization=0.45,
              enforce_eager=True, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=32)
    outs = llm.generate({"prompt_token_ids": tp} for tp in token_prompts) if False else \
        llm.generate(prompts=[{"prompt_token_ids": tp} for tp in token_prompts], sampling_params=sp)
    data = []
    for p, tp, o in zip(PROMPTS, token_prompts, outs):
        ids = list(o.outputs[0].token_ids)
        data.append({"prompt": p, "input_ids": tp, "out_ids": ids, "text": o.outputs[0].text})
        print("PROMPT:", p)
        print("VLLM  :", repr(o.outputs[0].text))
        print("-" * 60)
    with open(OUT, "w") as f:
        json.dump(data, f)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
