"""Greedy parity: nano-vllm vs vLLM reference (run tests/ref_vllm.py first)."""
import os, json, sys

REF = os.path.expanduser("~/.tmp_triton/qwen3_5_ref.json")


def main():
    with open(REF) as f:
        ref = json.load(f)

    from nanovllm import LLM, SamplingParams
    model = os.path.expanduser("../models/Qwen3.5-0.8B")
    llm = LLM(model, enforce_eager=True, max_model_len=2048,
              gpu_memory_utilization=0.45, max_num_seqs=8)
    sp = SamplingParams(temperature=1e-6, max_tokens=32)    # near-greedy (deterministic)

    prompts = [r["input_ids"] for r in ref]
    outs = llm.generate(prompts, sp)

    total_match = total = 0
    for r, o in zip(ref, outs):
        ours = o["token_ids"]
        theirs = r["out_ids"]
        n = min(len(ours), len(theirs))
        m = 0
        for a, b in zip(ours, theirs):
            if a != b:
                break
            m += 1
        total_match += m; total += n
        print("PROMPT:", r["prompt"])
        print("  vLLM :", repr(r["text"]))
        print("  ours :", repr(o["text"]))
        print(f"  greedy token match: {m}/{n}")
        print("-" * 60)
    print(f"OVERALL greedy-prefix match: {total_match}/{total}")


if __name__ == "__main__":
    main()
