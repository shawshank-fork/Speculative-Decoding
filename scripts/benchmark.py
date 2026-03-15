import time, sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models   import load_models, device
from src.generate import speculative_generate

PROMPT     = "Explain the theory of relativity in simple terms:"
MAX_TOKENS = 20
N_RUNS     = 1


def baseline(tokenizer, target_model, prompt, max_tokens):
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = target_model.generate(
            ids, max_new_tokens=max_tokens,
            do_sample=True, temperature=1.0,
        )
    return tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


def avg_time(fn, n=N_RUNS):
    times = []
    for _ in range(n):
        t = time.perf_counter(); fn(); times.append(time.perf_counter() - t)
    return sum(times) / len(times)


def main():
    tokenizer, draft_model, target_model = load_models()

    print("Warming up...")
    baseline(tokenizer, target_model, PROMPT, 10)  # CUDA kernel warmup

    print("Running baseline...")
    base_t   = avg_time(lambda: baseline(tokenizer, target_model, PROMPT, MAX_TOKENS))
    base_tps = MAX_TOKENS / base_t

    print(f"\n{'─'*54}")
    print(f"{'Method':<22} {'Accept':>9} {'tok/s':>7} {'Speedup':>8}")
    print(f"{'─'*54}")
    print(f"{'Baseline (no draft)':<22} {'—':>9} {base_tps:>6.1f} {'1.00x':>8}")

    for K in [3, 5, 8]:
        last = {}
        def run(K=K):
            last.update(speculative_generate(
                tokenizer, draft_model, target_model,
                prompt=PROMPT, max_new_tokens=MAX_TOKENS, K=K
            ))
        t    = avg_time(run)
        tps  = MAX_TOKENS / t
        spd  = tps / base_tps
        acc  = last.get("accept_rate", 0)
        print(f"{'Speculative K='+str(K):<22} {acc:>8.1%} {tps:>6.1f} {spd:>7.2f}x")

    print(f"{'─'*54}")
    print("\nScreenshot this table for your LinkedIn post!")


if __name__ == "__main__":
    main()