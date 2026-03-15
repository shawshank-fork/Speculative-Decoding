import torch
from src.draft   import draft_tokens
from src.verify  import verify_tokens
from src.sampler import speculative_sample
from src.models  import device


def speculative_generate(
    tokenizer, draft_model, target_model,
    prompt, max_new_tokens=100, K=5,
    temperature=1.0, verbose=False,
):
    """Full speculative decoding loop.

    Returns dict:
        text, accept_rate, target_calls, tokens_gen
    """
    input_ids  = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prompt_len = input_ids.shape[1]

    total_draft   = 0
    total_accepted= 0
    target_calls  = 0

    while (input_ids.shape[1] - prompt_len) < max_new_tokens:

        # 1. Draft: K tokens from small model
        draft_ids, draft_probs = draft_tokens(
            draft_model, input_ids, K=K, temperature=temperature
        )
        total_draft += K

        # 2. Verify: 1 parallel pass through large model
        target_probs = verify_tokens(
            target_model, input_ids, draft_ids, temperature=temperature
        )
        target_calls += 1

        # 3. Accept / reject
        accepted, n = speculative_sample(draft_ids, draft_probs, target_probs)
        total_accepted += n

        if verbose:
            print(f"  Round: {n}/{K} accepted → {tokenizer.decode(accepted)!r}")

        # 4. Append to context
        input_ids = torch.cat(
            [input_ids, torch.tensor([accepted], device=device)], dim=1
        )

    output_ids = input_ids[0][prompt_len:]
    return {
        "text"        : tokenizer.decode(output_ids, skip_special_tokens=True),
        "accept_rate" : total_accepted / (total_draft + 1e-8),
        "target_calls": target_calls,
        "tokens_gen"  : input_ids.shape[1] - prompt_len,
    }