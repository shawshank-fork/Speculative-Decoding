import torch


def speculative_sample(draft_ids, draft_probs, target_probs):
    """Accept or reject each draft token via rejection sampling.

    Args:
        draft_ids   : (1, K)
        draft_probs : (K, vocab_size)
        target_probs: (K+1, vocab_size)

    Returns:
        accepted_tokens : list[int]
        n_accepted      : int  (for metrics)
    """
    K = draft_ids.shape[1]
    accepted_tokens = []

    for i in range(K):
        token_id = draft_ids[0, i].item()

        q = draft_probs[i,  token_id].item()   # draft prob of this token
        p = target_probs[i, token_id].item()   # target prob of this token

        acceptance_prob = min(1.0, p / (q + 1e-8))

        if torch.rand(1).item() < acceptance_prob:
            accepted_tokens.append(token_id)
        else:
            # Reject — sample from corrected distribution
            corrected = torch.clamp(target_probs[i] - draft_probs[i], min=0.0)
            total     = corrected.sum()

            if total < 1e-8:   # numerical edge case
                fallback = torch.multinomial(target_probs[i], 1).item()
            else:
                fallback = torch.multinomial(corrected / total, 1).item()

            accepted_tokens.append(fallback)
            return accepted_tokens, len(accepted_tokens)  # stop here

    # All K accepted — claim the free bonus token
    bonus = torch.multinomial(target_probs[K], 1).item()
    accepted_tokens.append(bonus)
    return accepted_tokens, K + 1