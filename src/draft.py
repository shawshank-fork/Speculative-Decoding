import torch
from src.models import device


@torch.no_grad()
def draft_tokens(draft_model, input_ids, K=5, temperature=1.0):
    """Generate K speculative tokens from the small model.

    Returns:
        draft_ids   : (1, K)          the K proposed token IDs
        draft_probs : (K, vocab_size) full distribution at each step
    """
    draft_ids   = []
    draft_probs = []
    current_ids = input_ids.clone()

    for _ in range(K):
        outputs    = draft_model(current_ids)
        logits     = outputs.logits[:, -1, :]  # (1, vocab_size)

        if temperature != 1.0:
            logits = logits / temperature

        probs      = torch.softmax(logits, dim=-1)          # (1, vocab_size)
        next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)

        draft_ids.append(next_token)
        draft_probs.append(probs)

        # Extend context so next step conditions on this token
        current_ids = torch.cat([current_ids, next_token], dim=1)

    draft_ids   = torch.cat(draft_ids,   dim=1)  # (1, K)
    draft_probs = torch.cat(draft_probs, dim=0)  # (K, vocab_size)

    return draft_ids, draft_probs