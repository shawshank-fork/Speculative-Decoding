import torch
from src.models import device


@torch.no_grad()
def verify_tokens(target_model, input_ids, draft_ids, temperature=1.0):
    """Verify K draft tokens with ONE forward pass of the target model.

    Returns:
        target_probs : (K+1, vocab_size)
          [0..K-1] = target distribution at each draft token position
          [K]      = bonus distribution after all draft tokens
    """
    seq_len  = input_ids.shape[1]
    full_ids = torch.cat([input_ids, draft_ids], dim=1)  # (1, seq+K)

    outputs = target_model(full_ids)
    logits  = outputs.logits[0]   # (seq+K, vocab_size)

    # Logit at position i predicts token at position i+1.
    # draft_ids[0] sits at index seq_len → predicted by logit[seq_len-1]
    # draft_ids[1] sits at index seq_len+1 → predicted by logit[seq_len]
    # ... plus one bonus logit at the end
    start         = seq_len - 1
    K             = draft_ids.shape[1]
    target_logits = logits[start : start + K + 1]  # (K+1, vocab)

    if temperature != 1.0:
        target_logits = target_logits / temperature

    return torch.softmax(target_logits, dim=-1)   # (K+1, vocab_size)