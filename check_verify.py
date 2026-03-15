from src.models import load_models
from src.draft import draft_tokens
from src.verify import verify_tokens
import torch

tok, draft_m, target_m = load_models()
ids = tok.encode('Hello world', return_tensors='pt')
draft_ids, draft_probs = draft_tokens(draft_m, ids, K=5)
target_probs = verify_tokens(target_m, ids, draft_ids)
print('target_probs shape:', target_probs.shape)  # expect (6, vocab_size) = K+1