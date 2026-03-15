from src.models import load_models
from src.draft import draft_tokens

tok, draft_m, target_m = load_models()
ids = tok.encode('Hello world', return_tensors='pt')
draft_ids, draft_probs = draft_tokens(draft_m, ids, K=5)
print('draft_ids shape  :', draft_ids.shape)
print('draft_probs shape:', draft_probs.shape)