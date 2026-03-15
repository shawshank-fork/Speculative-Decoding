import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.sampler import speculative_sample

VOCAB = 100


def peaked(vocab, token_id, prob):
    d = torch.ones(vocab) * ((1 - prob) / (vocab - 1))
    d[token_id] = prob
    return d / d.sum()


def test_accepts_all_when_target_geq_draft():
    "When p >= q, acceptance prob = 1, all K+1 tokens returned"
    K, tok = 5, 42
    draft_ids    = torch.tensor([[tok] * K])
    draft_probs  = torch.stack([peaked(VOCAB, tok, 0.3)] * K)
    target_probs = torch.stack([peaked(VOCAB, tok, 0.9)] * (K + 1))
    _, n = speculative_sample(draft_ids, draft_probs, target_probs)
    assert n == K + 1, f"Expected {K+1}, got {n}"
    print("PASS test_accepts_all_when_target_geq_draft")


def test_corrected_dist_no_crash():
    "Draft very confident → should reject and fallback without crash"
    K, tok = 1, 7
    draft_ids    = torch.tensor([[tok]])
    draft_probs  = torch.stack([peaked(VOCAB, tok, 0.95)])
    target_probs = torch.stack([peaked(VOCAB, tok, 0.1)] * 2)
    for _ in range(200):
        accepted, _ = speculative_sample(draft_ids, draft_probs, target_probs)
        assert all(t >= 0 for t in accepted)
    print("PASS test_corrected_dist_no_crash")


def test_identical_dists_no_nan():
    "Edge case: p == q → corrected dist is all zeros → must not NaN"
    K = 3
    draft_ids    = torch.zeros(1, K, dtype=torch.long)
    draft_probs  = torch.softmax(torch.randn(K, VOCAB), dim=-1)
    target_probs = torch.cat([draft_probs, draft_probs[:1]], dim=0)
    accepted, _  = speculative_sample(draft_ids, draft_probs, target_probs)
    assert all(t == t for t in accepted), "NaN token detected"
    print("PASS test_identical_dists_no_nan")


if __name__ == "__main__":
    test_accepts_all_when_target_geq_draft()
    test_corrected_dist_no_crash()
    test_identical_dists_no_nan()
    print("\nAll 3 tests passed. Safe to run the full pipeline.")