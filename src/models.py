import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Must be same model family — shared vocabulary is required
DRAFT_MODEL_ID  = "facebook/opt-125m"
TARGET_MODEL_ID = "facebook/opt-1.3b"

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_models():
    """Returns (tokenizer, draft_model, target_model).
    Call once at startup — keep refs alive, loading is slow.
    """
    print(f"Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID)

    print(f"Loading draft model {DRAFT_MODEL_ID}...")
    draft = AutoModelForCausalLM.from_pretrained(
        DRAFT_MODEL_ID,
        torch_dtype=torch.float16,
    ).to(device).eval()

    print(f"Loading target model {TARGET_MODEL_ID}...")
    target = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL_ID,
        torch_dtype=torch.float16,
    ).to(device).eval()

    print(f"Both models on {device}")
    return tokenizer, draft, target