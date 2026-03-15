import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models   import load_models
from src.generate import speculative_generate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt",      default="Explain gravity in simple terms:")
    p.add_argument("--max_tokens",  type=int,   default=80)
    p.add_argument("--K",           type=int,   default=5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--verbose",     action="store_true")
    args = p.parse_args()

    tokenizer, draft_model, target_model = load_models()

    print(f"\nPrompt: {args.prompt}\n" + "─" * 50)

    result = speculative_generate(
        tokenizer, draft_model, target_model,
        prompt         = args.prompt,
        max_new_tokens = args.max_tokens,
        K              = args.K,
        temperature    = args.temperature,
        verbose        = args.verbose,
    )

    print(result["text"])
    print("─" * 50)
    print(f"Acceptance rate : {result['accept_rate']:.1%}")
    print(f"Target calls    : {result['target_calls']}")
    print(f"Tokens generated: {result['tokens_gen']}")


if __name__ == "__main__":
    main()