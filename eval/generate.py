"""Generate text from a litgpt checkpoint using fixed prompts.

Generates from a set of prompts for qualitative evaluation across
checkpoints. Helps spot coherence issues, repetition, and domain
knowledge (especially after continued pretraining).

Usage:
    python -m eval.generate \
        --checkpoint ~/projects/dumb-llm-training/out/gpt2-small/step-00010000 \
        --config configs/gpt2_small.yaml \
        --prompts prompts/default.yaml \
        --output results/generations-gpt2-small.txt
"""

import argparse
from pathlib import Path

import torch
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Generate text from fixed prompts")
    parser.add_argument(
        "--checkpoint", required=True, help="Path to checkpoint directory"
    )
    parser.add_argument("--config", required=True, help="Path to model config YAML")
    parser.add_argument(
        "--prompts",
        default="dumb-llm-eval/prompts/default.yaml",
        help="Path to prompts YAML (default: dumb-llm-eval/prompts/default.yaml)",
    )
    parser.add_argument(
        "--output",
        default="results/generations.txt",
        help="Path to save generations (default: results/generations.txt)",
    )
    parser.add_argument("--device", default="cuda", help="Device (default: cuda)")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="Max tokens to generate (default: 200)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8)",
    )
    parser.add_argument(
        "--top-k", type=int, default=50, help="Top-k sampling (default: 50)"
    )
    return parser.parse_args()


def load_prompts(path: str) -> list[dict]:
    """Load prompts from YAML file.

    Expected format:
        prompts:
          - name: "prompt name"
            text: "The prompt text..."
          - name: "another prompt"
            text: "More text..."
    """
    with open(path) as f:
        data = yaml.safe_load(f)
    return data["prompts"]


@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """Simple autoregressive generation (no KV cache).

    Args:
        model: litgpt GPT model in eval mode
        input_ids: (1, seq_len) prompt token ids
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0 = greedy)
        top_k: Top-k filtering (None = no filtering)
        eos_token_id: Stop on this token

    Returns:
        (1, seq_len + generated) full token sequence
    """
    block_size = model.config.block_size

    for _ in range(max_new_tokens):
        # Truncate to block_size if needed
        idx = (
            input_ids
            if input_ids.shape[1] <= block_size
            else input_ids[:, -block_size:]
        )

        logits = model(idx)
        logits = logits[:, -1, :]

        if temperature > 0:
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = logits.argmax(dim=-1, keepdim=True)

        input_ids = torch.cat([input_ids, next_token], dim=1)

        if eos_token_id is not None and next_token.item() == eos_token_id:
            break

    return input_ids


def main():
    args = parse_args()

    checkpoint = str(Path(args.checkpoint).expanduser().resolve())
    config_path = str(Path(args.config).expanduser().resolve())
    prompts_path = str(Path(args.prompts).expanduser().resolve())

    from eval.model_loader import load_model_config, load_litgpt_model
    from transformers import AutoTokenizer

    print(f"Loading model from {checkpoint}")
    model_config = load_model_config(config_path)
    model = load_litgpt_model(checkpoint, model_config, args.device)

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    prompts = load_prompts(prompts_path)
    print(f"Generating from {len(prompts)} prompts\n")

    lines = []
    lines.append(f"Checkpoint: {checkpoint}")
    lines.append(f"Temperature: {args.temperature}, Top-k: {args.top_k}")
    lines.append(f"Max tokens: {args.max_tokens}")
    lines.append("=" * 60)

    for prompt_entry in prompts:
        name = prompt_entry["name"]
        text = prompt_entry["text"]

        input_ids = tokenizer.encode(text, return_tensors="pt").to(args.device)
        output_ids = generate(
            model,
            input_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_token_id=tokenizer.eos_token_id,
        )

        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

        header = f"\n[{name}]"
        separator = "-" * 60
        print(header)
        print(separator)
        print(generated_text)
        print(separator)

        lines.append(header)
        lines.append(separator)
        lines.append(generated_text)
        lines.append(separator)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines) + "\n")
        print(f"\nGenerations saved to {output_path}")


if __name__ == "__main__":
    main()
