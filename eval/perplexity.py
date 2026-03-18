"""Compute perplexity of a litgpt checkpoint on arbitrary text.

Useful for comparing models on held-out data or domain-specific text
(e.g., cybersecurity corpus before/after continued pretraining).

Usage:
    python -m eval.perplexity \
        --checkpoint ~/projects/dumb-llm-training/out/gpt2-small/step-00010000 \
        --config configs/gpt2_small.yaml \
        --data path/to/text/file.txt \
        --output results/perplexity-gpt2-small.json
"""

import argparse
import json
import math
from pathlib import Path

import torch
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Compute perplexity on text data")
    parser.add_argument(
        "--checkpoint", required=True, help="Path to checkpoint directory"
    )
    parser.add_argument("--config", required=True, help="Path to model config YAML")
    parser.add_argument("--data", required=True, help="Path to text file")
    parser.add_argument(
        "--output",
        default="results/perplexity.json",
        help="Path to save results JSON (default: results/perplexity.json)",
    )
    parser.add_argument("--device", default="cuda", help="Device (default: cuda)")
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Stride for sliding window (default: block_size // 2)",
    )
    return parser.parse_args()


def compute_perplexity(
    model,
    token_ids: list[int],
    block_size: int,
    stride: int,
    device: str,
) -> dict:
    """Compute perplexity using a sliding window over tokenized text.

    Uses the standard sliding-window approach: for each window of
    block_size tokens, compute cross-entropy loss on the tokens beyond
    the stride overlap (so each token's loss is computed with maximum
    available context).

    Returns:
        Dict with perplexity, cross_entropy, num_tokens, num_windows.
    """
    n = len(token_ids)
    if n <= 1:
        return {
            "perplexity": float("inf"),
            "cross_entropy": float("inf"),
            "num_tokens": 0,
            "num_windows": 0,
        }

    nlls = []
    num_tokens = 0
    num_windows = 0
    prev_end = 0  # tracks last scored token position (exclusive)

    for start in tqdm(range(0, n - 1, stride), desc="perplexity"):
        end = min(start + block_size, n)
        input_ids = torch.tensor(
            [token_ids[start:end]], dtype=torch.long, device=device
        )

        with torch.no_grad():
            logits = model(input_ids)

        # logits[i] predicts token[i+1]
        shift_logits = logits[0, :-1]
        shift_labels = torch.tensor(
            token_ids[start + 1 : end], dtype=torch.long, device=device
        )

        # Only score new tokens (those past prev_end) so each token
        # is scored exactly once, using maximum available context.
        # shift_labels[j] corresponds to token at position start+j+1.
        # We want positions >= max(start+1, prev_end), i.e. indices
        # >= max(0, prev_end - start - 1).
        trg_len = end - max(start + 1, prev_end)
        if trg_len <= 0:
            prev_end = end
            continue

        loss = torch.nn.functional.cross_entropy(
            shift_logits[-trg_len:].float(),
            shift_labels[-trg_len:],
            reduction="sum",
        )

        nlls.append(loss.item())
        num_tokens += trg_len
        num_windows += 1
        prev_end = end

        if end >= n:
            break

    if num_tokens == 0:
        return {
            "perplexity": float("inf"),
            "cross_entropy": float("inf"),
            "num_tokens": 0,
            "num_windows": num_windows,
        }

    avg_nll = sum(nlls) / num_tokens
    ppl = math.exp(avg_nll)

    return {
        "perplexity": ppl,
        "cross_entropy": avg_nll,
        "num_tokens": num_tokens,
        "num_windows": num_windows,
    }


def main():
    args = parse_args()

    checkpoint = str(Path(args.checkpoint).expanduser().resolve())
    config_path = str(Path(args.config).expanduser().resolve())
    data_path = Path(args.data).expanduser().resolve()

    from eval.model_loader import load_model_config, load_litgpt_model

    print(f"Loading model from {checkpoint}")
    model_config = load_model_config(config_path)
    model = load_litgpt_model(checkpoint, model_config, args.device)
    block_size = model_config.block_size

    stride = args.stride if args.stride else block_size // 2

    # Tokenize text
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    print(f"Reading {data_path}")
    text = data_path.read_text()
    token_ids = tokenizer.encode(text)
    print(f"Tokenized: {len(token_ids)} tokens")

    results = compute_perplexity(model, token_ids, block_size, stride, args.device)

    print(f"\nPerplexity: {results['perplexity']:.2f}")
    print(f"Cross-entropy: {results['cross_entropy']:.4f}")
    print(f"Tokens evaluated: {results['num_tokens']}")
    print(f"Windows: {results['num_windows']}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        full_results = {
            "checkpoint": checkpoint,
            "data": str(data_path),
            "block_size": block_size,
            "stride": stride,
            **results,
        }
        with open(output_path, "w") as f:
            json.dump(full_results, f, indent=2)
        print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
