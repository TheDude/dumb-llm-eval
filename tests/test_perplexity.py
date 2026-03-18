"""Tests for eval.perplexity — sliding window perplexity computation."""

import math

import pytest
import torch

from eval.perplexity import compute_perplexity


class TestComputePerplexity:
    def test_basic_perplexity(self, tiny_litgpt_model):
        """Perplexity on a short sequence should be finite and positive."""
        token_ids = list(range(100, 150))  # 50 arbitrary token IDs
        result = compute_perplexity(
            tiny_litgpt_model, token_ids, block_size=128, stride=64, device="cpu"
        )
        assert result["perplexity"] > 0
        assert math.isfinite(result["perplexity"])
        assert result["cross_entropy"] > 0
        assert result["num_tokens"] > 0
        assert result["num_windows"] >= 1

    def test_empty_input(self, tiny_litgpt_model):
        """Empty or single-token input returns inf perplexity."""
        result = compute_perplexity(
            tiny_litgpt_model, [], block_size=128, stride=64, device="cpu"
        )
        assert result["perplexity"] == float("inf")
        assert result["num_tokens"] == 0

        result = compute_perplexity(
            tiny_litgpt_model, [100], block_size=128, stride=64, device="cpu"
        )
        assert result["perplexity"] == float("inf")
        assert result["num_tokens"] == 0

    def test_short_sequence_single_window(self, tiny_litgpt_model):
        """Sequence shorter than block_size should use one window."""
        token_ids = list(range(100, 120))  # 20 tokens, block_size=128
        result = compute_perplexity(
            tiny_litgpt_model, token_ids, block_size=128, stride=64, device="cpu"
        )
        assert result["num_windows"] == 1
        # Should score all tokens except the first (19 tokens)
        assert result["num_tokens"] == len(token_ids) - 1

    def test_sliding_window_covers_all_tokens(self, tiny_litgpt_model):
        """Every token (except the first) should be scored exactly once."""
        # 200 tokens with block_size=128, stride=64 → multiple windows needed
        token_ids = list(range(100, 300))
        result = compute_perplexity(
            tiny_litgpt_model, token_ids, block_size=128, stride=64, device="cpu"
        )
        # Total scored tokens should be len - 1 (first token can't be predicted)
        assert result["num_tokens"] == len(token_ids) - 1
        assert result["num_windows"] >= 2

    def test_stride_equals_block_size(self, tiny_litgpt_model):
        """Non-overlapping windows (stride == block_size).

        With no overlap, the first token of each subsequent window has no
        context from the prior window, so boundary tokens are not scored.
        Scored tokens = (n - 1) - (num_windows - 1) = n - num_windows.
        """
        token_ids = list(range(100, 356))  # 256 tokens
        result = compute_perplexity(
            tiny_litgpt_model, token_ids, block_size=128, stride=128, device="cpu"
        )
        assert result["num_windows"] == 2
        # 256 tokens, 2 windows → 256 - 2 = 254 scored tokens
        assert result["num_tokens"] == len(token_ids) - result["num_windows"]

    def test_different_models_different_perplexity(self, tiny_model_config):
        """Two models with different random weights should give different perplexity."""
        from litgpt import GPT, Config

        litgpt_config = Config(
            block_size=tiny_model_config["block_size"],
            n_layer=tiny_model_config["n_layer"],
            n_embd=tiny_model_config["n_embd"],
            vocab_size=tiny_model_config["vocab_size"],
            n_head=tiny_model_config["n_head"],
            bias=tiny_model_config["bias"],
            padding_multiple=1,
        )

        torch.manual_seed(42)
        model_a = GPT(litgpt_config)
        model_a.eval()

        torch.manual_seed(99)
        model_b = GPT(litgpt_config)
        model_b.eval()

        token_ids = list(range(100, 150))
        result_a = compute_perplexity(model_a, token_ids, 128, 64, "cpu")
        result_b = compute_perplexity(model_b, token_ids, 128, 64, "cpu")

        assert result_a["perplexity"] != result_b["perplexity"]

    def test_perplexity_is_exp_cross_entropy(self, tiny_litgpt_model):
        """Verify ppl = exp(cross_entropy)."""
        token_ids = list(range(100, 160))
        result = compute_perplexity(
            tiny_litgpt_model, token_ids, block_size=128, stride=64, device="cpu"
        )
        expected_ppl = math.exp(result["cross_entropy"])
        assert abs(result["perplexity"] - expected_ppl) < 1e-4

    def test_real_text(self, tiny_litgpt_model, gpt2_tokenizer):
        """Perplexity on real text should be finite."""
        text = "The quick brown fox jumps over the lazy dog. " * 10
        token_ids = gpt2_tokenizer.encode(text)
        result = compute_perplexity(
            tiny_litgpt_model, token_ids, block_size=128, stride=64, device="cpu"
        )
        assert math.isfinite(result["perplexity"])
        assert result["perplexity"] > 0
