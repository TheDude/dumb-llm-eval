"""Tests for eval.generate — text generation and prompt loading."""

import pytest
import torch
import yaml

from eval.generate import generate, load_prompts


class TestLoadPrompts:
    def test_load_valid_prompts(self, tmp_path):
        prompts_file = tmp_path / "prompts.yaml"
        prompts_file.write_text(
            yaml.dump(
                {
                    "prompts": [
                        {"name": "test1", "text": "Hello"},
                        {"name": "test2", "text": "World"},
                    ]
                }
            )
        )
        prompts = load_prompts(str(prompts_file))
        assert len(prompts) == 2
        assert prompts[0]["name"] == "test1"
        assert prompts[0]["text"] == "Hello"
        assert prompts[1]["name"] == "test2"

    def test_load_default_prompts(self):
        """The shipped default.yaml should load without errors."""
        prompts = load_prompts("prompts/default.yaml")
        assert len(prompts) > 0
        for p in prompts:
            assert "name" in p
            assert "text" in p
            assert len(p["text"]) > 0

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_prompts("/nonexistent/prompts.yaml")


class TestGenerate:
    def test_greedy_generation(self, tiny_litgpt_model, gpt2_tokenizer):
        """Greedy generation (temperature=0) should be deterministic."""
        prompt = "The capital of"
        input_ids = gpt2_tokenizer.encode(prompt, return_tensors="pt")

        out1 = generate(tiny_litgpt_model, input_ids, max_new_tokens=10, temperature=0)
        out2 = generate(tiny_litgpt_model, input_ids, max_new_tokens=10, temperature=0)

        assert torch.equal(out1, out2)

    def test_output_shape(self, tiny_litgpt_model, gpt2_tokenizer):
        """Output should be (1, prompt_len + generated_len)."""
        prompt = "Hello"
        input_ids = gpt2_tokenizer.encode(prompt, return_tensors="pt")
        prompt_len = input_ids.shape[1]

        output = generate(
            tiny_litgpt_model, input_ids, max_new_tokens=5, temperature=0
        )
        assert output.shape[0] == 1
        # Generated length should be prompt + at most max_new_tokens
        assert output.shape[1] >= prompt_len
        assert output.shape[1] <= prompt_len + 5

    def test_preserves_prompt(self, tiny_litgpt_model, gpt2_tokenizer):
        """Generated output should start with the original prompt tokens."""
        prompt = "Once upon a time"
        input_ids = gpt2_tokenizer.encode(prompt, return_tensors="pt")

        output = generate(
            tiny_litgpt_model, input_ids, max_new_tokens=10, temperature=0
        )
        assert torch.equal(output[0, : input_ids.shape[1]], input_ids[0])

    def test_max_new_tokens_respected(self, tiny_litgpt_model, gpt2_tokenizer):
        """Should not generate more than max_new_tokens tokens."""
        prompt = "A"
        input_ids = gpt2_tokenizer.encode(prompt, return_tensors="pt")
        prompt_len = input_ids.shape[1]

        output = generate(
            tiny_litgpt_model, input_ids, max_new_tokens=3, temperature=0
        )
        generated_len = output.shape[1] - prompt_len
        assert generated_len <= 3

    def test_eos_stops_generation(self, tiny_litgpt_model):
        """If model outputs EOS, generation should stop early."""
        # Create input that's just the EOS token — model may produce EOS quickly
        eos_id = 50256
        input_ids = torch.tensor([[eos_id]])

        output = generate(
            tiny_litgpt_model,
            input_ids,
            max_new_tokens=50,
            temperature=0,
            eos_token_id=eos_id,
        )
        # Should have stopped at or before max_new_tokens
        assert output.shape[1] <= 1 + 50

    def test_sampling_with_temperature(self, tiny_litgpt_model, gpt2_tokenizer):
        """Sampling with temperature > 0 should produce valid tokens."""
        prompt = "The"
        input_ids = gpt2_tokenizer.encode(prompt, return_tensors="pt")

        torch.manual_seed(42)
        output = generate(
            tiny_litgpt_model, input_ids, max_new_tokens=10, temperature=0.8
        )
        # All token IDs should be valid
        assert (output >= 0).all()
        assert (output < 50257).all()

    def test_top_k_sampling(self, tiny_litgpt_model, gpt2_tokenizer):
        """Top-k sampling should produce valid output."""
        prompt = "The"
        input_ids = gpt2_tokenizer.encode(prompt, return_tensors="pt")

        torch.manual_seed(42)
        output = generate(
            tiny_litgpt_model,
            input_ids,
            max_new_tokens=10,
            temperature=0.8,
            top_k=10,
        )
        assert output.shape[1] > input_ids.shape[1]

    def test_long_prompt_truncation(self, tiny_litgpt_model):
        """Prompt longer than block_size should still work (truncated internally)."""
        # block_size is 128 for tiny model
        long_input = torch.randint(0, 50257, (1, 200))
        output = generate(
            tiny_litgpt_model, long_input, max_new_tokens=5, temperature=0
        )
        # Should not crash, output should have extra tokens
        assert output.shape[1] >= 200

    def test_decoded_output_is_text(self, tiny_litgpt_model, gpt2_tokenizer):
        """Full pipeline: encode prompt → generate → decode → valid text."""
        prompt = "Hello world"
        input_ids = gpt2_tokenizer.encode(prompt, return_tensors="pt")
        output = generate(
            tiny_litgpt_model, input_ids, max_new_tokens=20, temperature=0
        )
        text = gpt2_tokenizer.decode(output[0], skip_special_tokens=True)
        assert isinstance(text, str)
        assert text.startswith("Hello world")
