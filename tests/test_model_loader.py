"""Tests for eval.model_loader — config loading, model loading, and LitGPTLM wrapper."""

import json
import math

import pytest
import torch
import yaml

from eval.model_loader import EvalModelConfig, load_model_config, load_litgpt_model


class TestEvalModelConfig:
    def test_defaults(self):
        config = EvalModelConfig()
        assert config.n_layer == 12
        assert config.n_head == 12
        assert config.n_embd == 768
        assert config.block_size == 1024
        assert config.vocab_size == 50257
        assert config.bias is False

    def test_custom_values(self):
        config = EvalModelConfig(n_layer=24, n_head=16, n_embd=1024)
        assert config.n_layer == 24
        assert config.n_head == 16
        assert config.n_embd == 1024


class TestLoadModelConfig:
    def test_load_with_model_key(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            yaml.dump({"model": {"n_layer": 6, "n_head": 6, "n_embd": 384}})
        )
        config = load_model_config(str(config_file))
        assert config.n_layer == 6
        assert config.n_head == 6
        assert config.n_embd == 384
        # Defaults for unspecified fields
        assert config.block_size == 1024
        assert config.vocab_size == 50257

    def test_load_flat_config(self, tmp_path):
        """Config without 'model' wrapper key."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            yaml.dump({"n_layer": 4, "n_head": 4, "n_embd": 256, "block_size": 512})
        )
        config = load_model_config(str(config_file))
        assert config.n_layer == 4
        assert config.block_size == 512

    def test_load_training_config_format(self, tmp_path):
        """Loading a training project config (has model/training/data sections)."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            yaml.dump(
                {
                    "model": {"n_layer": 12, "n_head": 12, "n_embd": 768},
                    "training": {"max_iters": 10000},
                    "data": {"data_dir": "data/"},
                }
            )
        )
        config = load_model_config(str(config_file))
        assert config.n_layer == 12
        assert config.n_embd == 768

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_model_config("/nonexistent/path.yaml")


class TestLoadLitgptModel:
    def test_loads_model(self, tiny_checkpoint, tiny_model_config):
        config = EvalModelConfig(**tiny_model_config)
        model = load_litgpt_model(tiny_checkpoint, config, device="cpu")
        assert not model.training  # Should be in eval mode

    def test_model_has_correct_params(self, tiny_checkpoint, tiny_model_config):
        config = EvalModelConfig(**tiny_model_config)
        model = load_litgpt_model(tiny_checkpoint, config, device="cpu")
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 0

    def test_model_produces_output(self, tiny_litgpt_model, tiny_model_config):
        input_ids = torch.randint(0, tiny_model_config["vocab_size"], (1, 10))
        with torch.no_grad():
            logits = tiny_litgpt_model(input_ids)
        assert logits.shape == (1, 10, tiny_model_config["vocab_size"])

    def test_missing_checkpoint_raises(self, tiny_model_config):
        config = EvalModelConfig(**tiny_model_config)
        with pytest.raises(FileNotFoundError):
            load_litgpt_model("/nonexistent/step-00000000", config)

    def test_handles_ddp_prefix(self, tmp_path, tiny_model_config):
        """Checkpoint with DDP-prefixed state dict keys should load fine."""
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
        model = GPT(litgpt_config)

        # Add DDP prefix to keys
        prefixed_state_dict = {
            f"_forward_module.{k}": v for k, v in model.state_dict().items()
        }

        checkpoint_dir = tmp_path / "step-00000001"
        checkpoint_dir.mkdir()
        torch.save(
            {"model": prefixed_state_dict, "optimizer": {}, "iter": 1},
            checkpoint_dir / "checkpoint.pt",
        )

        config = EvalModelConfig(**tiny_model_config)
        loaded = load_litgpt_model(str(checkpoint_dir), config, device="cpu")
        assert not loaded.training


class TestLitGPTLM:
    @pytest.fixture(scope="class")
    def lm(self, tiny_checkpoint, tiny_config_path):
        from eval.model_loader import LitGPTLM

        return LitGPTLM(
            checkpoint=tiny_checkpoint,
            config=tiny_config_path,
            device="cpu",
            batch_size=1,
        )

    def test_properties(self, lm):
        assert lm.eot_token_id == 50256  # GPT-2 EOS
        assert lm.max_length == 128
        assert lm.batch_size == 1
        assert lm.max_gen_toks == 256
        assert str(lm.device) == "cpu"

    def test_tok_encode(self, lm):
        tokens = lm.tok_encode("Hello world")
        assert isinstance(tokens, list)
        assert all(isinstance(t, int) for t in tokens)
        assert len(tokens) > 0

    def test_tok_encode_add_special_tokens(self, lm):
        tokens_no_special = lm.tok_encode("Hello", add_special_tokens=False)
        tokens_with_special = lm.tok_encode("Hello", add_special_tokens=True)
        # GPT-2 tokenizer doesn't add special tokens by default anyway,
        # but the flag should be accepted without error
        assert isinstance(tokens_no_special, list)
        assert isinstance(tokens_with_special, list)

    def test_tok_decode(self, lm):
        tokens = lm.tok_encode("Hello world")
        decoded = lm.tok_decode(tokens)
        assert decoded == "Hello world"

    def test_loglikelihood_tokens_basic(self, lm):
        """Test _loglikelihood_tokens with a simple request."""
        ctx_tokens = lm.tok_encode("The cat sat on the")
        cont_tokens = lm.tok_encode(" mat")

        requests = [(("The cat sat on the", " mat"), ctx_tokens, cont_tokens)]
        results = lm._loglikelihood_tokens(requests, disable_tqdm=True)

        assert len(results) == 1
        log_prob, is_greedy = results[0]
        assert isinstance(log_prob, float)
        assert isinstance(is_greedy, bool)
        assert log_prob <= 0  # Log probabilities are non-positive

    def test_loglikelihood_tokens_multiple(self, lm):
        """Multiple requests should return multiple results."""
        requests = []
        for text in ["Hello", " world", " today"]:
            ctx = lm.tok_encode("Say")
            cont = lm.tok_encode(text)
            requests.append((("Say", text), ctx, cont))

        results = lm._loglikelihood_tokens(requests, disable_tqdm=True)
        assert len(results) == 3
        for log_prob, is_greedy in results:
            assert isinstance(log_prob, float)
            assert log_prob <= 0

    def test_loglikelihood_tokens_empty_context(self, lm):
        """Empty context (just EOS token) should work."""
        cont_tokens = lm.tok_encode("Hello")
        requests = [(("", "Hello"), [lm.eot_token_id], cont_tokens)]
        results = lm._loglikelihood_tokens(requests, disable_tqdm=True)
        assert len(results) == 1
        assert results[0][0] <= 0

    def test_loglikelihood_tokens_empty_continuation(self, lm):
        """Empty continuation should return (0.0, True)."""
        ctx_tokens = lm.tok_encode("Hello")
        requests = [(("Hello", ""), ctx_tokens, [])]
        results = lm._loglikelihood_tokens(requests, disable_tqdm=True)
        assert results[0] == (0.0, True)

    def test_loglikelihood_tokens_truncation(self, lm):
        """Sequence longer than max_length should be truncated, not crash."""
        # Create tokens longer than block_size (128)
        long_ctx = list(range(200))
        cont = [100, 200, 300]
        requests = [(("long", "cont"), long_ctx, cont)]
        results = lm._loglikelihood_tokens(requests, disable_tqdm=True)
        assert len(results) == 1
        assert results[0][0] <= 0

    def test_loglikelihood_via_public_api(self, lm):
        """Test the public loglikelihood method (tokenizes internally)."""
        from lm_eval.api.instance import Instance

        requests = [
            Instance(
                request_type="loglikelihood",
                doc={},
                arguments=("The capital of France is", " Paris"),
                idx=0,
            ),
        ]
        results = lm.loglikelihood(requests, disable_tqdm=True)
        assert len(results) == 1
        log_prob, is_greedy = results[0]
        assert isinstance(log_prob, float)
        assert log_prob <= 0

    def test_loglikelihood_rolling(self, lm):
        """Test rolling log-likelihood for perplexity computation."""
        from lm_eval.api.instance import Instance

        requests = [
            Instance(
                request_type="loglikelihood_rolling",
                doc={},
                arguments=("The quick brown fox jumps over the lazy dog.",),
                idx=0,
            ),
        ]
        results = lm.loglikelihood_rolling(requests, disable_tqdm=True)
        assert len(results) == 1
        assert isinstance(results[0], float)
        assert results[0] <= 0  # Total log-likelihood is non-positive

    def test_generate_until_basic(self, lm):
        """Test basic text generation."""
        from lm_eval.api.instance import Instance

        requests = [
            Instance(
                request_type="generate_until",
                doc={},
                arguments=("The cat", {"until": ["\n"], "max_gen_toks": 10}),
                idx=0,
            ),
        ]
        results = lm.generate_until(requests, disable_tqdm=True)
        assert len(results) == 1
        assert isinstance(results[0], str)

    def test_generate_until_stop_sequence(self, lm):
        """Generated text should be truncated at stop sequence."""
        from lm_eval.api.instance import Instance

        requests = [
            Instance(
                request_type="generate_until",
                doc={},
                arguments=("Once upon a time", {"until": ["."], "max_gen_toks": 50}),
                idx=0,
            ),
        ]
        results = lm.generate_until(requests, disable_tqdm=True)
        # Result should not contain the stop sequence
        assert "." not in results[0]

    def test_generate_until_max_tokens(self, lm):
        """Generation should respect max_gen_toks."""
        from lm_eval.api.instance import Instance

        requests = [
            Instance(
                request_type="generate_until",
                doc={},
                arguments=(
                    "Hello",
                    {"until": ["UNLIKELY_STOP_SEQ_12345"], "max_gen_toks": 5},
                ),
                idx=0,
            ),
        ]
        results = lm.generate_until(requests, disable_tqdm=True)
        # Decode the generated tokens — should be at most 5 tokens
        generated_tokens = lm.tok_encode(results[0])
        assert len(generated_tokens) <= 5

    def test_different_inputs_different_loglikelihoods(self, lm):
        """Different continuations should produce different log-likelihoods."""
        ctx = lm.tok_encode("The")
        cont1 = lm.tok_encode(" cat")
        cont2 = lm.tok_encode(" quantum")

        requests = [
            (("The", " cat"), ctx, cont1),
            (("The", " quantum"), ctx, cont2),
        ]
        results = lm._loglikelihood_tokens(requests, disable_tqdm=True)
        # Very unlikely both random-weight logprobs are exactly equal
        assert results[0][0] != results[1][0]
