"""Shared fixtures for eval tests.

Creates a tiny litgpt model with random weights and saves it as a
checkpoint in a temp directory, matching the format produced by
dumb-llm-training.
"""

import json

import pytest
import torch
import yaml


@pytest.fixture(scope="session")
def tiny_model_config():
    """Minimal model config for fast tests."""
    return {
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 64,
        "block_size": 128,
        "vocab_size": 50257,
        "bias": False,
    }


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory, tiny_model_config):
    """Create a tiny litgpt checkpoint with random weights.

    Returns the path to the checkpoint directory.
    """
    from litgpt import GPT, Config

    config = Config(
        block_size=tiny_model_config["block_size"],
        n_layer=tiny_model_config["n_layer"],
        n_embd=tiny_model_config["n_embd"],
        vocab_size=tiny_model_config["vocab_size"],
        n_head=tiny_model_config["n_head"],
        bias=tiny_model_config["bias"],
        padding_multiple=1,
    )

    model = GPT(config)

    checkpoint_dir = tmp_path_factory.mktemp("checkpoint") / "step-00000100"
    checkpoint_dir.mkdir()

    # Save in the same format as dumb-llm-training
    checkpoint_file = checkpoint_dir / "checkpoint.pt"
    torch.save(
        {"model": model.state_dict(), "optimizer": {}, "iter": 100},
        checkpoint_file,
    )

    meta_file = checkpoint_dir / "meta.json"
    with open(meta_file, "w") as f:
        json.dump(
            {
                "iter_num": 100,
                "model": {
                    "n_layer": tiny_model_config["n_layer"],
                    "n_head": tiny_model_config["n_head"],
                    "n_embd": tiny_model_config["n_embd"],
                },
            },
            f,
        )

    return str(checkpoint_dir)


@pytest.fixture(scope="session")
def tiny_config_path(tmp_path_factory, tiny_model_config):
    """Write a YAML config file for the tiny model and return its path."""
    config_file = tmp_path_factory.mktemp("config") / "tiny.yaml"
    with open(config_file, "w") as f:
        yaml.dump({"model": tiny_model_config}, f)
    return str(config_file)


@pytest.fixture(scope="session")
def tiny_litgpt_model(tiny_checkpoint, tiny_model_config):
    """Load the tiny model from checkpoint."""
    from eval.model_loader import EvalModelConfig, load_litgpt_model

    config = EvalModelConfig(**tiny_model_config)
    return load_litgpt_model(tiny_checkpoint, config, device="cpu")


@pytest.fixture(scope="session")
def gpt2_tokenizer():
    """GPT-2 tokenizer."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("gpt2")
