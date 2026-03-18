"""Tests for CLI entry points — argument parsing and end-to-end runs."""

import json

import pytest
import yaml

from eval.run_benchmarks import parse_args as parse_benchmark_args, load_benchmark_config
from eval.perplexity import parse_args as parse_perplexity_args
from eval.generate import parse_args as parse_generate_args


class TestBenchmarkArgParsing:
    def test_required_args(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["prog", "--checkpoint", "/path/to/ckpt", "--config", "configs/gpt2_small.yaml"],
        )
        args = parse_benchmark_args()
        assert args.checkpoint == "/path/to/ckpt"
        assert args.config == "configs/gpt2_small.yaml"

    def test_task_override(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            [
                "prog",
                "--checkpoint", "/ckpt",
                "--config", "cfg.yaml",
                "--tasks", "lambada_openai,hellaswag",
            ],
        )
        args = parse_benchmark_args()
        assert args.tasks == "lambada_openai,hellaswag"

    def test_defaults(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["prog", "--checkpoint", "/ckpt", "--config", "cfg.yaml"],
        )
        args = parse_benchmark_args()
        assert args.device == "cuda"
        assert args.batch_size == 1
        assert args.tasks is None
        assert args.output is None


class TestBenchmarkConfigLoading:
    def test_load_benchmarks_yaml(self, tmp_path):
        config_file = tmp_path / "benchmarks.yaml"
        config_file.write_text(
            yaml.dump({"tasks": ["lambada_openai", "hellaswag"], "num_fewshot": 0})
        )
        config = load_benchmark_config(str(config_file))
        assert config["tasks"] == ["lambada_openai", "hellaswag"]
        assert config["num_fewshot"] == 0

    def test_load_default_benchmarks(self):
        """The shipped benchmarks.yaml should load."""
        config = load_benchmark_config("configs/benchmarks.yaml")
        assert "tasks" in config
        assert len(config["tasks"]) > 0


class TestPerplexityArgParsing:
    def test_required_args(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            [
                "prog",
                "--checkpoint", "/ckpt",
                "--config", "cfg.yaml",
                "--data", "data.txt",
            ],
        )
        args = parse_perplexity_args()
        assert args.checkpoint == "/ckpt"
        assert args.config == "cfg.yaml"
        assert args.data == "data.txt"

    def test_defaults(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            [
                "prog",
                "--checkpoint", "/ckpt",
                "--config", "cfg.yaml",
                "--data", "data.txt",
            ],
        )
        args = parse_perplexity_args()
        assert args.device == "cuda"
        assert args.stride is None
        assert args.output is None


class TestGenerateArgParsing:
    def test_required_args(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["prog", "--checkpoint", "/ckpt", "--config", "cfg.yaml"],
        )
        args = parse_generate_args()
        assert args.checkpoint == "/ckpt"
        assert args.config == "cfg.yaml"

    def test_defaults(self, monkeypatch):
        monkeypatch.setattr(
            "sys.argv",
            ["prog", "--checkpoint", "/ckpt", "--config", "cfg.yaml"],
        )
        args = parse_generate_args()
        assert args.prompts == "prompts/default.yaml"
        assert args.max_tokens == 200
        assert args.temperature == 0.8
        assert args.top_k == 50


class TestPerplexityCLIEndToEnd:
    def test_run_perplexity(self, tiny_checkpoint, tiny_config_path, tmp_path):
        """End-to-end: compute perplexity on a small text file."""
        text_file = tmp_path / "sample.txt"
        text_file.write_text("The quick brown fox jumps over the lazy dog. " * 5)

        output_file = tmp_path / "results.json"

        from eval.perplexity import main
        import sys

        sys.argv = [
            "prog",
            "--checkpoint", tiny_checkpoint,
            "--config", tiny_config_path,
            "--data", str(text_file),
            "--output", str(output_file),
            "--device", "cpu",
        ]
        main()

        assert output_file.exists()
        results = json.loads(output_file.read_text())
        assert "perplexity" in results
        assert results["perplexity"] > 0
        assert results["num_tokens"] > 0


class TestGenerateCLIEndToEnd:
    def test_run_generate(self, tiny_checkpoint, tiny_config_path, tmp_path):
        """End-to-end: generate text from prompts."""
        prompts_file = tmp_path / "prompts.yaml"
        prompts_file.write_text(
            yaml.dump(
                {
                    "prompts": [
                        {"name": "test", "text": "Once upon a time"},
                    ]
                }
            )
        )

        output_file = tmp_path / "generations.txt"

        from eval.generate import main
        import sys

        sys.argv = [
            "prog",
            "--checkpoint", tiny_checkpoint,
            "--config", tiny_config_path,
            "--prompts", str(prompts_file),
            "--output", str(output_file),
            "--device", "cpu",
            "--max-tokens", "10",
        ]
        main()

        assert output_file.exists()
        content = output_file.read_text()
        assert "test" in content
        assert "Once upon a time" in content
