"""Run lm-evaluation-harness benchmarks on a litgpt checkpoint.

Usage:
    python -m eval.run_benchmarks \
        --checkpoint ~/projects/dumb-llm-training/out/gpt2-small/step-00010000 \
        --config configs/gpt2_small.yaml \
        --tasks lambada_openai,hellaswag,piqa,arc_easy,winogrande \
        --output results/gpt2-small-step10k.json
"""

import argparse
import json
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run lm-eval benchmarks on a litgpt checkpoint"
    )
    parser.add_argument(
        "--checkpoint", required=True, help="Path to checkpoint directory"
    )
    parser.add_argument("--config", required=True, help="Path to model config YAML")
    parser.add_argument(
        "--tasks",
        default=None,
        help="Comma-separated task names (overrides benchmarks.yaml)",
    )
    parser.add_argument(
        "--benchmarks",
        default="dumb-llm-eval/configs/benchmarks.yaml",
        help="Path to benchmarks YAML config for task list and settings (default: dumb-llm-eval/configs/benchmarks.yaml)",
    )
    parser.add_argument(
        "--output",
        default="results/benchmarks.json",
        help="Path to save results JSON (default: results/benchmarks.json)",
    )
    parser.add_argument("--device", default="cuda", help="Device (default: cuda)")
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Batch size (default: 1)"
    )
    parser.add_argument(
        "--num-fewshot", type=int, default=None, help="Number of few-shot examples"
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=None,
        help="Limit number of examples per task (int for count, float for fraction)",
    )
    return parser.parse_args()


def load_benchmark_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()

    checkpoint = str(Path(args.checkpoint).expanduser().resolve())
    config = str(Path(args.config).expanduser().resolve())

    # Determine tasks
    tasks = None
    num_fewshot = args.num_fewshot
    limit = args.limit

    if args.tasks:
        tasks = args.tasks.split(",")
    elif args.benchmarks:
        bench_config = load_benchmark_config(args.benchmarks)
        tasks = bench_config.get("tasks", [])
        if num_fewshot is None:
            num_fewshot = bench_config.get("num_fewshot")
        if limit is None:
            limit = bench_config.get("limit")

    if not tasks:
        tasks = ["lambada_openai", "hellaswag", "piqa", "arc_easy", "winogrande"]
        print(f"No tasks specified, using defaults: {tasks}")

    # Import here so --help is fast
    import lm_eval

    from eval.model_loader import LitGPTLM

    print(f"Loading model from {checkpoint}")
    model = LitGPTLM(
        checkpoint=checkpoint,
        config=config,
        batch_size=args.batch_size,
        device=args.device,
    )

    print(f"Running tasks: {tasks}")
    results = lm_eval.simple_evaluate(
        model=model,
        tasks=tasks,
        num_fewshot=num_fewshot,
        limit=limit,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("Results:")
    print("=" * 60)
    for task_name, task_results in results["results"].items():
        print(f"\n{task_name}:")
        for metric, value in sorted(task_results.items()):
            if metric != "alias" and not metric.endswith("_stderr"):
                stderr_key = f"{metric}_stderr"
                stderr = task_results.get(stderr_key, "")
                stderr_str = f" ± {stderr:.4f}" if isinstance(stderr, float) else ""
                if isinstance(value, float):
                    print(f"  {metric}: {value:.4f}{stderr_str}")
                else:
                    print(f"  {metric}: {value}")

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results["results"], f, indent=2, default=str)
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
