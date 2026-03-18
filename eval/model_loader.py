"""Load litgpt checkpoints and wrap them for lm-evaluation-harness.

Checkpoint format (from dumb-llm-training):
    {out_dir}/step-{iter:08d}/checkpoint.pt
    Contains: {"model": state_dict, "optimizer": ..., "iter": int}

Requires lm-eval >= 0.4.0 for TemplateLM.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from lm_eval.api.model import TemplateLM
from lm_eval.api.registry import register_model


@dataclass
class EvalModelConfig:
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    block_size: int = 1024
    vocab_size: int = 50257
    bias: bool = False


def load_model_config(config_path: str) -> EvalModelConfig:
    """Load model architecture config from a YAML file.

    Expects a top-level 'model' key with architecture fields.
    """
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    model_section = raw.get("model", raw)
    return EvalModelConfig(
        n_layer=model_section.get("n_layer", 12),
        n_head=model_section.get("n_head", 12),
        n_embd=model_section.get("n_embd", 768),
        block_size=model_section.get("block_size", 1024),
        vocab_size=model_section.get("vocab_size", 50257),
        bias=model_section.get("bias", False),
    )


def load_litgpt_model(
    checkpoint_dir: str, config: EvalModelConfig, device: str = "cpu"
) -> "GPT":
    """Load a litgpt GPT model from a training checkpoint.

    Args:
        checkpoint_dir: Path to checkpoint directory (contains checkpoint.pt)
        config: Model architecture config
        device: Device to load model onto

    Returns:
        GPT model in eval mode
    """
    from litgpt import GPT, Config

    litgpt_config = Config(
        block_size=config.block_size,
        n_layer=config.n_layer,
        n_embd=config.n_embd,
        vocab_size=config.vocab_size,
        n_head=config.n_head,
        bias=config.bias,
        padding_multiple=1,
    )

    model = GPT(litgpt_config)

    checkpoint_path = Path(checkpoint_dir) / "checkpoint.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint.pt not found in {checkpoint_dir}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model"]

    # Handle possible DDP/FSDP wrapper prefixes
    cleaned = {}
    for k, v in state_dict.items():
        k = k.removeprefix("_forward_module.")
        cleaned[k] = v

    model.load_state_dict(cleaned)
    model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded model: {total_params / 1e6:.1f}M params from {checkpoint_dir}")

    return model


@register_model("litgpt")
class LitGPTLM(TemplateLM):
    """lm-evaluation-harness wrapper for litgpt GPT models.

    Usage with lm-eval CLI:
        lm_eval --model litgpt --model_args checkpoint=...,config=...

    Usage programmatically:
        model = LitGPTLM(checkpoint="path/to/step-00010000", config="configs/gpt2_small.yaml")
        results = lm_eval.simple_evaluate(model=model, tasks=["lambada_openai"])
    """

    def __init__(
        self,
        checkpoint: str,
        config: str,
        batch_size: int = 1,
        max_gen_toks: int = 256,
        device: str = "cuda",
    ):
        super().__init__()
        self._batch_size = int(batch_size)
        self._max_gen_toks = int(max_gen_toks)
        self._device = torch.device(device)

        model_config = load_model_config(config)
        self.model = load_litgpt_model(checkpoint, model_config, str(self._device))
        self._max_length = model_config.block_size

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def max_gen_toks(self):
        return self._max_gen_toks

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return self._device

    def tok_encode(self, string: str, add_special_tokens: bool | None = None, **kwargs):
        if add_special_tokens is None:
            add_special_tokens = False
        return self.tokenizer.encode(string, add_special_tokens=add_special_tokens)

    def tok_decode(self, tokens, skip_special_tokens=True):
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    def _loglikelihood_tokens(self, requests, disable_tqdm=False, **kwargs):
        results = []

        for request in tqdm(requests, disable=disable_tqdm, desc="loglikelihood"):
            # requests are tuples: ((ctx_str, cont_str), ctx_enc, cont_enc)
            _strings, ctx_tokens, cont_tokens = request

            full_tokens = list(ctx_tokens) + list(cont_tokens)
            if len(full_tokens) > self.max_length:
                full_tokens = full_tokens[-self.max_length :]
            cont_len = len(cont_tokens)

            if len(full_tokens) <= 1 or cont_len == 0:
                results.append((0.0, True))
                continue

            input_ids = torch.tensor(
                [full_tokens], dtype=torch.long, device=self._device
            )

            with torch.no_grad():
                logits = self.model(input_ids)

            # logits[i] predicts token[i+1]
            shift_logits = logits[0, :-1]
            shift_labels = torch.tensor(
                full_tokens[1:], dtype=torch.long, device=self._device
            )

            # float32 for numerical stability in log_softmax
            log_probs = torch.log_softmax(shift_logits.float(), dim=-1)
            token_log_probs = log_probs.gather(
                1, shift_labels.unsqueeze(1)
            ).squeeze(1)

            # Sum only continuation token log-probs
            cont_log_probs = token_log_probs[-cont_len:]
            total_log_prob = cont_log_probs.sum().item()

            greedy_tokens = log_probs[-cont_len:].argmax(dim=-1)
            is_greedy = bool(
                (greedy_tokens == shift_labels[-cont_len:]).all().item()
            )

            results.append((total_log_prob, is_greedy))

        return results

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        results = []

        for request in tqdm(requests, disable=disable_tqdm, desc="rolling_ll"):
            (text,) = request.args
            token_ids = self.tok_encode(text)

            # Prepend EOT as context for the first token
            token_ids = [self.eot_token_id] + token_ids

            total_ll = 0.0
            # Sliding window over the full sequence
            for start in range(0, len(token_ids) - 1, self.max_length):
                end = min(start + self.max_length, len(token_ids))
                window = token_ids[start:end]

                if len(window) <= 1:
                    break

                input_ids = torch.tensor(
                    [window], dtype=torch.long, device=self._device
                )
                with torch.no_grad():
                    logits = self.model(input_ids)

                shift_logits = logits[0, :-1]
                shift_labels = torch.tensor(
                    window[1:], dtype=torch.long, device=self._device
                )
                log_probs = torch.log_softmax(shift_logits.float(), dim=-1)
                token_log_probs = log_probs.gather(
                    1, shift_labels.unsqueeze(1)
                ).squeeze(1)
                total_ll += token_log_probs.sum().item()

            results.append(total_ll)

        return results

    def generate_until(self, requests, disable_tqdm=False):
        results = []

        for request in tqdm(requests, disable=disable_tqdm, desc="generate"):
            context, gen_kwargs = request.args
            until = gen_kwargs.get("until", [])
            max_gen = gen_kwargs.get("max_gen_toks", self.max_gen_toks)

            context_tokens = self.tok_encode(context)
            max_ctx = self.max_length - max_gen
            if len(context_tokens) > max_ctx:
                context_tokens = context_tokens[-max_ctx:]

            input_ids = torch.tensor(
                [context_tokens], dtype=torch.long, device=self._device
            )
            generated = []

            for _ in range(max_gen):
                with torch.no_grad():
                    logits = self.model(input_ids)
                next_token = logits[0, -1].argmax().item()
                generated.append(next_token)

                if next_token == self.eot_token_id:
                    break

                text_so_far = self.tok_decode(generated)
                if any(s in text_so_far for s in until):
                    break

                next_tensor = torch.tensor(
                    [[next_token]], dtype=torch.long, device=self._device
                )
                input_ids = torch.cat([input_ids, next_tensor], dim=1)
                if input_ids.shape[1] > self.max_length:
                    input_ids = input_ids[:, -self.max_length :]

            text = self.tok_decode(generated)
            for s in until:
                idx = text.find(s)
                if idx >= 0:
                    text = text[:idx]

            results.append(text)

        return results
