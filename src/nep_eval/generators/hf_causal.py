"""Hugging Face causal language model backend. The only module that imports torch."""

import re
from importlib import metadata
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

from nep_eval.config import ModelConfig
from nep_eval.generators.adapter import adapter_sha256
from nep_eval.generators.base import GenerationRequest, GenerationResult
from nep_eval.generators.quantization import bnb_settings
from nep_eval.generators.trim import trim_generated

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


def _bitsandbytes_version() -> str | None:
    """Return the installed bitsandbytes version, or None if it is not installed."""
    try:
        return metadata.version("bitsandbytes")
    except metadata.PackageNotFoundError:
        return None


class HFCausalGenerator:
    """Generates text with a Hugging Face causal LM on one device.

    All requests in one generate() call must share max_new_tokens, stop_string
    and decoding settings. Sampling is only allowed with a single request, so
    that one seed fully determines the output.
    """

    def __init__(self, model: ModelConfig, device: str) -> None:
        # A branch or tag name can move, so only a full commit hash pins the
        # weights and tokenizer. Checked before any download.
        for field, value in (("revision", model.revision),
                             ("tokenizer_revision", model.tokenizer_revision)):
            if not _COMMIT_HASH.fullmatch(value):
                raise ValueError(f"model.{field} must be a 40-character lowercase hex commit hash, "
                                 f"got {value!r}")
        if model.precision not in _DTYPES:
            raise ValueError(f"Unknown precision: {model.precision!r}")
        if device == "cpu":
            if model.precision != "float32":
                raise ValueError(f"{model.precision} is not supported on cpu; use float32")
        elif device.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise ValueError(f"Device {device!r} requested but CUDA is not available")
        else:
            raise ValueError(f"Device must be 'cpu' or 'cuda:<i>', got {device!r}")

        if model.adapter_path is not None:
            # Checked before any download, so a wrong adapter fails fast.
            actual = adapter_sha256(Path(model.adapter_path))
            if actual != model.adapter_sha256:
                raise ValueError(f"adapter checksum mismatch for {model.adapter_path}: "
                                 f"expected {model.adapter_sha256}, found {actual}")

        self.model_config = model
        self.device = torch.device(device)
        self.tokenizer_identity = f"{model.tokenizer_id}@{model.tokenizer_revision}"

        self.tokenizer = AutoTokenizer.from_pretrained(
            model.tokenizer_id, revision=model.tokenizer_revision
        )
        # Left padding keeps the prompt end next to the first generated token.
        self.tokenizer.padding_side = "left"
        self.pad_token_set_to_eos = False
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.pad_token_set_to_eos = True

        # Raises for an unknown quantization or an unsupported precision pairing.
        self.bnb_settings = bnb_settings(model.quantization, model.precision)
        if self.bnb_settings is None:
            self.model = AutoModelForCausalLM.from_pretrained(
                model.model_id, revision=model.revision, torch_dtype=_DTYPES[model.precision]
            )
            self.model.to(self.device)
        else:
            # bitsandbytes places the quantized weights itself, so .to() is not called.
            # The compute dtype string is mapped to the torch dtype here (no torch in
            # quantization.py).
            kwargs = dict(self.bnb_settings)
            if "bnb_4bit_compute_dtype" in kwargs:
                kwargs["bnb_4bit_compute_dtype"] = _DTYPES[kwargs["bnb_4bit_compute_dtype"]]
            self.model = AutoModelForCausalLM.from_pretrained(
                model.model_id, revision=model.revision, torch_dtype=_DTYPES[model.precision],
                quantization_config=BitsAndBytesConfig(**kwargs),
                device_map={"": str(self.device)},
            )
        if model.adapter_path is not None:
            from peft import PeftModel  # imported only here: peft is needed only with an adapter
            adapted = PeftModel.from_pretrained(self.model, model.adapter_path)
            # PEFT only warns when the adapter's keys do not match the model. LoRA B starts
            # at zero, so a B that is still all zero was not loaded (or never trained), and
            # the model would silently stay the base model.
            unloaded = [name for name, weight in adapted.named_parameters() if "lora_B" in name and not weight.any()]
            if unloaded:
                raise ValueError(f"adapter {model.adapter_path} leaves {len(unloaded)} LoRA B weights all zero, "
                                 f"so it does not change the model: {unloaded[:3]}")
            # Merged so generation runs at base-model speed and the model is a plain causal LM.
            self.model = adapted.merge_and_unload()
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        """Count tokens without special tokens, matching how prompts are encoded."""
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def warm_up(self) -> None:
        """Run one greedy 1-token generation so one-time costs are not timed."""
        inputs = self.tokenizer(["warm-up"], return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            self.model.generate(
                **inputs, max_new_tokens=1, do_sample=False, pad_token_id=self.tokenizer.pad_token_id
            )
        self.synchronize()

    def generate(self, requests: list[GenerationRequest]) -> list[GenerationResult]:
        """Generate one completion per request, in request order.

        A prompt's stop string is its closing fence, which is longer when the file itself
        contains backticks. Stop strings apply to a whole model call, so a batch with
        different ones makes one call per stop string. In a shared call, a file that
        contains a shorter fence would be cut off at it.
        """
        stop_strings = sorted({r.stop_string for r in requests})
        if len(stop_strings) > 1:
            results_by_key = {}
            for stop_string in stop_strings:
                for result in self.generate([r for r in requests if r.stop_string == stop_string]):
                    results_by_key[(result.example_id, result.candidate_index)] = result
            return [results_by_key[(r.example_id, r.candidate_index)] for r in requests]

        first = requests[0]
        for r in requests:
            assert (r.max_new_tokens, r.stop_string, r.decoding) == (
                first.max_new_tokens, first.stop_string, first.decoding
            ), "All requests in a batch must share generation settings"
        decoding = first.decoding

        # Built from library defaults on purpose: the checkpoint's own
        # generation_config.json (e.g. repetition_penalty) must not change outputs.
        config = GenerationConfig(
            max_new_tokens=first.max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            stop_strings=[first.stop_string],
        )
        if decoding.strategy == "greedy":
            config.do_sample = False
        elif decoding.strategy == "sample":
            assert len(requests) == 1, "Sampling requires batch size 1"
            assert first.seed is not None, "Sampling requires a seed"
            config.do_sample = True
            config.temperature = decoding.temperature
            config.top_k = decoding.top_k
            config.top_p = decoding.top_p
            torch.manual_seed(first.seed)
        else:
            raise ValueError(f"Unknown decoding strategy: {decoding.strategy!r}")

        # add_special_tokens=False matches count_tokens().
        inputs = self.tokenizer(
            [r.prompt_text for r in requests],
            return_tensors="pt", padding=True, add_special_tokens=False,
        ).to(self.device)
        padded_length = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs, generation_config=config, tokenizer=self.tokenizer
            )

        eos_ids = {self.tokenizer.eos_token_id}
        results = []
        for i, request in enumerate(requests):
            row_ids = output_ids[i, padded_length:].tolist()
            # The stop string may start in the prompt (see trim_generated). The
            # explicit slice start avoids text[-0:], which would be the whole text.
            tail_length = len(request.stop_string) - 1
            context_tail = request.prompt_text[max(0, len(request.prompt_text) - tail_length):]
            ids, stop_reason = trim_generated(
                row_ids, eos_ids, request.stop_string, context_tail, request.max_new_tokens,
                lambda token_ids: self.tokenizer.decode(token_ids, skip_special_tokens=False),
            )
            raw_output = self.tokenizer.decode(ids, skip_special_tokens=False)
            results.append(GenerationResult(
                example_id=request.example_id,
                candidate_index=request.candidate_index,
                raw_output=raw_output,
                prompt_token_count=int(inputs["attention_mask"][i].sum().item()),
                generated_token_ids=ids,
                generated_token_count=len(ids),
                stop_reason=stop_reason,
                hit_max_new_tokens=stop_reason == "max_new_tokens",
            ))
        return results

    def synchronize(self) -> None:
        """Wait for pending CUDA work. Does nothing on cpu."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def reset_peak_memory(self) -> None:
        """Reset CUDA peak memory counters. Does nothing on cpu."""
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory(self) -> dict[str, int]:
        """Return peak CUDA memory in bytes, or an empty dict on cpu."""
        if self.device.type != "cuda":
            return {}
        return {
            "allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "reserved_bytes": torch.cuda.max_memory_reserved(self.device),
        }

    def device_info(self) -> dict:
        """Describe the model, library versions and device for the run record."""
        m = self.model_config
        # The commit Hugging Face actually loaded, to check against model_revision.
        resolved = getattr(self.model.config, "_commit_hash", None)
        info: dict = {
            "resolved_model_commit": resolved,
            "resolved_model_commit_reason": (
                None if resolved is not None else "model.config._commit_hash is not available"),
            "device": str(self.device),
            "model_id": m.model_id,
            "model_revision": m.revision,
            "tokenizer_id": m.tokenizer_id,
            "tokenizer_revision": m.tokenizer_revision,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "pad_token_set_to_eos": self.pad_token_set_to_eos,
            "quantization": m.quantization,
            "bnb_settings": self.bnb_settings,
            "bitsandbytes_version": _bitsandbytes_version(),
            "adapter_path": m.adapter_path,
            "adapter_sha256": m.adapter_sha256,
            # Shown for transparency only. generate() ignores it and uses an explicit config.
            "checkpoint_generation_config_ignored": self.model.generation_config.to_dict(),
        }
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            info.update(
                cuda_version=torch.version.cuda,
                gpu_name=props.name,
                gpu_total_memory_bytes=props.total_memory,
                gpu_count=torch.cuda.device_count(),
            )
        return info
