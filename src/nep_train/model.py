"""Model settings for training (spec 5.7)."""

from collections.abc import Callable

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

from nep_train.config import FamilyConfig


def precision_settings(precision: str) -> tuple[torch.dtype | None, bool]:
    """Returns the autocast dtype and whether the gradient scaler is on, for a precision.

    float16 (the T4) needs a gradient scaler, because small gradients underflow in
    fp16. bfloat16 (the L4) has the exponent range of fp32, so it needs no scaler.
    float32 runs without autocast and is used only for CPU tests.

    Args:
        precision: "float32", "bfloat16" or "float16".

    Returns:
        The autocast dtype (None means no autocast) and True if the scaler is enabled.

    Raises:
        ValueError: For any other precision.
    """
    settings = {
        "float32": (None, False),
        "bfloat16": (torch.bfloat16, False),
        "float16": (torch.float16, True),
    }
    if precision not in settings:
        raise ValueError(f"Unknown precision {precision!r}; expected one of {sorted(settings)}.")
    return settings[precision]


def load_tokenizer(family: FamilyConfig) -> PreTrainedTokenizerFast:
    """Loads the family's pinned tokenizer, with `load_tokenizer_from`.

    Args:
        family: The family config.

    Returns:
        A fast tokenizer with a pad token.
    """
    return load_tokenizer_from(family.tokenizer_id, family.tokenizer_revision)


def load_tokenizer_from(name_or_path: str, revision: str | None) -> PreTrainedTokenizerFast:
    """Loads a fast tokenizer. A missing pad token is set to the EOS token.

    Padding positions are masked out of the loss and the attention, so which token fills
    them does not change training. `00_prepare_data` calls this directly for a local
    tokenizer folder in tests, which has no revision.

    Args:
        name_or_path: A Hugging Face model ID or a local folder.
        revision: The commit to load, or None for a local folder.

    Returns:
        A fast tokenizer with a pad token.
    """
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, revision=revision)
    assert tokenizer.is_fast, "The training code needs a fast tokenizer (offset mappings)."
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def token_counter(tokenizer: PreTrainedTokenizerFast) -> Callable[[str], int]:
    """Returns a function that counts the tokens of a text exactly as inference does.

    The count leaves out special tokens, as `HFCausalGenerator.count_tokens` does: the
    generator feeds the prompt without them. So the fit rule and the prompt builder
    measure the same lengths in training and in scoring.

    Args:
        tokenizer: The family's tokenizer.

    Returns:
        A function from a text to its number of tokens.
    """

    def count_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return count_tokens


def make_model_factory(family: FamilyConfig) -> Callable[[int], torch.nn.Module]:
    """Returns `make_model(seed)`, which builds a fresh LoRA model on `family.device`.

    Each call loads the base model from the local Hugging Face cache in the precision's
    dtype (fp32 for float32), because a copy kept in memory would double the GPU memory
    and a reload costs only seconds per run. Gradient checkpointing is on and the KV cache
    is off, which is what training needs. `torch.manual_seed(seed)` runs immediately
    before `get_peft_model`, so the LoRA initialisation depends only on the seed.

    The base weights are frozen in the autocast dtype; the adapters stay float32, so the
    optimizer updates full-precision weights.

    Args:
        family: The family config.

    Returns:
        A function from a seed to a PEFT model.
    """
    autocast_dtype, _ = precision_settings(family.precision)
    dtype = autocast_dtype or torch.float32
    lora = LoraConfig(
        r=family.lora.rank,
        lora_alpha=family.lora.alpha,
        lora_dropout=family.lora.dropout,
        target_modules=family.lora.targets,
        task_type="CAUSAL_LM",
    )

    def make_model(seed: int) -> torch.nn.Module:
        base = AutoModelForCausalLM.from_pretrained(
            family.model_id, revision=family.revision, torch_dtype=dtype
        )
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.config.use_cache = False
        base.to(family.device)
        torch.manual_seed(seed)
        model = get_peft_model(base, lora)
        trainable = {n: p.dtype for n, p in model.named_parameters() if p.requires_grad}
        assert trainable, "The model has no trainable parameters."
        assert all(d == torch.float32 for d in trainable.values()), "Adapter parameters must be float32."
        return model

    return make_model
