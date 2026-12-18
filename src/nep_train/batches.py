"""Token encoding and batching for training examples (spec sections 5.5 and 5.7)."""

from dataclasses import dataclass

import torch
from transformers import PreTrainedTokenizerFast


@dataclass(frozen=True)
class EncodedExample:
    """One example as token ids and two masks of the same length.

    Attributes:
        input_ids: Prompt ids followed by target ids.
        loss_mask: 1 on target tokens, 0 on prompt tokens.
        changed_mask: 1 on target tokens that overlap a changed span.
    """

    input_ids: list[int]
    loss_mask: list[int]
    changed_mask: list[int]


def encode_example(
    tokenizer: PreTrainedTokenizerFast,
    prompt_text: str,
    target_text: str,
    changed_spans: list[tuple[int, int]],
) -> EncodedExample:
    """Tokenises the prompt and the target separately and joins the ids.

    Separate tokenisation keeps the prompt ids identical to what the inference
    generator feeds the model (spec section 5.7). Tokenising jointly could merge
    tokens across the boundary. No EOS token is added, because inference stops at
    the closing fence.

    A target token counts as changed when its character range overlaps a span.
    Overlap is used, not containment, because byte-level tokens can include a
    leading space or newline next to the changed characters.

    Args:
        tokenizer: A fast tokenizer, needed for character offsets.
        prompt_text: The rendered prompt.
        target_text: The training target (label, newline, closing fence).
        changed_spans: Half-open [start, end) character spans inside the target.

    Returns:
        The encoded example.
    """
    assert tokenizer.is_fast, "Character offsets need a fast tokenizer."
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    target = tokenizer(target_text, add_special_tokens=False, return_offsets_mapping=True)
    target_ids = target["input_ids"]
    changed = [
        int(any(start < span_end and span_start < end for span_start, span_end in changed_spans))
        for start, end in target["offset_mapping"]
    ]
    return EncodedExample(
        input_ids=list(prompt_ids) + list(target_ids),
        loss_mask=[0] * len(prompt_ids) + [1] * len(target_ids),
        changed_mask=[0] * len(prompt_ids) + changed,
    )


def make_batch(
    examples: list[EncodedExample], pad_token_id: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """Right-pads examples into "input_ids", "attention_mask", "loss_mask" and "changed_mask".

    Ported from entropy-rl `src/baselines_sft/sft.py` (`action_batch`), with the
    added changed_mask. Right padding keeps every real token at its usual
    position; with causal attention the padding after a sequence cannot affect
    its real tokens.

    Args:
        examples: The examples of one microbatch.
        pad_token_id: Id used to fill the padding positions.
        device: Device for the returned tensors.

    Returns:
        A dict of integer tensors, each of shape (batch, longest length).
    """
    width = max(len(e.input_ids) for e in examples)
    ids = [e.input_ids + [pad_token_id] * (width - len(e.input_ids)) for e in examples]
    attention = [[1] * len(e.input_ids) + [0] * (width - len(e.input_ids)) for e in examples]
    loss = [e.loss_mask + [0] * (width - len(e.loss_mask)) for e in examples]
    changed = [e.changed_mask + [0] * (width - len(e.changed_mask)) for e in examples]
    for e, row in zip(examples, attention, strict=True):
        assert len(e.input_ids) == len(e.loss_mask) == len(e.changed_mask), "Each token needs one value per mask."
        assert sum(e.loss_mask) <= sum(row)
        assert all(c <= m for c, m in zip(e.changed_mask, e.loss_mask, strict=True))
    return {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": torch.tensor(attention, device=device),
        "loss_mask": torch.tensor(loss, device=device),
        "changed_mask": torch.tensor(changed, device=device),
    }


def split_step(examples: list[EncodedExample], microbatch: int) -> list[list[EncodedExample]]:
    """Splits one optimiser step's examples into consecutive microbatches, in order."""
    return [examples[i : i + microbatch] for i in range(0, len(examples), microbatch)]
