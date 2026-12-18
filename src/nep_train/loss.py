"""Supervised fine-tuning with a masked, token-weighted negative log-likelihood.

Ported from entropy-rl `src/baselines_sft/sft.py` (spec sections 5.5, 5.7 and 8).

Eq. E3.1: for an example with tokens x_1..x_L and target mask m (1 for the target
tokens, 0 for the prompt and for padding),

    NLL = - sum_j m_{j+1} * log p(x_{j+1} | x_1..x_j).

Only target tokens are trained. Losses are summed over tokens and divided by the
number of target tokens in the whole optimizer step (token-weighted), so splitting a
step into microbatches does not change the update.
"""

from typing import Any

import torch


def first_target_position(loss_mask: torch.Tensor) -> int | None:
    """The first position j that predicts a target token in any row, or None if none does.

    Ported from entropy-rl `first_action_position`. Position j predicts token j + 1,
    so this is the first column where loss_mask[:, j + 1] is set. Logits are needed
    only from here on: `target_logprobs` keeps length - j positions.
    """
    positions = loss_mask[:, 1:].any(dim=0).nonzero()
    return int(positions[0]) if len(positions) else None


def target_logprobs(model: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Log-probability of each next token, kept only where that token is a target token.

    Ported from entropy-rl `action_token_logprobs`, without the temperature
    argument (SFT uses temperature 1.0, which leaves the logits unchanged).

    Position j holds log p(x_{j+1} | x_1..x_j) times loss_mask[j + 1]. Logits are needed
    only from the first position that predicts a target token, so `logits_to_keep`
    skips the long prompt; the kept logits use positions x vocabulary x 4 bytes in
    fp32, which is what limits the SFT batch size on a small GPU.

    Args:
        model: A causal language model.
        batch: The output of `nep_train.batches.make_batch`.

    Returns:
        A [batch, length - 1] tensor.
    """
    ids = batch["input_ids"]
    target_mask = batch["loss_mask"][:, 1:]
    out = torch.zeros(target_mask.shape, device=ids.device)
    start = first_target_position(batch["loss_mask"])
    if start is None:
        return out
    keep = ids.shape[1] - start
    logits = model(
        input_ids=ids, attention_mask=batch["attention_mask"], logits_to_keep=keep
    ).logits
    logprobs = logits[:, :-1].float().log_softmax(-1)
    chosen = logprobs.gather(-1, ids[:, start + 1 :].unsqueeze(-1)).squeeze(-1)
    out[:, start:] = chosen * target_mask[:, start:]
    return out


def masked_nll(
    model: Any, batch: dict[str, torch.Tensor], mask_key: str = "loss_mask"
) -> tuple[torch.Tensor, int]:
    """Eq. E3.1: the summed NLL over the tokens of one mask, and how many tokens that is.

    Ported from entropy-rl `masked_nll`. `mask_key` picks the mask: "loss_mask" for
    all target tokens, "changed_mask" for the changed ones. Log-probabilities are
    computed over all target tokens and then summed under the chosen mask.
    """
    logprobs = target_logprobs(model, batch)
    mask = batch[mask_key][:, 1:]
    return -(logprobs * mask).sum(), int(mask.sum())


def sft_step(
    model: Any,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    microbatches: list[dict[str, torch.Tensor]],
    *,
    max_grad_norm: float,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    """One optimizer step over several microbatches, weighted by target tokens.

    Ported from entropy-rl `sft_step`. Each microbatch contributes its NLL sum divided
    by the target tokens of the whole step, so the gradient equals that of one batch
    holding every sequence. The model's train/eval mode is left as the caller set it.

    Change from entropy-rl: autocast uses `autocast_dtype` and is off when it is None,
    so bf16 can run without a scaler. The caller passes a scaler that is enabled only
    for float16.

    Args:
        model: A causal language model.
        optimizer: The optimizer over the trainable parameters.
        scaler: A gradient scaler; disabled unless `autocast_dtype` is float16.
        microbatches: The batches of this optimizer step.
        max_grad_norm: Gradient clipping norm.
        autocast_dtype: float16, bfloat16, or None for no autocast.

    Returns:
        "train_nll" (mean per target token), "target_tokens", "grad_norm" (before
        clipping), "loss_scale" (1.0 without a scaler) and "skipped" (1.0 when the
        scaler lowered its scale during this step, else 0.0).

    Raises:
        FloatingPointError: If a microbatch NLL is not finite, or if the gradient norm is
            not finite while the scaler is disabled. With an enabled scaler (fp16), a
            non-finite gradient is instead an overflow that the scaler skips.
    """
    total = sum(int(mb["loss_mask"][:, 1:].sum()) for mb in microbatches)
    assert total > 0, "The step has no target tokens."
    optimizer.zero_grad(set_to_none=True)
    summed = 0.0
    for microbatch in microbatches:
        device_type = microbatch["input_ids"].device.type
        with torch.autocast(device_type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            nll, _ = masked_nll(model, microbatch)
        if not torch.isfinite(nll):
            raise FloatingPointError(f"The microbatch NLL is not finite: {nll.item()}")
        scaler.scale(nll / total).backward()
        summed += nll.item()
    scaler.unscale_(optimizer)
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
    if not scaler.is_enabled() and not torch.isfinite(grad_norm):
        # Without a scaler nothing skips this step: the update would write NaN into the
        # weights, and a later checkpoint would keep them. So stop before the update.
        raise FloatingPointError(f"The gradient norm is not finite: {float(grad_norm)}")
    scale_before = scaler.get_scale() if scaler.is_enabled() else 1.0
    scaler.step(optimizer)
    scaler.update()
    scale_after = scaler.get_scale() if scaler.is_enabled() else 1.0
    return {
        "train_nll": summed / total,
        "target_tokens": float(total),
        "grad_norm": float(grad_norm),
        "loss_scale": float(scale_after),
        "skipped": 1.0 if scale_after < scale_before else 0.0,
    }


def validation_nll(
    model: Any,
    batches: list[dict[str, torch.Tensor]],
    *,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    """Mean NLL per token over the batches, for changed, copied and all target tokens.

    Ported from entropy-rl `validation_nll`, run in eval mode; the mode is restored.
    Each batch needs only one forward pass: the per-position log-probabilities of all
    target tokens are summed under three masks. "changed" uses `changed_mask`,
    "copied" uses `loss_mask - changed_mask` and "all" uses `loss_mask`.

    A single batch may hold no changed token, but the batches together must.

    Returns:
        A dict with keys "changed", "copied" and "all".
    """
    was_training = model.training
    model.eval()
    try:
        sums = {"changed": 0.0, "copied": 0.0, "all": 0.0}
        counts = {"changed": 0, "copied": 0, "all": 0}
        with torch.no_grad():
            for batch in batches:
                device_type = batch["input_ids"].device.type
                with torch.autocast(
                    device_type, dtype=autocast_dtype, enabled=autocast_dtype is not None
                ):
                    logprobs = target_logprobs(model, batch)
                masks = {
                    "changed": batch["changed_mask"][:, 1:],
                    "copied": (batch["loss_mask"] - batch["changed_mask"])[:, 1:],
                    "all": batch["loss_mask"][:, 1:],
                }
                for name, mask in masks.items():
                    sums[name] += -(logprobs * mask).sum().item()
                    counts[name] += int(mask.sum())
        assert counts["changed"] > 0, "The validation batches hold no changed token."
        assert counts["copied"] > 0, "The validation batches hold no copied token."
        return {name: sums[name] / counts[name] for name in sums}
    finally:
        model.train(was_training)
