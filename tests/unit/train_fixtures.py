"""Tiny tokenizer and model for training tests. Everything is built in memory; nothing is downloaded."""

from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

TINY_REVISION = "0" * 40  # Fake pin. Local folders ignore the revision.

_CORPUS = Path(__file__).parent.parent / "fixtures" / "trajectories.jsonl"


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    """Trains a byte-level BPE with vocabulary 400 on the trajectory fixture file."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator([_CORPUS.read_text(encoding="utf-8")], trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>")


def tiny_model_dir(tmp_path: Path) -> Path:
    """Saves a tiny seeded Llama model and the tiny tokenizer to one folder."""
    tokenizer = tiny_tokenizer()
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        pad_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    folder = tmp_path / "tiny_model"
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return folder
