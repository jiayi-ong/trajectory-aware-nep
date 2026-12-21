import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from train_fixtures import tiny_model_dir, tiny_tokenizer  # noqa: E402

pytestmark = pytest.mark.torch


def test_tiny_tokenizer_is_fast_and_deterministic() -> None:
    a, b = tiny_tokenizer(), tiny_tokenizer()
    assert a.is_fast and a.pad_token == "<pad>"
    text = "def f(x):\n    return x\n"
    assert a(text)["input_ids"] == b(text)["input_ids"]
    assert a.decode(a(text)["input_ids"]) == text


def test_tiny_model_dir_loads(tmp_path) -> None:
    folder = tiny_model_dir(tmp_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(folder)
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    assert model.config.num_hidden_layers == 2
    assert model.config.vocab_size == len(tokenizer)
