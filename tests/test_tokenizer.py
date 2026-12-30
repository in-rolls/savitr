"""Test that the engine keeps the tokenizer shipped with the model."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from savitr.mlx_ocr import MLXSuryaOCR

pytest.importorskip("transformers")

VOCAB = {"<unk>": 0, "a": 1, "b": 2, " ": 3, "\n": 4, "Ġ": 5, "Ċ": 6}


@pytest.fixture
def model_dir(tmp_path):
    """Write a character-level tokenizer labeled the way Surya labels its own."""
    tokenizer = {
        "version": "1.0",
        "added_tokens": [],
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "."},
            "behavior": "Isolated",
            "invert": False,
        },
        "decoder": {"type": "Fuse"},
        "model": {"type": "WordLevel", "vocab": VOCAB, "unk_token": "<unk>"},
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "TokenizersBackend"})
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    return tmp_path


def test_engine_uses_the_shipped_tokenizer(model_dir, monkeypatch):
    from transformers import AutoTokenizer

    class Detokenizer:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

    loaded = AutoTokenizer.from_pretrained(model_dir)
    loaded.stopping_criteria = object()
    processor = SimpleNamespace(tokenizer=loaded, detokenizer=Detokenizer(loaded))

    mlx_vlm = ModuleType("mlx_vlm")
    mlx_vlm.load = lambda path: (None, processor)
    mlx_vlm.generate = None
    prompt_utils = ModuleType("mlx_vlm.prompt_utils")
    prompt_utils.apply_chat_template = lambda *args, **kwargs: "prompt"
    utils = ModuleType("mlx_vlm.utils")
    utils.load_config = lambda path: {}
    monkeypatch.setitem(sys.modules, "mlx_vlm", mlx_vlm)
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", prompt_utils)
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", utils)

    engine = MLXSuryaOCR(str(model_dir))

    tokenizer = engine.processor.tokenizer
    assert tokenizer("a b\n")["input_ids"] == [1, 3, 2, 4]
    assert tokenizer.stopping_criteria is loaded.stopping_criteria
    assert engine.processor.detokenizer.tokenizer is tokenizer
