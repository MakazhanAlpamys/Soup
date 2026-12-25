"""Perplexity scores must not depend on batch size or padding side."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")


def test_left_padding_scores_match_across_batch_sizes(tmp_path):
    import torch

    from soup_cli.utils.quality import compute_perplexity_scores
    from tests._tiny_hf_models import build_gpt2, build_tokenizer

    texts = ["hello world", "the quick brown fox jumps"]
    torch.manual_seed(42)
    tokenizer = build_tokenizer()
    tokenizer.save_pretrained(tmp_path)
    build_gpt2(tokenizer).save_pretrained(tmp_path)

    config_path = tmp_path / "tokenizer_config.json"
    settings = json.loads(config_path.read_text(encoding="utf-8"))
    settings["padding_side"] = "left"
    config_path.write_text(json.dumps(settings), encoding="utf-8")

    alone = compute_perplexity_scores(texts, str(tmp_path), batch_size=1)
    paired = compute_perplexity_scores(texts, str(tmp_path), batch_size=2)

    assert paired == pytest.approx(alone, rel=1e-5)
