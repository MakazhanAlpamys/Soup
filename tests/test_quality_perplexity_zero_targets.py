"""Zero causal targets means perplexity is unavailable, not a perfect 1.0.

A one-token row has no next-token target, so there is no loss to turn into
a perplexity. The scorer returns None for such rows (keeping row order),
``--score-only`` writes a null ``_perplexity_score``, and a perplexity
threshold removes the row instead of letting it pass on a fake 1.0.
"""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

TEXTS = ["a", "the", "hello world"]


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    import torch

    from tests._tiny_hf_models import build_gpt2, build_tokenizer

    torch.manual_seed(42)
    torch.set_num_threads(1)
    tokenizer = build_tokenizer()
    tokenizer.padding_side = "right"
    # Precondition: the first two rows really have zero causal targets.
    assert [len(tokenizer(t)["input_ids"]) for t in TEXTS] == [1, 1, 4]
    model_dir = tmp_path_factory.mktemp("tiny-gpt2") / "model"
    tokenizer.save_pretrained(model_dir)
    build_gpt2(tokenizer).save_pretrained(model_dir)
    return str(model_dir)


def _write_rows(tmp_path, texts):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
    return rows


def _run_filter(tmp_path, monkeypatch, model_dir, texts, options):
    from typer.testing import CliRunner

    from soup_cli.cli import app

    monkeypatch.chdir(tmp_path)
    rows = _write_rows(tmp_path, texts)
    result = CliRunner().invoke(
        app,
        [
            "data", "filter", str(rows), "--field", "text",
            "--ppl-model", model_dir, *options,
            "--output", "out.jsonl",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    out = tmp_path / "out.jsonl"
    return [json.loads(line) for line in out.read_text().splitlines() if line.strip()]


def test_scorer_returns_none_for_zero_target_rows(tiny_model_dir):
    from soup_cli.utils.quality import compute_perplexity_scores

    scores = compute_perplexity_scores(TEXTS, model_name=tiny_model_dir)

    assert scores[0] is None
    assert scores[1] is None
    assert isinstance(scores[2], float)
    assert scores[2] > 1.0


def test_scorer_returns_none_for_empty_texts(tiny_model_dir):
    from soup_cli.utils.quality import compute_perplexity_scores

    # Empty strings tokenize to zero tokens. A batch of only empty texts
    # has zero width and must not reach the model.
    assert compute_perplexity_scores(["", ""], model_name=tiny_model_dir) == [
        None,
        None,
    ]
    mixed = compute_perplexity_scores(["", "hello world"], model_name=tiny_model_dir)
    assert mixed[0] is None
    assert isinstance(mixed[1], float)


def test_score_only_writes_null_for_zero_target_rows(
    tmp_path, monkeypatch, tiny_model_dir
):
    rows = _run_filter(
        tmp_path, monkeypatch, tiny_model_dir, TEXTS, ["--score-only"]
    )

    assert [row["text"] for row in rows] == TEXTS
    assert rows[0]["_perplexity_score"] is None
    assert rows[1]["_perplexity_score"] is None
    assert isinstance(rows[2]["_perplexity_score"], float)


def test_threshold_removes_zero_target_rows(tmp_path, monkeypatch, tiny_model_dir):
    rows = _run_filter(
        tmp_path, monkeypatch, tiny_model_dir, TEXTS, ["--perplexity", "1.01"]
    )

    kept = [row["text"] for row in rows]
    assert "a" not in kept
    assert "the" not in kept


def test_threshold_with_only_zero_target_rows(tmp_path, monkeypatch, tiny_model_dir):
    # Every score is None: the average must not divide by zero or crash.
    rows = _run_filter(
        tmp_path, monkeypatch, tiny_model_dir, ["a", "the"], ["--perplexity", "1.01"]
    )

    assert rows == []


def test_filter_by_quality_removes_unavailable_score(monkeypatch):
    from soup_cli.utils import quality

    monkeypatch.setattr(
        quality,
        "compute_perplexity_scores",
        lambda texts, model_name="gpt2": [None, 5.0],
    )
    data = [{"text": "a"}, {"text": "hello world"}]

    kept, removed = quality.filter_by_quality(
        data, perplexity_threshold=10.0, text_field="text"
    )

    assert kept == [{"text": "hello world"}]
    assert removed == [{"text": "a"}]
