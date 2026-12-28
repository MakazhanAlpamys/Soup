"""Native encoder numerics, configuration, training and embedding artifacts (#1993)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def embedding_config(**training):
    from soup_cli.config.schema import SoupConfig

    return SoupConfig(
        base="local/bert", backend="mlx", task="embedding",
        data={"train": "pairs.jsonl", "format": "embedding", "max_length": 64},
        training={"quantization": "none", "rewind_log": False, **training},
    )


def bert_config():
    return {
        "model_type": "bert", "vocab_size": 24, "hidden_size": 8,
        "intermediate_size": 12, "num_hidden_layers": 2, "num_attention_heads": 2,
        "max_position_embeddings": 16, "type_vocab_size": 2,
        "layer_norm_eps": 1e-5, "hidden_act": "gelu",
        "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
        "position_embedding_type": "absolute", "pad_token_id": 0,
    }


def hf_weights():
    """Independent, deterministic standard BERT names; no pretrained download."""
    rng = np.random.default_rng(123)
    weights = {}

    def matrix(name, shape):
        weights[name] = rng.normal(0, 0.15, shape).astype(np.float32)

    def norm(name):
        weights[name + ".weight"] = rng.uniform(0.8, 1.2, 8).astype(np.float32)
        weights[name + ".bias"] = rng.normal(0, 0.03, 8).astype(np.float32)

    for name, count in [("word", 24), ("position", 16), ("token_type", 2)]:
        matrix(f"embeddings.{name}_embeddings.weight", (count, 8))
    norm("embeddings.LayerNorm")
    for index in range(2):
        prefix = f"encoder.layer.{index}."
        for name in ["attention.self.query", "attention.self.key", "attention.self.value",
                     "attention.output.dense", "intermediate.dense", "output.dense"]:
            out_dim, in_dim = (12, 8) if name == "intermediate.dense" else (
                (8, 12) if name == "output.dense" else (8, 8)
            )
            matrix(prefix + name + ".weight", (out_dim, in_dim))
            matrix(prefix + name + ".bias", (out_dim,))
        norm(prefix + "attention.output.LayerNorm")
        norm(prefix + "output.LayerNorm")
    return weights


def numpy_bert(weights, ids, mask, token_types=None):
    """Float64 BERT oracle written from matrix equations, independent of MLX."""
    values = {name: value.astype(np.float64) for name, value in weights.items()}

    def norm(hidden, prefix):
        mean = hidden.mean(-1, keepdims=True)
        variance = ((hidden - mean) ** 2).mean(-1, keepdims=True)
        return (hidden - mean) / np.sqrt(variance + 1e-5) * values[prefix + ".weight"] + (
            values[prefix + ".bias"]
        )

    def dense(hidden, prefix):
        return hidden @ values[prefix + ".weight"].T + values[prefix + ".bias"]

    if token_types is None:
        token_types = np.zeros_like(ids)
    hidden = (
        values["embeddings.word_embeddings.weight"][ids]
        + values["embeddings.position_embeddings.weight"][np.arange(ids.shape[1])]
        + values["embeddings.token_type_embeddings.weight"][token_types]
    )
    hidden = norm(hidden, "embeddings.LayerNorm")
    for index in range(2):
        prefix = f"encoder.layer.{index}."
        query, key, value = [
            dense(hidden, prefix + "attention.self." + name).reshape(
                len(ids), ids.shape[1], 2, 4,
            ).transpose(0, 2, 1, 3)
            for name in ["query", "key", "value"]
        ]
        scores = (query @ key.transpose(0, 1, 3, 2)) / 2
        scores = np.where(mask[:, None, None, :], scores, -np.inf)
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        attended = (probs @ value).transpose(0, 2, 1, 3).reshape(hidden.shape)
        hidden = norm(hidden + dense(attended, prefix + "attention.output.dense"),
                      prefix + "attention.output.LayerNorm")
        expanded = dense(hidden, prefix + "intermediate.dense")
        erf = np.vectorize(math.erf, otypes=[float])
        activated = 0.5 * expanded * (1 + erf(expanded / math.sqrt(2)))
        hidden = norm(hidden + dense(activated, prefix + "output.dense"),
                      prefix + "output.LayerNorm")
    return hidden


@pytest.fixture
def native():
    return pytest.importorskip("mlx.core")


def make_tiny(mx):
    from soup_cli.utils.mlx_bert import load_bert_weights, make_bert

    model = make_bert(bert_config())
    load_bert_weights(model, {key: mx.array(value) for key, value in hf_weights().items()})
    model.eval()
    return model


def test_public_embedding_config_and_dispatch():
    from soup_cli.trainer.mlx_routing import resolve_trainer

    cfg = embedding_config(batch_size=2)
    trainer, _ = resolve_trainer(cfg)
    assert trainer.__name__ == "MLXEmbeddingTrainerWrapper"
    assert cfg.training.rewind_log is False


@pytest.mark.parametrize("field,value", [
    ("quantization", "4bit"), ("rewind_log", True), ("curriculum", True),
    ("use_galore", True), ("embedding_temperature", float("inf")),
])
def test_unapplied_settings_are_refused_by_field(field, value):
    embedding_config(batch_size=2)
    with pytest.raises(ValueError, match=field):
        embedding_config(batch_size=2, **{field: value})


def test_configuration_defaults_are_not_changed():
    from soup_cli.config.schema import TrainingConfig

    assert TrainingConfig().rewind_log is True
    assert TrainingConfig().quantization == "4bit"


@pytest.mark.parametrize("section,field,value", [
    ("data", "train_on_responses_only", False),
    ("data", "chat_template", "chatml"),
    ("training.lora", "use_dora", True),
    ("training.lora", "rank_pattern", {"query": 4}),
    ("training", "loss_watchdog_patience", 6),
    ("training", "embedding_margin", 1.),
    ("training", "loraplus_lr_ratio", 16.),
    ("training", "save_strategy", "epoch"),
    ("training", "prefix_tree", True),
])
def test_unused_controls_refuse_the_field_without_changing_defaults(section, field, value):
    from soup_cli.config.schema import SoupConfig

    original = embedding_config(batch_size=2)
    assert SoupConfig(**original.model_dump()).model_dump() == original.model_dump()
    raw = original.model_dump()
    destination = raw
    for name in section.split("."):
        destination = destination[name]
    destination[field] = value
    with pytest.raises(ValueError, match=field):
        SoupConfig(**raw)


@pytest.mark.parametrize("mode", ["mean", "cls", "last"])
def test_bert_matches_independent_numpy_with_padding_and_token_types(native, mode):
    from soup_cli.utils.mlx_embedding_native import pool_embeddings

    ids = np.array([[1, 4, 2, 0], [1, 5, 6, 2]], dtype=np.int32)
    mask = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.int32)
    types = np.array([[0, 0, 1, 0], [0, 1, 1, 1]], dtype=np.int32)
    model = make_tiny(native)
    output = model(native.array(ids), native.array(mask), native.array(types))
    expected = numpy_bert(hf_weights(), ids, mask, types)
    np.testing.assert_allclose(np.array(output), expected, atol=2e-6, rtol=2e-5)
    pooled = pool_embeddings(output, native.array(mask), mode)
    reference = expected[:, 0] if mode == "cls" else (
        expected[np.arange(2), mask.sum(-1) - 1] if mode == "last"
        else (expected * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    )
    reference /= np.maximum(np.linalg.norm(reference, axis=-1, keepdims=True), 1e-12)
    np.testing.assert_allclose(np.array(pooled), reference, atol=2e-6, rtol=2e-5)
    changed = ids.copy()
    changed[0, -1] = 19
    control = model(native.array(changed), native.array(mask), native.array(types))
    np.testing.assert_allclose(np.array(control)[0, :3], np.array(output)[0, :3], atol=1e-6)


@pytest.mark.parametrize("change", [{"model_type": "roberta"}, {"is_decoder": True},
                                   {"position_embedding_type": "relative_key"},
                                   {"hidden_size": 9}, {"quantization": {"bits": 4}}])
def test_unqualified_encoder_config_is_refused(change):
    from soup_cli.utils.mlx_bert import validate_bert_config

    with pytest.raises(ValueError, match="BERT|bert|quantiz"):
        validate_bert_config({**bert_config(), **change})


def test_missing_extra_or_wrong_shape_weights_are_not_partial_loads(native):
    from soup_cli.utils.mlx_bert import load_bert_weights, make_bert

    good = {key: native.array(value) for key, value in hf_weights().items()}
    for bad in [{k: v for k, v in good.items() if k != "embeddings.LayerNorm.bias"},
                {**good, "unqualified.weight": native.zeros((8, 8))},
                {**good, "embeddings.LayerNorm.bias": native.zeros((9,))}]:
        with pytest.raises(ValueError, match="weight|tensor|shape"):
            load_bert_weights(make_bert(bert_config()), bad)


@pytest.mark.parametrize("kind", ["contrastive", "triplet", "cosine"])
def test_loss_value_and_gradient_against_independent_oracle(native, kind):
    from soup_cli.utils.mlx_embedding_native import embedding_loss

    anchor = np.array([[.3, -.2, .8], [-.4, .5, .1], [.2, .4, -.6]], dtype=np.float32)
    positive = np.array([[.1, .6, .3], [-.5, .1, .4], [.8, -.2, .1]], dtype=np.float32)
    negative = positive[::-1].copy()

    def reference(values):
        if kind == "cosine":
            return (1 - (values * positive).sum(-1)).mean()
        if kind == "triplet":
            return np.maximum(0, ((values-positive)**2).sum(-1)
                              - ((values-negative)**2).sum(-1) + .5).mean()
        logits = values @ positive.T / .2
        maximum = logits.max(-1)
        logsumexp = maximum + np.log(np.exp(logits - maximum[:, None]).sum(-1))
        return (logsumexp - np.diag(logits)).mean()

    def objective(values):
        return embedding_loss(values, native.array(positive), native.array(negative),
                              kind=kind, temperature=.2, margin=.5)

    loss, gradient = native.value_and_grad(objective)(native.array(anchor))
    assert float(loss) == pytest.approx(reference(anchor.astype(float)), rel=2e-6, abs=2e-7)
    numeric = np.zeros_like(anchor, dtype=float)
    for index in np.ndindex(anchor.shape):
        left, right = anchor.astype(float), anchor.astype(float)
        left[index] -= 1e-5
        right[index] += 1e-5
        numeric[index] = (reference(right) - reference(left)) / 2e-5
    np.testing.assert_allclose(np.array(gradient), numeric, rtol=2e-5, atol=2e-6)


def test_contrastive_batch_one_and_zero_pooling(native):
    from soup_cli.utils.mlx_embedding_native import embedding_loss, pool_embeddings

    with pytest.raises(ValueError, match="batch_size >= 2"):
        embedding_loss(native.ones((1, 3)), native.ones((1, 3)), kind="contrastive")
    result = pool_embeddings(native.zeros((2, 3, 4)), native.ones((2, 3)), "mean")
    assert native.isfinite(result).all().item()
    assert native.array_equal(result, native.zeros((2, 4))).item()


def test_zero_norm_pooling_has_the_finite_normalize_gradient(native):
    from soup_cli.utils.mlx_embedding_native import pool_embeddings

    gradient = native.grad(lambda hidden: pool_embeddings(
        hidden, native.ones((2, 3)), "mean",
    ).sum())(native.zeros((2, 3, 4)))
    assert native.isfinite(gradient).all().item()
    np.testing.assert_allclose(np.array(gradient), np.full((2, 3, 4), 1e12 / 3), rtol=1e-5)


def test_real_lora_gradients_updates_and_unchanged_frozen_tensors(native):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    from soup_cli.config.schema import LoraConfig
    from soup_cli.utils.mlx_bert import apply_encoder_lora
    from soup_cli.utils.mlx_embedding_native import embedding_loss, pool_embeddings

    model = make_tiny(native)
    before = {key: np.array(value).copy() for key, value in tree_flatten(model.parameters())}
    native.random.seed(42)
    targets = apply_encoder_lora(
        model, LoraConfig(r=2, alpha=4, dropout=0, target_modules=["query", "value"]),
    )
    assert targets == ["self_attn.q_proj", "self_attn.v_proj"]
    trainable = {key: np.array(value).copy()
                 for key, value in tree_flatten(model.trainable_parameters())}
    assert len(trainable) == 8 and all("lora_" in key for key in trainable)
    ids = native.array([[1, 4, 2], [1, 5, 2], [1, 6, 2]])
    pos = native.array([[1, 7, 2], [1, 8, 2], [1, 9, 2]])
    mask = native.ones_like(ids)

    def objective(encoder):
        return embedding_loss(pool_embeddings(encoder(ids, mask), mask, "mean"),
                              pool_embeddings(encoder(pos, mask), mask, "mean"),
                              kind="contrastive", temperature=.2)

    initial = np.array(pool_embeddings(model(ids, mask), mask, "mean"))
    optimizer = optim.Adam(learning_rate=.02)
    for _ in range(4):
        loss, gradients = nn.value_and_grad(model, objective)(model)
        assert native.isfinite(loss).item()
        optimizer.update(model, gradients)
        native.eval(model.parameters(), optimizer.state)
    after = dict(tree_flatten(model.parameters()))
    for key, value in before.items():
        mapped = key.replace(".q_proj.", ".q_proj.linear.").replace(
            ".v_proj.", ".v_proj.linear.",
        )
        np.testing.assert_array_equal(np.array(after[mapped]), value)
    for key, value in trainable.items():
        assert not np.array_equal(np.array(after[key]), value), key
    assert not np.allclose(np.array(pool_embeddings(model(ids, mask), mask, "mean")), initial)


@pytest.fixture
def local_base(native, tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    base = tmp_path / "base"
    base.mkdir()
    config = {**bert_config(), "max_position_embeddings": 64, "architectures": ["BertModel"]}
    weights = hf_weights()
    weights["embeddings.position_embeddings.weight"] = np.random.default_rng(17).normal(
        0, .15, (64, 8),
    ).astype(np.float32)
    (base / "config.json").write_text(json.dumps(config))
    native.save_safetensors(str(base / "model.safetensors"), {
        key: native.array(value) for key, value in weights.items()
    })
    words = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", "a", "b", "c", "d", "e", "f", "g", "h",
             "i", "j", "k", "l", "query", "passage", ":", "test", "other", "one", "two", "three"]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)},
                                           unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]",
                                  cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]")
    fast.save_pretrained(base)
    return base


@pytest.fixture
def adapter_encoder(native, local_base, monkeypatch):
    import mlx.nn as nn
    import mlx.optimizers as optim

    from soup_cli.config.schema import LoraConfig
    from soup_cli.utils.mlx_bert import apply_encoder_lora
    from soup_cli.utils.mlx_embedding_io import NativeEmbeddingEncoder, load_base
    from soup_cli.utils.mlx_embedding_native import embedding_loss, pool_embeddings

    monkeypatch.chdir(local_base.parent)
    model, tokenizer, base = load_base(str(local_base))
    native.random.seed(42)
    lora = LoraConfig(r=2, alpha=4, dropout=0, target_modules=["query", "value"])
    targets = apply_encoder_lora(model, lora)
    ids = native.array([[1, 4, 2], [1, 5, 2], [1, 6, 2]])
    pos = native.array([[1, 7, 2], [1, 8, 2], [1, 9, 2]])
    mask = native.ones_like(ids)

    def objective(encoder):
        return embedding_loss(pool_embeddings(encoder(ids, mask), mask, "mean"),
                              pool_embeddings(encoder(pos, mask), mask, "mean"),
                              kind="contrastive", temperature=.2)

    optimizer = optim.Adam(learning_rate=.02)
    for _ in range(8):
        _, gradients = nn.value_and_grad(model, objective)(model)
        optimizer.update(model, gradients)
        native.eval(model.parameters(), optimizer.state)
    contract = {"base": base, "pooling": "mean", "max_length": 64,
                "lora": lora.model_dump(mode="json"), "targets": targets, "completed_updates": 8}
    return NativeEmbeddingEncoder(model, tokenizer, "mean", 64, base, contract), contract


def test_adapter_publication_and_fresh_process_reload(native, adapter_encoder, tmp_path):
    from mlx.utils import tree_flatten

    from soup_cli.utils.mlx_embedding import encode_texts, load_embedding_encoder
    from soup_cli.utils.mlx_embedding_io import SIDECAR, WEIGHTS, load_base, save_embedding_encoder

    encoder, contract = adapter_encoder
    texts = ["a b", "c d e", "f"]
    expected = np.array(encode_texts(encoder, texts, batch_size=2))
    output = tmp_path / "output"
    record = save_embedding_encoder(output, encoder.model, encoder.tokenizer, contract)
    metadata = json.loads((output / SIDECAR).read_text())
    payload = output / "embedding_bundles" / metadata["bundle"]
    assert record["adapter_bytes"] == (payload / WEIGHTS).stat().st_size
    weights = native.load(str(payload / WEIGHTS))
    assert set(weights) == dict(tree_flatten(encoder.model.trainable_parameters())).keys()
    assert all(key.endswith((".lora_a", ".lora_b")) for key in weights)
    assert not (output / "config.json").exists()
    reloaded = load_embedding_encoder(output)
    np.testing.assert_allclose(np.array(encode_texts(reloaded, texts)), expected, atol=1e-6)
    # An actual base-only control must lose a measured nonzero adapter effect.
    base_model, tokenizer, identity = load_base(contract["base"]["path"])
    base_view = SimpleNamespace(model=base_model, tokenizer=tokenizer,
                                pooling="mean", max_length=64)
    assert not np.allclose(np.array(encode_texts(base_view, texts)), expected, atol=1e-5)
    assert identity == contract["base"]
    moved = tmp_path / "relocated-base"
    Path(contract["base"]["path"]).rename(moved)
    with pytest.raises(ValueError, match="base unavailable"):
        load_embedding_encoder(output)
    code = ("import json,sys; from soup_cli.utils.mlx_embedding import "
            "load_embedding_encoder,encode_texts; "
            "e=load_embedding_encoder(sys.argv[1],base=sys.argv[2]); "
            "print(json.dumps(encode_texts(e,json.loads(sys.argv[3])).tolist()))")
    command = [sys.executable, "-c", code, str(output), str(moved), json.dumps(texts)]
    result = subprocess.run(command,
                            capture_output=True, text=True, timeout=60,
                            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                 "PYTHONPATH": str(Path(__file__).parents[1] / "src")})
    assert result.returncode == 0, result.stdout + result.stderr
    actual = json.loads(result.stdout.strip().splitlines()[-1])
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_safetensors_optional_metadata_and_invalid_values(native, tmp_path):
    from soup_cli.utils.mlx_embedding_io import load_tensors

    path = tmp_path / "weights.safetensors"
    native.save_safetensors(str(path), {"control": native.array([1., 2.])})
    assert native.array_equal(load_tensors(path)["control"], native.array([1., 2.])).item()
    raw = path.read_bytes()
    length = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + length])
    header["__metadata__"] = {"format": True}
    changed = json.dumps(header).encode()
    path.write_bytes(len(changed).to_bytes(8, "little") + changed + raw[8 + length:])
    with pytest.raises(ValueError, match="invalid safetensors metadata"):
        load_tensors(path)


@pytest.mark.parametrize(("header", "cause"), [
    pytest.param(b'{"tensor":', json.JSONDecodeError, id="malformed-json"),
    pytest.param(b'{"tensor":"\xff"}', UnicodeDecodeError, id="invalid-utf8"),
    pytest.param(None, RecursionError, id="deeply-nested"),
])
def test_invalid_safetensors_header_names_the_file(native, tmp_path, header, cause):
    from soup_cli.utils.mlx_embedding_io import load_tensors

    if header is None:
        depth = sys.getrecursionlimit() + 100
        header = b'{"tensor":' + b"[" * depth + b"0" + b"]" * depth + b"}"
    path = tmp_path / "weights.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header)
    with pytest.raises(ValueError, match=r"weights\.safetensors.*safetensors header") as error:
        load_tensors(path)
    assert isinstance(error.value.__cause__, cause)


@pytest.mark.parametrize("field", ["base", "adapter", "tokenizer_files", "lora", "targets",
                                   "pooling", "normalization", "max_length"])
def test_missing_contract_fields_refused_before_base_loading(
    native, adapter_encoder, tmp_path, monkeypatch, field,
):
    import soup_cli.utils.mlx_embedding_io as io

    encoder, contract = adapter_encoder
    output = tmp_path / "output"
    io.save_embedding_encoder(output, encoder.model, encoder.tokenizer, contract)
    data = json.loads((output / io.SIDECAR).read_text())
    del data[field]
    (output / io.SIDECAR).write_text(json.dumps(data))

    def forbidden(*args, **kwargs):
        pytest.fail("malformed sidecar reached base loading")

    monkeypatch.setattr(io, "load_base", forbidden)
    with pytest.raises(ValueError, match="contract fields"):
        io.load_embedding_encoder(output)


def test_publication_failure_preserves_previous_generation(native, adapter_encoder, tmp_path,
                                                          monkeypatch):
    import soup_cli.utils.mlx_embedding_io as io
    import soup_cli.utils.paths as paths

    encoder, contract = adapter_encoder
    output = tmp_path / "output"
    io.save_embedding_encoder(output, encoder.model, encoder.tokenizer, contract)
    before = (output / io.SIDECAR).read_bytes()

    def interrupted(*args, **kwargs):
        raise OSError("controlled publication interruption")

    monkeypatch.setattr(paths, "atomic_write_text", interrupted)
    with pytest.raises(OSError, match="controlled"):
        io.save_embedding_encoder(output, encoder.model, encoder.tokenizer,
                                   {**contract, "completed_updates": 9})
    assert (output / io.SIDECAR).read_bytes() == before
    assert len(list((output / "embedding_bundles").iterdir())) == 1
    assert io.load_embedding_encoder(output).metadata["completed_updates"] == 8


def test_encode_validation_empty_order_and_mode_rng(native, adapter_encoder):
    from soup_cli.utils.mlx_embedding import encode_texts

    encoder, _ = adapter_encoder
    encoder.model.train()
    native.random.seed(77)
    state = [np.array(value).copy() for value in native.random.state]
    vectors = encode_texts(encoder, ["a", "b c", "d e f"], batch_size=2)
    assert encoder.model.training
    for previous, now in zip(state, native.random.state):
        np.testing.assert_array_equal(previous, np.array(now))
    assert vectors.shape == (3, 8)
    assert encode_texts(encoder, []).shape == (0, 8)
    np.testing.assert_allclose(np.array(vectors[0]), np.array(encode_texts(encoder, ["a"])[0]),
                               atol=1e-6)
    for invalid in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="batch_size"):
            encode_texts(encoder, [], batch_size=invalid)
    with pytest.raises(ValueError, match="input 1"):
        encode_texts(encoder, ["a", " "])


@pytest.mark.parametrize("module,function,kwargs", [
    ("soup_cli.commands.chat", "_load_model", {"model_path": "__artifact__", "base_model": None,
                                              "is_adapter": False, "device": "cpu"}),
    ("soup_cli.commands.infer", "_load_model", {"model_path": "__artifact__", "base_model": None,
                                               "device": "cpu"}),
    ("soup_cli.commands.serve", "_load_model", {"model_path": "__artifact__", "base_model": None,
                                               "is_adapter": False, "device": "cpu"}),
    ("soup_cli.utils.mlx", "load_mlx_model", {"model_path": "__artifact__"}),
    ("soup_cli.utils.live_eval", "load_model_and_tokenizer", {"model_id": "__artifact__"}),
    ("soup_cli.utils.unsloth", "load_model_and_tokenizer",
     {"model_name": "__artifact__", "max_seq_length": 64}),
])
def test_lm_consumers_refuse_before_model_import(tmp_path, module, function, kwargs):
    import importlib

    root = tmp_path / "encoder"
    root.mkdir()
    (root / "embedding_model.json").write_text("{}")
    arguments = {key: str(root) if value == "__artifact__" else value
                 for key, value in kwargs.items()}
    with pytest.raises(ValueError, match="load_embedding_encoder.*encode_texts"):
        getattr(importlib.import_module(module), function)(**arguments)


def test_embedding_artifact_cannot_be_loaded_as_a_runtime_adapter(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import soup_cli.commands.serve as serve

    calls = []
    monkeypatch.setattr(serve, "_load_runtime_adapter",
                        lambda model, path, name: calls.append(name) or model)
    token = "tool_token_" + "a1B2c3D4" * 4
    app = serve._create_app(
        model_obj=object(), tokenizer=object(), device="cpu", model_name="base",
        max_tokens_default=8, adapter_dir=str(tmp_path), auth_token=token,
    )
    headers = {"Authorization": f"Bearer {token}"}
    root = tmp_path / "encoder"
    root.mkdir()
    (root / "adapter_config.json").write_text("{}")
    (root / "embedding_model.json").write_text("{}")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/v1/adapters/load", headers=headers, json={"name": "encoder", "path": str(root)},
        )
        assert response.status_code == 400, response.text
        assert "load_embedding_encoder and encode_texts" in response.json()["detail"]
        assert calls == []
        compatible = tmp_path / "ordinary"
        compatible.mkdir()
        (compatible / "adapter_config.json").write_text("{}")
        response = client.post(
            "/v1/adapters/load", headers=headers,
            json={"name": "ordinary", "path": str(compatible)},
        )
        assert response.status_code == 200, response.text
    assert calls == ["ordinary"]


def test_window_budget_tails_and_private_shuffle_rng():
    import random

    from soup_cli.utils.mlx_embedding_data import batch_indices, plan_windows

    state = random.getstate()
    contrastive = plan_windows(9, 4, 3, 2, 42, contrastive=True)
    assert len(contrastive) == 2
    assert [sum(map(len, window["chunks"])) for window in contrastive] == [8, 8]
    assert all(len(chunk) == 4 for window in contrastive for chunk in window["chunks"])
    partial = plan_windows(9, 4, 2, 2, 42, contrastive=False)
    assert [sum(map(len, window["chunks"])) for window in partial] == [8, 1, 8, 1]
    assert random.getstate() == state
    assert contrastive == plan_windows(9, 4, 3, 2, 42, contrastive=True)
    assert contrastive != plan_windows(9, 4, 3, 2, 43, contrastive=True)
    assert batch_indices(5, 2, contrastive=True, validation=True) == [[0, 1], [2, 3, 4]]
    assert batch_indices(2, 8, contrastive=True, validation=True) == [[0, 1]]


@pytest.mark.parametrize("split,kind", [("train", "triplet"), ("train", "contrastive"),
                                       ("train", "cosine"), ("validation", "triplet")])
def test_raw_negative_mix_refused_before_model_loading(tmp_path, monkeypatch, split, kind):
    import soup_cli.utils.mlx_embedding_io as io
    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper

    monkeypatch.chdir(tmp_path)
    good = [{"anchor": "a", "positive": "b", "negative": "c"},
            {"anchor": "d", "positive": "e", "negative": "f"}]
    mixed = [good[0], {"anchor": "d", "positive": "e", "negative": "  "}]
    data = {"train": mixed if split == "train" else good,
            "val": mixed if split == "validation" else []}

    def forbidden(*args, **kwargs):
        pytest.fail("invalid raw negatives reached model loading")

    monkeypatch.setattr(io, "load_base", forbidden)
    expected = (f"embedding {split} set: 1 of 2 rows have a 'negative' and 1 do not; "
                "negatives must be on every row (triplet) or on none (contrastive)")
    with pytest.raises(ValueError) as error:
        MLXEmbeddingTrainerWrapper(embedding_config(embedding_loss=kind, batch_size=2)).setup(data)
    assert str(error.value) == expected
    assert not (tmp_path / "outputs").exists()


def test_accumulation_matches_full_row_mean_and_eval_restores_state(native, adapter_encoder):
    from mlx.utils import tree_flatten

    from soup_cli.trainer.mlx_embedding import _batch_loss, accumulated_gradients, evaluate_rows
    from soup_cli.utils.mlx_embedding_data import prepare_rows

    encoder, _ = adapter_encoder
    rows = [{"anchor": "a", "positive": "d e f"},
            {"anchor": "a b c", "positive": "g"},
            {"anchor": "c d", "positive": "a f"}]
    encoded = prepare_rows(rows, encoder.tokenizer, 64, encoder.model.config, False)
    cfg = embedding_config(embedding_loss="cosine", batch_size=2)
    encoder.model.eval()
    import mlx.nn as nn

    expected, reference = nn.value_and_grad(encoder.model, _batch_loss)(
        encoder.model, encoded, encoder.tokenizer.pad_token_id, cfg.training, "cosine",
    )
    value, gradients = accumulated_gradients(encoder.model, [encoded[:2], encoded[2:]],
                                             encoder.tokenizer.pad_token_id, cfg.training, "cosine")
    assert value == pytest.approx(float(expected), rel=2e-5, abs=2e-7)
    for (name, actual), (other, target) in zip(tree_flatten(gradients), tree_flatten(reference)):
        assert name == other
        np.testing.assert_allclose(np.array(actual), np.array(target), rtol=2e-4, atol=2e-7)
    encoder.model.train()
    native.random.seed(52)
    state = [np.array(value).copy() for value in native.random.state]
    report = evaluate_rows(encoder.model, encoded, [[0, 1], [2]],
                           encoder.tokenizer.pad_token_id, cfg.training, "cosine")
    assert report["val_loss"] == pytest.approx(value, rel=2e-5, abs=2e-7)
    assert report["val_rows"] == 3 and report["val_batch_sizes"] == [2, 1]
    assert encoder.model.training
    for previous, now in zip(state, native.random.state):
        np.testing.assert_array_equal(previous, np.array(now))


@pytest.mark.parametrize("dropout", [0., .2])
def test_checkpointing_preserves_actual_gradients_with_dropout(native, dropout):
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from soup_cli.config.schema import LoraConfig
    from soup_cli.utils.mlx_bert import apply_encoder_lora, load_bert_weights, make_bert
    from soup_cli.utils.mlx_embedding_native import embedding_loss, pool_embeddings

    model = make_bert({**bert_config(), "hidden_dropout_prob": dropout,
                       "attention_probs_dropout_prob": dropout})
    load_bert_weights(model, {key: native.array(value) for key, value in hf_weights().items()})
    native.random.seed(12)
    apply_encoder_lora(model, LoraConfig(r=2, alpha=4, dropout=dropout))
    model.train()
    ids = native.array([[1, 4, 2], [1, 5, 2], [1, 6, 2]])
    pos = native.array([[1, 7, 2], [1, 8, 2], [1, 9, 2]])
    mask = native.ones_like(ids)

    def objective(encoder):
        return embedding_loss(pool_embeddings(encoder(ids, mask), mask, "mean"),
                              pool_embeddings(encoder(pos, mask), mask, "mean"),
                              kind="contrastive", temperature=.2)

    native.random.seed(42)
    loss, gradient = nn.value_and_grad(model, objective)(model)
    native.eval(loss, gradient)
    expected = {key: np.array(value).copy() for key, value in tree_flatten(gradient)}
    expected_state = [np.array(value).copy() for value in native.random.state]
    model.gradient_checkpointing = True
    native.random.seed(42)
    control, recomputed = nn.value_and_grad(model, objective)(model)
    assert float(control) == pytest.approx(float(loss), rel=2e-5, abs=2e-6)
    for key, value in tree_flatten(recomputed):
        np.testing.assert_allclose(np.array(value), expected[key], rtol=2e-4, atol=2e-6)
    for actual, target in zip(native.random.state, expected_state):
        np.testing.assert_array_equal(np.array(actual), target)


def training_config(base, output, **training):
    from soup_cli.config.schema import SoupConfig

    return SoupConfig(base=str(base), backend="mlx", task="embedding", output=str(output),
                      data={"train": str(base.parent / "pairs.jsonl"), "format": "embedding",
                            "max_length": 64, "val_split": .1},
                      training={"quantization": "none", "rewind_log": False, "epochs": 2,
                                "batch_size": 2, "gradient_accumulation_steps": 2, "lr": .01,
                                "lora": {"r": 2, "alpha": 4, "dropout": 0}, **training})


@pytest.mark.parametrize("kind", ["contrastive", "triplet", "cosine"])
def test_real_native_training_updates_saves_and_evaluates_every_row(
    native, local_base, tmp_path, monkeypatch, kind,
):
    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper
    from soup_cli.utils.mlx_embedding import encode_texts, load_embedding_encoder
    from soup_cli.utils.mlx_embedding_io import NativeEmbeddingEncoder

    monkeypatch.chdir(tmp_path)
    rows = [{"anchor": a, "positive": b, **({"negative": "other"} if kind == "triplet" else {})}
            for a, b in [("a", "d e"), ("b c", "f"), ("c", "g h"), ("d e", "a")]]
    val = [{"anchor": "a", "positive": "f"}, {"anchor": "b", "positive": "g h"},
           {"anchor": "c", "positive": "a b"}]
    cfg = training_config(local_base, tmp_path / "output", embedding_loss=kind,
                           eval_steps=1, save_steps=1)
    trainer = MLXEmbeddingTrainerWrapper(cfg)
    trainer.setup({"train": rows, "val": val})
    initial = np.array(encode_texts(NativeEmbeddingEncoder(
        trainer.model, trainer.tokenizer, "mean", 64, trainer.base, {},
    ), ["a", "b c"]))
    logged_rows = []
    tracker = SimpleNamespace(log_metrics=lambda **metrics: logged_rows.append(metrics))
    result = trainer.train(tracker=tracker, run_id="embedding-test")
    assert result["total_steps"] == 2 and result["seen_rows"] == 8
    assert logged_rows and all(row["kind"] == "train" for row in logged_rows)
    assert result["val_rows"] == 3
    assert [entry["update"] for entry in result["evaluations"]] == [1, 2]
    assert len(result["generations"]) == 2
    loaded = load_embedding_encoder(result["output_dir"])
    assert loaded.metadata["completed_updates"] == 2
    assert not np.allclose(np.array(encode_texts(loaded, ["a", "b c"])), initial, atol=1e-6)


def test_logged_lr_order_without_mlx(monkeypatch, tmp_path):
    """#3691 ordering on any runner, no MLX installed: a fake optimizer sets
    its scheduled rate inside update(), the way MLX does, and the loop must
    log the rate each update applied. Reading before update() logs the
    previous rate, so the first two values would both be 0.01. The real-MLX
    test below covers the same sequence on Apple Silicon."""
    import types

    from soup_cli.trainer import mlx_embedding as embedding_module

    applied_rates = [0.01, 0.0075, 0.005, 0.0025]

    class FakeOptimizer:
        def __init__(self):
            self.learning_rate = applied_rates[0]
            self.state = {}
            self.applied = []
            self._schedule = iter(applied_rates)

        def update(self, model, gradients):
            self.learning_rate = next(self._schedule)
            self.applied.append(self.learning_rate)

    optimizer = FakeOptimizer()

    def fake_module(name, **attrs):
        module = types.ModuleType(name)
        for attr, value in attrs.items():
            setattr(module, attr, value)
        monkeypatch.setitem(sys.modules, name, module)

    fake_module("mlx")
    fake_module("mlx.core", eval=lambda *args: None)
    fake_module(
        "soup_cli.trainer.mlx_optim",
        plan_optimizer=lambda **kwargs: SimpleNamespace(
            warnings=[], as_metadata=lambda: {},
        ),
        build_optimizer=lambda plan: optimizer,
    )
    fake_module(
        "soup_cli.trainer.mlx_sft",
        _clipping_optimizer=lambda opt, _max_norm: opt,
        _LossWatchdog=object,
        scheduled_eval_updates=lambda total, steps: [],
    )
    fake_module(
        "soup_cli.utils.mlx",
        restore_rng=lambda state: None,
        rng_snapshot=lambda: None,
    )
    fake_module(
        "soup_cli.utils.mlx_embedding_io",
        save_embedding_encoder=lambda output, model, tokenizer, contract: {
            "completed_updates": contract["completed_updates"],
        },
    )
    fake_module(
        "soup_cli.utils.seeding",
        resolve_training_seed=lambda tcfg: 0,
    )
    monkeypatch.setattr(
        embedding_module, "accumulated_gradients", lambda *args: (0.5, {}),
    )

    trainer = embedding_module.MLXEmbeddingTrainerWrapper(
        embedding_config(batch_size=2, lr=0.01, logging_steps=1),
    )
    trainer.model = SimpleNamespace(train=lambda *args: None, parameters=lambda: {})
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    trainer.train_rows = [
        {"anchor": "a", "positive": "b"}, {"anchor": "c", "positive": "d"},
    ]
    trainer.val_rows = []
    trainer.validation_groups = []
    trainer.kind = "cosine"
    trainer.batch_size = 2
    trainer.base = {}
    trainer.targets = []
    trainer.data_seed = 0
    trainer.output = tmp_path / "output"
    trainer.windows = [
        {"chunks": [[0, 1]], "epoch": 1, "end_epoch": False} for _ in range(4)
    ]
    logged_rows = []
    tracker = SimpleNamespace(log_metrics=lambda **metrics: logged_rows.append(metrics))
    result = trainer.train(tracker=tracker, run_id="embedding-lr-order-test")
    assert result["total_steps"] == 4
    assert [row["step"] for row in logged_rows] == [1, 2, 3, 4]
    assert optimizer.applied == applied_rates
    assert [row["lr"] for row in logged_rows] == applied_rates


def test_logged_lr_is_the_rate_applied_by_each_update(
    native, local_base, tmp_path, monkeypatch,
):
    """#3691: MLX sets the scheduled rate inside optimizer.update(), so
    reading it before the call logs the previous update's rate. With linear
    decay from 0.01 over 4 updates the applied rates are 0.01, 0.0075,
    0.005 and 0.0025; the old order logged 0.01 twice at the start."""
    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper

    monkeypatch.chdir(tmp_path)
    rows = [{"anchor": a, "positive": b}
            for a, b in [("a", "d e"), ("b c", "f"), ("c", "g h"), ("d e", "a")]]
    cfg = training_config(
        local_base, tmp_path / "output", embedding_loss="cosine",
        gradient_accumulation_steps=1, optimizer="adamw_torch",
        scheduler="linear", warmup_ratio=0, logging_steps=1,
    )
    trainer = MLXEmbeddingTrainerWrapper(cfg)
    trainer.setup({"train": rows, "val": []})
    logged_rows = []
    tracker = SimpleNamespace(log_metrics=lambda **metrics: logged_rows.append(metrics))
    result = trainer.train(tracker=tracker, run_id="embedding-lr-test")
    assert result["total_steps"] == 4
    assert [row["step"] for row in logged_rows] == [1, 2, 3, 4]
    assert [row["lr"] for row in logged_rows] == pytest.approx(
        [0.01, 0.0075, 0.005, 0.0025], rel=1e-6,
    )


@pytest.mark.parametrize("args,expected", [
    (["--resume", "missing"], "--resume is not supported for task 'embedding' on backend 'mlx'"),
    (["--hf-resume"], "--hf-resume is not supported for task 'embedding' on backend 'mlx'"),
    (["--push-as", "org/model"], "MLX embedding does not support --push-as."),
    (["--gate", "missing.yaml"], "MLX embedding does not support --gate."),
    (["--diagnose-gate", "missing.yaml"], "MLX embedding does not support --diagnose-gate."),
    (["--capture-activations", "activations"],
     "MLX embedding does not support --capture-activations."),
    (["--capture-prompts", "prompts"], "MLX embedding does not support --capture-prompts."),
    (["--profile"], "MLX embedding does not support --profile."),
    (["--trust-remote-code"], "MLX embedding does not support --trust-remote-code."),
    (["--wandb"], "MLX embedding does not support --wandb."),
    (["--tensorboard"], "MLX embedding does not support --tensorboard."),
    (["--tracker", "mlflow"], "MLX embedding does not support --tracker."),
    (["--deepspeed", "zero2"], "MLX embedding does not support --deepspeed."),
    (["--fsdp", "full_shard"], "MLX embedding does not support --fsdp."),
    (["--gpus", "2"], "MLX embedding does not support --gpus."),
    (["--cloud", "modal"], "MLX embedding does not support --cloud."),
    (["--find-lr"], "MLX embedding does not support --find-lr."),
])
def test_public_cli_refuses_unapplied_options_early(tmp_path, args, expected):
    import yaml

    from tests.conftest import strip_ansi

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(embedding_config().model_dump(mode="json")))
    result = subprocess.run([sys.executable, "-m", "soup_cli", "train", "--config", str(path),
                             "--yes", *args], cwd=tmp_path, text=True, capture_output=True,
                            timeout=60, env={**os.environ,
                                             "PYTHONPATH": str(Path(__file__).parents[1] / "src")})
    assert result.returncode == 1, result.stdout + result.stderr
    assert expected in " ".join(strip_ansi(result.stdout).split())
    assert not (tmp_path / ".soup").exists()


def test_rng_restore_uses_the_actual_generator_in_both_stacks(native):
    from soup_cli.utils.mlx import restore_rng, rng_snapshot

    native.random.seed(124)
    state_object = native.random.state
    state = rng_snapshot()
    expected = np.array(native.random.uniform(shape=(12,)))
    native.eval(native.random.normal(shape=(7,)))
    restore_rng(state)
    assert native.random.state is state_object
    np.testing.assert_array_equal(np.array(native.random.uniform(shape=(12,))), expected)


@pytest.mark.parametrize("pooling", ["mean", "cls", "last"])
def test_pooling_refuses_no_valid_tokens(native, pooling):
    from soup_cli.utils.mlx_embedding_native import pool_embeddings

    with pytest.raises(ValueError, match="valid token per row"):
        pool_embeddings(native.ones((2, 3, 8)), native.array([[1, 0, 0], [0, 0, 0]]), pooling)


@pytest.mark.parametrize("absent", [None, "", " \t", "__missing__"])
def test_triplet_fallback_and_split_independence(native, local_base, monkeypatch, tmp_path,
                                                capsys, absent):
    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper

    monkeypatch.chdir(tmp_path)
    rows = [{"anchor": "a", "positive": "b"}, {"anchor": "c", "positive": "d"}]
    if absent != "__missing__":
        rows = [{**row, "negative": absent} for row in rows]
    trainer = MLXEmbeddingTrainerWrapper(training_config(
        local_base, tmp_path / "output", embedding_loss="triplet",
    ))
    trainer.setup({"train": rows, "val": []})
    assert trainer.kind == "contrastive"
    assert "Falling back to contrastive loss" in " ".join(capsys.readouterr().out.split())
    # Both modes must be checked independently, including the inverse: no
    # training negatives with complete validation negatives remains contrastive.
    trainer.setup({"train": rows, "val": [{**row, "negative": "other"} for row in rows]})
    assert trainer.kind == "contrastive"
    assert trainer.validation_groups == [[0, 1]]


@pytest.mark.parametrize("entry", ["train", "sweep"])
def test_actual_public_training_and_sweep_dispatch(native, local_base, tmp_path,
                                                   monkeypatch, entry):
    import yaml

    from soup_cli.utils.mlx_embedding import encode_texts, load_embedding_encoder

    monkeypatch.chdir(tmp_path)
    data = tmp_path / "pairs.jsonl"
    rows = [{"anchor": "a b", "positive": "c d"},
            {"anchor": "e f g", "positive": "h"}] * 6
    data.write_text("\n".join(json.dumps(row) for row in rows))
    cfg = training_config(local_base, tmp_path / "output", epochs=1, embedding_loss="cosine",
                          eval_steps=1, gradient_checkpointing=True)
    cfg.experiment_name = "tracking-name"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    output_root = tmp_path / "output"
    if entry == "train":
        command = [sys.executable, "-m", "soup_cli", "train", "--config", str(path), "--yes"]
        outputs = [output_root]
    else:
        command = [sys.executable, "-c", (
            "import sys; from soup_cli.cli import app; "
            "app(standalone_mode=False); "
            "assert not any(x in sys.modules for x in ('torch','peft','trl'))"
        ), "sweep", "--config", str(path), "--param", "lr=0.005,0.01", "--name", "native", "--yes"]
        outputs = [output_root / "native_1", output_root / "native_2"]
    result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=90,
                            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                 "PYTHONPATH": str(Path(__file__).parents[1] / "src")})
    assert result.returncode == 0, result.stdout + result.stderr
    encoders = [load_embedding_encoder(output) for output in outputs]
    for encoder in encoders:
        assert encoder.metadata["completed_updates"] > 0
        assert encode_texts(encoder, ["a", "b c"]).shape == (2, 8)
    if entry == "train":
        assert "load_embedding_encoder / encode_texts" in result.stdout
        assert "Quick test:" not in result.stdout
        assert "Push to HF:" not in result.stdout
        assert "Export GGUF:" not in result.stdout
    else:
        from soup_cli.experiment.tracker import ExperimentTracker

        run_ids = [json.loads((output / "soup_run.json").read_text())["run_id"]
                   for output in outputs]
        assert len(set(run_ids)) == 2
        tracker = ExperimentTracker()
        for output, run_id in zip(outputs, run_ids):
            tracked = tracker.get_run(run_id)
            assert tracked is not None and tracked["status"] == "completed"
            assert Path(tracked["output_dir"]) == output
        assert [encoder.metadata["training"]["peak_lr"] for encoder in encoders] == [0.005, 0.01]


@pytest.mark.parametrize("damage", ["wrong-base", "adapter-bytes", "tokenizer-bytes",
                                    "missing-adapter"])
def test_damaged_artifacts_or_wrong_base_are_refused(native, adapter_encoder, tmp_path, damage):
    import shutil

    from soup_cli.utils.mlx_embedding_io import (
        SIDECAR,
        WEIGHTS,
        load_embedding_encoder,
        save_embedding_encoder,
    )

    encoder, contract = adapter_encoder
    output = tmp_path / "output"
    save_embedding_encoder(output, encoder.model, encoder.tokenizer, contract)
    assert load_embedding_encoder(output).model.config["hidden_size"] == 8
    meta = json.loads((output / SIDECAR).read_text())
    payload = output / "embedding_bundles" / meta["bundle"]
    kwargs = {}
    if damage == "wrong-base":
        wrong = tmp_path / "wrong-base"
        shutil.copytree(contract["base"]["path"], wrong)
        config = json.loads((wrong / "config.json").read_text())
        config["layer_norm_eps"] *= 2
        (wrong / "config.json").write_text(json.dumps(config))
        kwargs["base"] = str(wrong)
    else:
        member = payload / WEIGHTS
        if damage == "tokenizer-bytes":
            member = payload / "tokenizer" / "tokenizer.json"
        if damage == "missing-adapter":
            member.unlink()
        else:
            member.write_bytes(member.read_bytes() + b" ")
    with pytest.raises((ValueError, OSError)):
        load_embedding_encoder(output, **kwargs)


@pytest.mark.requires_symlink
def test_linked_adapter_is_refused(native, adapter_encoder, tmp_path):
    from soup_cli.utils.mlx_embedding_io import (
        WEIGHTS,
        load_embedding_encoder,
        save_embedding_encoder,
    )

    encoder, contract = adapter_encoder
    output = tmp_path / "output"
    record = save_embedding_encoder(output, encoder.model, encoder.tokenizer, contract)
    assert load_embedding_encoder(output).model.config["hidden_size"] == 8
    member = output / "embedding_bundles" / record["bundle"] / WEIGHTS
    relocated = tmp_path / "other.safetensors"
    member.rename(relocated)
    member.symlink_to(relocated)
    with pytest.raises((ValueError, OSError)):
        load_embedding_encoder(output)


def test_portable_imports_and_config_load_no_heavy_libraries():
    code = (
        "import sys; from soup_cli.config.schema import SoupConfig; "
        "from soup_cli.utils.mlx_embedding import load_embedding_encoder,encode_texts; "
        "from soup_cli.trainer.mlx_routing import resolve_trainer; "
        "c=SoupConfig(base='local/bert',backend='mlx',task='embedding',"
        "data={'train':'pairs.jsonl'},training={'quantization':'none','rewind_log':False}); "
        "resolve_trainer(c); "
        "assert not any(x in sys.modules for x in ('mlx','mlx_lm','torch','peft','trl',"
        "'transformers','mlx_embeddings'))"
    )
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True,
                            timeout=30, env={**os.environ,
                                             "PYTHONPATH": str(Path(__file__).parents[1] / "src")})
    assert result.returncode == 0, result.stdout + result.stderr


def test_watchdog_stops_only_at_logged_update_and_saves_actual_work(native, local_base,
                                                                   tmp_path, monkeypatch):
    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper
    from soup_cli.utils.mlx_embedding import load_embedding_encoder

    monkeypatch.chdir(tmp_path)
    rows = [{"anchor": "a", "positive": "b", "negative": "other"}] * 4
    trainer = MLXEmbeddingTrainerWrapper(training_config(
        local_base, tmp_path / "output", embedding_loss="triplet", embedding_margin=10,
        epochs=4, logging_steps=2, loss_watchdog=True, loss_watchdog_threshold=.01,
        loss_watchdog_patience=1, save_steps=100,
    ))
    trainer.setup({"train": rows, "val": []})
    result = trainer.train()
    assert result["stopped_by_watchdog"] and result["total_steps"] == 2
    assert result["seen_rows"] == 8 and len(result["generations"]) == 1
    assert load_embedding_encoder(result["output_dir"]).metadata["completed_updates"] == 2


@pytest.mark.parametrize("max_norm", [1., 1e-4])
def test_real_loop_matches_independent_sgd_with_one_global_clip(native, local_base, tmp_path,
                                                               monkeypatch, max_norm):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper, _batch_loss

    monkeypatch.chdir(tmp_path)
    cfg = training_config(local_base, tmp_path / "output", embedding_loss="cosine", epochs=1,
                          optimizer="sgd", scheduler="constant", warmup_ratio=0,
                          weight_decay=0, max_grad_norm=max_norm)
    data = {"train": [{"anchor": "a", "positive": "f g"},
                      {"anchor": "b c d", "positive": "a"},
                      {"anchor": "c d", "positive": "g"}], "val": []}
    actual, reference = MLXEmbeddingTrainerWrapper(cfg), MLXEmbeddingTrainerWrapper(cfg)
    actual.setup(data)
    reference.setup(data)
    reference.model.train()
    _, gradients = nn.value_and_grad(reference.model, _batch_loss)(
        reference.model, reference.train_rows, reference.tokenizer.pad_token_id,
        cfg.training, "cosine",
    )
    norm = native.sqrt(sum(native.sum(value ** 2) for _, value in tree_flatten(gradients)))
    assert float(norm) > 1e-4
    if max_norm:
        gradients = tree_map(lambda value: value * native.minimum(1., max_norm / (norm + 1e-6)),
                             gradients)
    optimizer = optim.SGD(learning_rate=cfg.training.lr)
    optimizer.update(reference.model, gradients)
    native.eval(reference.model.parameters())
    result = actual.train()
    assert result["total_steps"] == 1 and result["seen_rows"] == 3
    for (name, value), (other, target) in zip(tree_flatten(actual.model.trainable_parameters()),
                                            tree_flatten(reference.model.trainable_parameters())):
        assert name == other
        np.testing.assert_allclose(np.array(value), np.array(target), atol=2e-7, rtol=2e-5)


def test_checkpointing_recomputes_blocks_and_preserves_frozen_weights(native, monkeypatch):
    import mlx.nn as nn

    from soup_cli.config.schema import LoraConfig
    from soup_cli.utils.mlx_bert import apply_encoder_lora

    model = make_tiny(native)
    apply_encoder_lora(model, LoraConfig(r=2, dropout=.2))
    model.train()
    block_type = type(model.layers[0])
    original = block_type.__call__
    calls = []

    def recorded(self, *args, **kwargs):
        calls.append(id(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(block_type, "__call__", recorded)
    ids = native.array([[1, 4, 2]])
    def objective(encoder):
        return (encoder(ids, native.ones_like(ids)) ** 2).mean()

    nn.value_and_grad(model, objective)(model)
    ordinary = len(calls)
    calls.clear()
    model.gradient_checkpointing = True
    value, grads = nn.value_and_grad(model, objective)(model)
    native.eval(value, grads)
    assert ordinary == len(model.layers)
    assert len(calls) == 2 * ordinary


@pytest.mark.parametrize("use_rslora", [False, True])
def test_lora_dropout_scale_and_target_round_trip(native, local_base, tmp_path, monkeypatch,
                                                 use_rslora):
    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper
    from soup_cli.utils.mlx_embedding import encode_texts, load_embedding_encoder
    from soup_cli.utils.mlx_embedding_io import NativeEmbeddingEncoder

    monkeypatch.chdir(tmp_path)
    cfg = training_config(local_base, tmp_path / "output", embedding_loss="cosine", epochs=1,
                          lora={"r": 2, "alpha": 3, "dropout": .2, "use_rslora": use_rslora,
                                "target_modules": ["query"]})
    trainer = MLXEmbeddingTrainerWrapper(cfg)
    trainer.setup({"train": [{"anchor": "a", "positive": "b c"},
                             {"anchor": "d e", "positive": "g"}], "val": []})
    result = trainer.train()
    view = NativeEmbeddingEncoder(trainer.model, trainer.tokenizer, "mean", 64, trainer.base, {})
    loaded = load_embedding_encoder(result["output_dir"])
    assert loaded.metadata["lora"]["use_rslora"] == use_rslora
    assert loaded.metadata["lora"]["dropout"] == .2
    assert loaded.metadata["targets"] == ["self_attn.q_proj"]
    np.testing.assert_allclose(np.array(encode_texts(loaded, ["a", "b c"])),
                               np.array(encode_texts(view, ["a", "b c"])), atol=1e-6)


def test_actual_partial_windows_flush_and_evaluate_epoch_ends(
    native, local_base, tmp_path, monkeypatch,
):
    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper

    monkeypatch.chdir(tmp_path)
    rows = [{"anchor": word, "positive": "f g h"} for word in ("a", "b", "c", "d", "e")]
    trainer = MLXEmbeddingTrainerWrapper(training_config(
        local_base, tmp_path / "output", epochs=2, embedding_loss="cosine",
    ))
    trainer.setup({"train": rows, "val": rows[:2]})
    result = trainer.train()
    assert result["total_steps"] == 4 and result["seen_rows"] == 10
    assert [entry["update"] for entry in result["evaluations"]] == [2, 4]
    assert result["generations"][-1]["completed_updates"] == 4


def test_fractional_epochs_remain_refused_by_the_existing_schema():
    with pytest.raises(ValueError, match="epochs"):
        embedding_config(epochs=1.5)


@pytest.mark.parametrize("keyword", ["deepspeed_config", "fsdp_config"])
def test_constructor_refuses_distributed_training_before_setup(keyword):
    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper

    MLXEmbeddingTrainerWrapper(embedding_config(), **{keyword: None})
    with pytest.raises(ValueError, match=keyword):
        MLXEmbeddingTrainerWrapper(embedding_config(), **{keyword: "requested"})


def test_training_resume_refused_before_native_import_or_setup():
    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper

    with pytest.raises(ValueError, match="does not support training-state resume"):
        MLXEmbeddingTrainerWrapper(embedding_config()).train(resume_from_checkpoint="missing")


def test_setup_seed_controls_actual_adapter_initialization(native, local_base, tmp_path,
                                                          monkeypatch):
    from mlx.utils import tree_flatten

    from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper

    monkeypatch.chdir(tmp_path)
    data = {"train": [{"anchor": "a", "positive": "b"},
                      {"anchor": "c", "positive": "d"}], "val": []}
    initializations = []
    for seed in (42, 42, 43):
        wrapper = MLXEmbeddingTrainerWrapper(training_config(local_base, tmp_path / "output",
                                                              seed=seed))
        wrapper.setup(data)
        initializations.append({name: np.array(value).copy() for name, value in tree_flatten(
            wrapper.model.trainable_parameters(),
        )})
    for name in initializations[0]:
        np.testing.assert_array_equal(initializations[0][name], initializations[1][name])
    assert any(not np.array_equal(initializations[0][name], initializations[2][name])
               for name in initializations[0] if name.endswith("lora_a"))


def test_accumulation_keeps_contrastive_negative_pools_separate(native, adapter_encoder):
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from soup_cli.trainer.mlx_embedding import accumulated_gradients
    from soup_cli.utils.mlx_embedding_data import pad_batch, prepare_rows
    from soup_cli.utils.mlx_embedding_native import pool_embeddings

    encoder, _ = adapter_encoder
    encoder.model.eval()
    rows = [{"anchor": a, "positive": b} for a, b in (
        ("a", "d e f"), ("a b c", "g"), ("c d", "a f"), ("e f", "b h"),
    )]
    encoded = prepare_rows(rows, encoder.tokenizer, 64, encoder.model.config, False)
    config = embedding_config(batch_size=2, embedding_temperature=.2)
    anchor = pad_batch([row["anchor"] for row in encoded], encoder.tokenizer.pad_token_id)
    positive = pad_batch([row["positive"] for row in encoded], encoder.tokenizer.pad_token_id)

    def logits(model):
        # One four-row forward per side: a different execution shape from the
        # implementation's two independent microbatch forwards.
        left = pool_embeddings(model(*anchor), anchor[1], "mean")
        right = pool_embeddings(model(*positive), positive[1], "mean")
        return left @ right.T / .2

    def block_reference(model):
        scores = logits(model)
        first, second = scores[:2, :2], scores[2:, 2:]
        return ((native.logsumexp(first, axis=-1) - native.diag(first)).mean()
                + (native.logsumexp(second, axis=-1) - native.diag(second)).mean()) / 2

    value, expected = nn.value_and_grad(encoder.model, block_reference)(encoder.model)
    actual, gradients = accumulated_gradients(encoder.model, [encoded[:2], encoded[2:]],
                                             encoder.tokenizer.pad_token_id,
                                             config.training, "contrastive")
    np.testing.assert_allclose(actual, float(value), atol=2e-6)
    for (name, gradient), (other, target) in zip(tree_flatten(gradients), tree_flatten(expected)):
        assert name == other
        np.testing.assert_allclose(np.array(gradient), np.array(target), atol=2e-6, rtol=3e-4)
    scores = logits(encoder.model)
    joint_pool = float((native.logsumexp(scores, axis=-1) - native.diag(scores)).mean())
    assert abs(actual - joint_pool) > .1
