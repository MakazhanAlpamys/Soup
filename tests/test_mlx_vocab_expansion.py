"""Native vocabulary expansion and trainable new tokens for MLX text SFT (#1994).

Tests deterministic token registration, additive parameter slices with bitwise
frozen base embeddings, end-to-end tiny Llama SFT training, artifact serialization
and loading, and incompatible consumer refusals.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models.llama import Model, ModelArgs  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from soup_cli.config.schema import SoupConfig  # noqa: E402
from soup_cli.trainer.mlx_sft import MLXSFTTrainerWrapper  # noqa: E402
from soup_cli.utils.mlx_vocab import (  # noqa: E402
    ExtendedEmbedding,
    ExtendedLinear,
    attach_mlx_vocab_extension,
    load_expanded_vocab_artifact,
    register_mlx_tokens,
    save_expanded_vocab_artifact,
)


def _make_tiny_llama(path: Path, *, tied: bool = True, vocab_size: int = 16) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    mx.random.seed(42)
    config = dict(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=1,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=vocab_size,
        tie_word_embeddings=tied,
    )
    args = ModelArgs(**config)
    model = Model(args)
    mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    vocab = {"<unk>": 0, "<eos>": 1, "<pad>": 2}
    for i in range(3, vocab_size):
        vocab[f"word_{i}"] = i
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>"
    )
    fast_tok.chat_template = (
        "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} "
        "<eos> {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    )
    fast_tok.save_pretrained(str(path))
    return path


class TestTokenRegistration:
    def test_empty_tokens(self, tmp_path):
        _make_tiny_llama(tmp_path)
        from soup_cli.utils.mlx import load_mlx_model

        _, tok = load_mlx_model(tmp_path, quantization="none")
        cfg = SimpleNamespace(add_new_tokens=None, new_special_tokens=None)
        delta_v, added = register_mlx_tokens(tok, cfg)
        assert delta_v == 0
        assert added == []

    def test_deduplication_and_precedence(self, tmp_path):
        _make_tiny_llama(tmp_path)
        from soup_cli.utils.mlx import load_mlx_model

        _, tok = load_mlx_model(tmp_path, quantization="none")
        cfg = SimpleNamespace(
            add_new_tokens=["<foo>", "<bar>", "<foo>"],
            new_special_tokens=["<spec1>", "<foo>", "<spec1>"],
        )
        delta_v, added = register_mlx_tokens(tok, cfg)
        assert delta_v == 3
        # <foo> appears in new_special_tokens, so special precedence applies
        assert added == ["<spec1>", "<foo>", "<bar>"]

    def test_existing_tokens_skipped(self, tmp_path):
        _make_tiny_llama(tmp_path)
        from soup_cli.utils.mlx import load_mlx_model

        _, tok = load_mlx_model(tmp_path, quantization="none")
        cfg = SimpleNamespace(
            add_new_tokens=["word_3", "word_4", "<custom_tok>"],
            new_special_tokens=[],
        )
        delta_v, added = register_mlx_tokens(tok, cfg)
        assert delta_v == 1
        assert added == ["<custom_tok>"]

    def test_preexisting_special_tokens_preserved(self, tmp_path):
        _make_tiny_llama(tmp_path, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        _, tok = load_mlx_model(tmp_path, quantization="none")
        hf_tok = getattr(tok, "_tokenizer", tok)
        # Tokenizer already has a pre-existing additional special token
        hf_tok.add_special_tokens({"additional_special_tokens": ["<preexisting_spec>"]})
        base_vocab_size = len(hf_tok)

        cfg = SimpleNamespace(
            add_new_tokens=["<regular_tok>"],
            new_special_tokens=["<new_spec1>", "<new_spec2>"],
        )
        res = register_mlx_tokens(tok, cfg)
        assert res.delta_v == 3
        assert res.added_tokens == ["<new_spec1>", "<new_spec2>", "<regular_tok>"]
        assert res.special_tokens == ["<new_spec1>", "<new_spec2>"]
        assert res.regular_tokens == ["<regular_tok>"]

        # All 3 special tokens are present in tokenizer
        assert "<preexisting_spec>" in hf_tok.all_special_tokens
        assert "<new_spec1>" in hf_tok.all_special_tokens
        assert "<new_spec2>" in hf_tok.all_special_tokens
        assert "<regular_tok>" not in hf_tok.all_special_tokens

        # Check special IDs are in all_special_ids
        for spec in ["<preexisting_spec>", "<new_spec1>", "<new_spec2>"]:
            assert hf_tok.convert_tokens_to_ids(spec) in hf_tok.all_special_ids
        assert hf_tok.convert_tokens_to_ids("<regular_tok>") not in hf_tok.all_special_ids

        # Check token IDs equal base_vocab_size + position in the returned list
        for pos, token_str in enumerate(res.added_tokens):
            expected_id = base_vocab_size + pos
            actual_id = hf_tok.convert_tokens_to_ids(token_str)
            assert actual_id == expected_id

        # Repeat registration is an exact no-op
        res_repeat = register_mlx_tokens(tok, cfg)
        assert res_repeat.delta_v == 0
        assert res_repeat.added_tokens == []

    def test_token_registration_result_copy_and_pickle(self):
        import copy
        import pickle

        from soup_cli.utils.mlx_vocab import TokenRegistrationResult

        res = TokenRegistrationResult(2, ["<spec>", "<reg>"], ["<spec>"], ["<reg>"])
        # Backward-compatible 2-element tuple unpacking
        delta, added = res
        assert delta == 2
        assert added == ["<spec>", "<reg>"]

        # pickle round-trip
        dumped = pickle.dumps(res)
        restored = pickle.loads(dumped)
        assert restored.delta_v == 2
        assert restored.added_tokens == ["<spec>", "<reg>"]
        assert restored.special_tokens == ["<spec>"]
        assert restored.regular_tokens == ["<reg>"]

        # deepcopy
        copied = copy.deepcopy(res)
        assert copied.delta_v == 2
        assert copied.special_tokens == ["<spec>"]
        assert copied.regular_tokens == ["<reg>"]


class TestAdditiveParameterSlices:
    def test_extended_embedding_indexing_and_gradients(self):
        base_embed = nn.Embedding(8, 16)
        orig_base_w = mx.array(base_embed.weight)
        new_w = mx.random.normal((3, 16))
        orig_new_w = mx.array(new_w)
        ext = ExtendedEmbedding(base_embed, new_w)
        base_embed.freeze()

        # Check forward indexing
        x = mx.array([0, 7, 8, 10])
        out = ext(x)
        assert out.shape == (4, 16)

        # Autograd & optimizer update
        opt = optim.AdamW(learning_rate=0.05)

        def loss_fn(m, inp):
            return mx.sum(m(inp))

        loss_and_grad = nn.value_and_grad(ext, loss_fn)
        _, grads = loss_and_grad(ext, x)
        opt.update(ext, grads)

        # Base weights MUST stay 100% bitwise invariant
        assert mx.array_equal(base_embed.weight, orig_base_w).item()
        # New weights MUST update
        assert not mx.array_equal(ext.new_weights, orig_new_w).item()

    def test_extended_embedding_as_linear(self):
        base_embed = nn.Embedding(8, 16)
        orig_base_w = mx.array(base_embed.weight)
        new_w = mx.random.normal((3, 16))
        orig_new_w = mx.array(new_w)
        ext = ExtendedEmbedding(base_embed, new_w)
        base_embed.freeze()

        x = mx.random.normal((2, 4, 16))
        logits = ext.as_linear(x)
        assert logits.shape == (2, 4, 11)

        opt = optim.AdamW(learning_rate=0.05)

        def loss_fn(m, inp):
            return mx.sum(m.as_linear(inp))

        loss_and_grad = nn.value_and_grad(ext, loss_fn)
        _, grads = loss_and_grad(ext, x)
        opt.update(ext, grads)

        assert mx.array_equal(base_embed.weight, orig_base_w).item()
        assert not mx.array_equal(ext.new_weights, orig_new_w).item()

    def test_extended_linear_gradients(self):
        base_head = nn.Linear(16, 8, bias=False)
        orig_base_w = mx.array(base_head.weight)
        new_w = mx.random.normal((3, 16))
        orig_new_w = mx.array(new_w)
        ext = ExtendedLinear(base_head, new_w)
        base_head.freeze()

        x = mx.random.normal((2, 4, 16))
        logits = ext(x)
        assert logits.shape == (2, 4, 11)

        opt = optim.AdamW(learning_rate=0.05)

        def loss_fn(m, inp):
            return mx.sum(m(inp))

        loss_and_grad = nn.value_and_grad(ext, loss_fn)
        _, grads = loss_and_grad(ext, x)
        opt.update(ext, grads)

        assert mx.array_equal(base_head.weight, orig_base_w).item()
        assert not mx.array_equal(ext.new_weights, orig_new_w).item()

    def test_attach_mlx_vocab_extension_seed_determinism(self, tmp_path):
        _make_tiny_llama(tmp_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        m1, _ = load_mlx_model(tmp_path, quantization="none")
        m2, _ = load_mlx_model(tmp_path, quantization="none")
        m3, _ = load_mlx_model(tmp_path, quantization="none")

        _, ext1, _ = attach_mlx_vocab_extension(m1, delta_v=4, seed=123)
        _, ext2, _ = attach_mlx_vocab_extension(m2, delta_v=4, seed=123)
        _, ext3, _ = attach_mlx_vocab_extension(m3, delta_v=4, seed=456)

        assert mx.array_equal(ext1.new_weights, ext2.new_weights).item()
        assert not mx.array_equal(ext1.new_weights, ext3.new_weights).item()

    @pytest.mark.parametrize("tied", [True, False])
    def test_seeded_vocab_extension_preserves_global_rng(self, tied):
        embed = nn.Embedding(8, 4)
        model = SimpleNamespace(
            embed_tokens=embed,
            lm_head=None if tied else nn.Linear(4, 8, bias=False),
        )
        scale = float(mx.std(embed.weight).item())
        shape = (2, 4)
        mx.random.seed(123)
        expected_embed = mx.random.normal(shape) * scale
        expected_head = mx.random.normal(shape) * scale
        mx.random.seed(99)
        expected_next_draw = mx.random.normal(shape)

        mx.random.seed(99)
        _, extended_embed, extended_head = attach_mlx_vocab_extension(model, 2, seed=123)

        assert mx.array_equal(mx.random.normal(shape), expected_next_draw).item()
        assert mx.array_equal(extended_embed.new_weights, expected_embed).item()
        if not tied:
            assert mx.array_equal(extended_head.new_weights, expected_head).item()

    def test_1step_gradient_on_new_tokens(self, tmp_path):
        _make_tiny_llama(tmp_path, tied=False, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(tmp_path, quantization="none")
        is_tied, ext_embed, ext_head = attach_mlx_vocab_extension(model, delta_v=2)

        # Input and target containing new token IDs (16, 17)
        x = mx.array([[0, 16, 17]])
        y = mx.array([[16, 17, 1]])

        def loss_fn(m, inp, tgt):
            logits = m(inp)
            return mx.mean(nn.losses.cross_entropy(logits, tgt))

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        loss, grads = loss_and_grad(model, x, y)

        # Gradients on new slices are non-zero and finite
        embed_grad = grads["model"]["embed_tokens"]["new_weights"]
        head_grad = grads["lm_head"]["new_weights"]
        assert mx.any(embed_grad != 0).item()
        assert mx.all(mx.isfinite(embed_grad)).item()
        assert mx.any(head_grad != 0).item()
        assert mx.all(mx.isfinite(head_grad)).item()

        # Frozen base weights receive NO gradients
        assert "weight" not in grads["model"]["embed_tokens"]["base_embed"]
        assert "weight" not in grads["lm_head"]["base_head"]

    def test_attach_mlx_vocab_extension_invalid_delta_v(self, tmp_path):
        _make_tiny_llama(tmp_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, _ = load_mlx_model(tmp_path, quantization="none")
        with pytest.raises(ValueError, match="delta_v must be positive"):
            attach_mlx_vocab_extension(model, delta_v=0)
        with pytest.raises(ValueError, match="delta_v must be positive"):
            attach_mlx_vocab_extension(model, delta_v=-1)


class TestEndToEndMLXSFTVocabExpansion:
    @pytest.mark.parametrize("seed", [42, 73])
    def test_tied_tiny_llama_training(self, tmp_path, seed):
        import numpy as np
        from safetensors.numpy import load_file

        base_path = tmp_path / "base"
        out_path = tmp_path / "adapter_out"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)

        new_tokens = ["<special_new>", "<custom_new>"]
        cfg = SoupConfig(
            base=str(base_path),
            backend="mlx",
            output=str(out_path),
            data={
                "train": "unused.jsonl",
                "train_on_responses_only": False,
                "max_length": 64,
                "add_new_tokens": new_tokens,
            },
            training={
                "quantization": "none",
                "epochs": 1,
                "batch_size": 1,
                "gradient_accumulation_steps": 1,
                "lr": 0.05,
                "seed": seed,
                "logging_steps": 1,
                "save_steps": 1,
                "scheduler": "constant",
                "lora": {"r": 4, "alpha": 8, "dropout": 0, "target_modules": "auto"},
            },
        )

        rows = {
            "train": [
                {"text": "word_3 <special_new> word_4 <custom_new>"},
                {"text": "<special_new> word_5 <custom_new> word_6"},
            ]
        }

        trainer = MLXSFTTrainerWrapper(cfg)
        trainer.setup(rows)

        base_embed_weight_before = mx.array(trainer.model.model.embed_tokens.weight)

        # Snapshot initial trainable parameters and logits before train()
        trainer._apply_lora(trainer.model)
        new_embed_before = mx.array(trainer.model.model.embed_tokens.new_weights)
        init_lora_weights = {
            k: mx.array(v)
            for k, v in tree_flatten(trainer.model.trainable_parameters())
            if "lora" in k
        }
        sample_input = mx.array([[0, 16, 17]])
        init_logits = mx.array(trainer.model(sample_input))

        res = trainer.train()
        assert res["total_steps"] > 0
        assert out_path.exists()

        # 1. Base weights remained 100% invariant
        base_embed_weight_after = trainer.model.model.embed_tokens.base_embed.weight
        assert mx.array_equal(base_embed_weight_before, base_embed_weight_after).item()

        # 2. Trainable new_weights updated and finite (Point 1)
        new_embed_after = trainer.model.model.embed_tokens.new_weights
        assert not mx.array_equal(new_embed_after, new_embed_before).item()
        assert mx.all(mx.isfinite(new_embed_after)).item()

        # 3. LoRA weights also updated
        curr_lora_weights = {
            k: mx.array(v)
            for k, v in tree_flatten(trainer.model.trainable_parameters())
            if "lora" in k
        }
        assert any(
            not mx.array_equal(curr_lora_weights[k], init_lora_weights[k]).item()
            for k in init_lora_weights
        )

        # 4. Check intermediate and final checkpoint files created (Point 4)
        assert (out_path / "adapters.safetensors").is_file()
        assert (out_path / "added_tokens.safetensors").is_file()
        assert (out_path / "added_tokens_info.json").is_file()
        assert (out_path / "adapter_config.json").is_file()

        # Intermediate checkpoints with save_steps: 1 retain new_weights
        intermediate_checkpoints = sorted(out_path.glob("*_adapters.safetensors"))
        assert len(intermediate_checkpoints) > 0
        first_intermediate = mx.load(str(intermediate_checkpoints[0]))
        assert "model.embed_tokens.new_weights" in first_intermediate

        # Read the two on-disk snapshots independently of MLX's lazy loader.
        last_checkpoint = intermediate_checkpoints[-1]
        assert int(last_checkpoint.name.split("_", 1)[0]) == res["total_steps"]
        checkpoint_weights = load_file(last_checkpoint)
        adapter_weights = load_file(out_path / "adapters.safetensors")
        lora_keys = {key for key in checkpoint_weights if ".lora_" in key}
        assert lora_keys and adapter_weights.keys() == lora_keys
        for key in sorted(lora_keys):
            expected = checkpoint_weights[key]
            assert adapter_weights[key].shape == expected.shape, key
            assert adapter_weights[key].dtype == expected.dtype, key
            np.testing.assert_array_equal(adapter_weights[key], expected, err_msg=key)

        # 5. added_tokens.safetensors contains new_embed_tokens
        added_weights = mx.load(str(out_path / "added_tokens.safetensors"))
        assert "new_embed_tokens" in added_weights
        assert added_weights["new_embed_tokens"].shape == (2, 32)

        # 6. Metadata contents
        info = json.loads((out_path / "added_tokens_info.json").read_text(encoding="utf-8"))
        assert info["base_vocab_size"] == 16
        assert info["added_vocab_size"] == 2
        assert info["is_tied"] is True
        assert info["added_tokens"] == new_tokens

        adapter_cfg = json.loads((out_path / "adapter_config.json").read_text(encoding="utf-8"))
        assert adapter_cfg["vocab_expansion"] is True
        assert adapter_cfg["added_vocab_size"] == 2

        # 7. Verify reload via load_expanded_vocab_artifact
        from soup_cli.utils.mlx import load_mlx_model

        fresh_model, fresh_tok = load_mlx_model(base_path, quantization="none")
        is_tied, ext_embed, ext_head = load_expanded_vocab_artifact(
            out_path, fresh_model, fresh_tok
        )
        assert is_tied is True
        assert ext_head is None
        # Reloaded rows and token IDs equal the trained ones
        assert mx.array_equal(ext_embed.new_weights, new_embed_after).item()
        assert mx.array_equal(ext_embed.new_weights, added_weights["new_embed_tokens"]).item()
        assert fresh_tok.convert_tokens_to_ids("<special_new>") == 16
        assert fresh_tok.convert_tokens_to_ids("<custom_new>") == 17

        # Model forward pass generates expanded vocabulary dimension logits
        trained_logits = fresh_model(sample_input)
        assert trained_logits.shape[-1] == 18

        # Logits produced with trained weights differ from initial weights (Point 3)
        assert not mx.allclose(trained_logits, init_logits, atol=1e-3).item()

    def test_untied_tiny_llama_training(self, tmp_path):
        base_path = tmp_path / "base_untied"
        out_path = tmp_path / "adapter_out_untied"
        _make_tiny_llama(base_path, tied=False, vocab_size=16)

        new_tokens = ["<tok_alpha>", "<tok_beta>"]
        cfg = SoupConfig(
            base=str(base_path),
            backend="mlx",
            output=str(out_path),
            data={
                "train": "unused.jsonl",
                "train_on_responses_only": False,
                "max_length": 64,
                "add_new_tokens": new_tokens,
            },
            training={
                "quantization": "none",
                "epochs": 1,
                "batch_size": 1,
                "gradient_accumulation_steps": 1,
                "lr": 0.05,
                "logging_steps": 1,
                "save_steps": 1,
                "scheduler": "constant",
                "lora": {"r": 4, "alpha": 8, "dropout": 0, "target_modules": "auto"},
            },
        )

        rows = {
            "train": [
                {"text": "word_3 <tok_alpha> word_4 <tok_beta>"},
                {"text": "<tok_alpha> word_5 <tok_beta> word_6"},
            ]
        }

        trainer = MLXSFTTrainerWrapper(cfg)
        trainer.setup(rows)

        base_embed_weight_before = mx.array(trainer.model.model.embed_tokens.weight)
        base_head_weight_before = mx.array(trainer.model.lm_head.weight)

        trainer._apply_lora(trainer.model)
        new_embed_before = mx.array(trainer.model.model.embed_tokens.new_weights)
        new_head_before = mx.array(trainer.model.lm_head.new_weights)
        init_lora = {
            k: mx.array(v)
            for k, v in tree_flatten(trainer.model.trainable_parameters())
            if "lora" in k
        }

        trainer.train()

        # Base weights unchanged
        base_embed_after = trainer.model.model.embed_tokens.base_embed.weight
        base_head_after = trainer.model.lm_head.base_head.weight
        assert mx.array_equal(base_embed_weight_before, base_embed_after).item()
        assert mx.array_equal(base_head_weight_before, base_head_after).item()

        # New weights updated and finite
        new_embed_after = trainer.model.model.embed_tokens.new_weights
        new_head_after = trainer.model.lm_head.new_weights
        assert not mx.array_equal(new_embed_after, new_embed_before).item()
        assert mx.all(mx.isfinite(new_embed_after)).item()
        assert not mx.array_equal(new_head_after, new_head_before).item()
        assert mx.all(mx.isfinite(new_head_after)).item()

        # LoRA weights updated
        curr_lora = {
            k: mx.array(v)
            for k, v in tree_flatten(trainer.model.trainable_parameters())
            if "lora" in k
        }
        assert any(
            not mx.array_equal(curr_lora[k], init_lora[k]).item()
            for k in init_lora
        )

        added_weights = mx.load(str(out_path / "added_tokens.safetensors"))
        assert "new_embed_tokens" in added_weights
        assert "new_lm_head" in added_weights
        assert added_weights["new_embed_tokens"].shape == (2, 32)
        assert added_weights["new_lm_head"].shape == (2, 32)

        info = json.loads((out_path / "added_tokens_info.json").read_text(encoding="utf-8"))
        assert info["is_tied"] is False

        # Verify reload on untied model restores both embedding and lm_head rows
        from soup_cli.utils.mlx import load_mlx_model

        fresh_model, fresh_tok = load_mlx_model(base_path, quantization="none")
        is_tied, ext_embed, ext_head = load_expanded_vocab_artifact(
            out_path, fresh_model, fresh_tok
        )
        assert is_tied is False
        assert ext_head is not None
        assert mx.array_equal(ext_embed.new_weights, new_embed_after).item()
        assert mx.array_equal(ext_head.new_weights, new_head_after).item()
        assert fresh_tok.convert_tokens_to_ids("<tok_alpha>") == 16
        assert fresh_tok.convert_tokens_to_ids("<tok_beta>") == 17

    def test_negative_control_frozen_slice_fails_update(self, tmp_path):
        """Negative control: if new slice is intentionally frozen, it does NOT update."""
        base_path = tmp_path / "base_neg"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)

        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        is_tied, ext_embed, ext_head = attach_mlx_vocab_extension(model, delta_v=2)

        orig_new_w = mx.array(ext_embed.new_weights)
        # Freeze the new slice explicitly
        ext_embed.freeze()

        class Container(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
                self.dummy = nn.Linear(32, 1)

            def __call__(self, x):
                return mx.sum(self.m(x)) + mx.sum(self.dummy(mx.zeros((1, 32))))

        container = Container(model)
        opt = optim.AdamW(learning_rate=0.05)
        loss_and_grad = nn.value_and_grad(container, lambda m, x: m(x))
        _, grads = loss_and_grad(container, mx.array([[0, 16, 17]]))
        opt.update(container, grads)

        # Confirm new weights did NOT update because they were frozen
        assert mx.array_equal(ext_embed.new_weights, orig_new_w).item()

    def test_quantized_model_refused_in_setup(self, tmp_path, monkeypatch):
        base_path = tmp_path / "base_quantized"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)

        cfg = SoupConfig(
            base=str(base_path),
            backend="mlx",
            output=str(tmp_path / "out"),
            data={
                "train": "unused.jsonl",
                "train_on_responses_only": False,
                "max_length": 64,
                "add_new_tokens": ["<new_tok>"],
            },
            training={
                "quantization": "none",
                "epochs": 1,
                "batch_size": 1,
                "lora": {"r": 4, "alpha": 8, "dropout": 0, "target_modules": "auto"},
            },
        )
        trainer = MLXSFTTrainerWrapper(cfg)

        # When setup runs on an already-quantized model, it raises ValueError
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        nn.quantize(model, group_size=32, bits=4)

        # Monkeypatch load_mlx_model to return the quantized model
        import soup_cli.utils.mlx as mlx_mod

        monkeypatch.setattr(mlx_mod, "load_mlx_model", lambda *a, **kw: (model, tok))
        with pytest.raises(ValueError, match="quantized MLX model"):
            trainer.setup({"train": [{"text": "word_3"}]})

    def test_apply_lora_idempotent(self, tmp_path):
        base_path = tmp_path / "base_idem"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)

        cfg = SoupConfig(
            base=str(base_path),
            backend="mlx",
            output=str(tmp_path / "out"),
            data={
                "train": "unused.jsonl",
                "train_on_responses_only": False,
                "max_length": 64,
                "add_new_tokens": ["<new1>"],
            },
            training={
                "quantization": "none",
                "epochs": 1,
                "batch_size": 1,
                "lora": {"r": 4, "alpha": 8, "dropout": 0, "target_modules": "auto"},
            },
        )
        trainer = MLXSFTTrainerWrapper(cfg)
        trainer.setup({"train": [{"text": "word_3 <new1>"}]})

        trainer._apply_lora(trainer.model)
        embed_first = trainer.model.model.embed_tokens
        # Consecutive call must be a no-op and preserve module identity
        trainer._apply_lora(trainer.model)
        embed_second = trainer.model.model.embed_tokens
        assert embed_first is embed_second


@pytest.mark.parametrize("stage", ["write", "replace"])
def test_adapter_cleanup_failure_preserves_original_bytes(tmp_path, monkeypatch, stage):
    adapter_file = tmp_path / "adapters.safetensors"
    lora_key = "model.layers.0.self_attn.q_proj.lora_a"
    added_rows = mx.array([[3.0, 4.0]])
    mx.save_safetensors(str(adapter_file), {
        lora_key: mx.array([[1.0, 2.0]]),
        "model.embed_tokens.new_weights": added_rows,
    })
    original_bytes = adapter_file.read_bytes()

    if stage == "write":
        real_save = mx.save_safetensors

        def fail_write(path, tensors):
            if lora_key in tensors:
                Path(path).write_bytes(b"partial safetensors data")
                raise OSError("injected write failure")
            real_save(path, tensors)

        monkeypatch.setattr(mx, "save_safetensors", fail_write)
    else:
        real_replace = os.replace

        def fail_replace(source, target):
            if Path(target) == adapter_file:
                assert Path(source).is_file()
                raise OSError("injected replace failure")
            real_replace(source, target)

        monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(RuntimeError, match=f"injected {stage} failure"):
        save_expanded_vocab_artifact(
            tmp_path, model=None, tokenizer=SimpleNamespace(), base_vocab_size=16,
            is_tied=True, added_tokens=["<new>"],
            extended_embed=SimpleNamespace(new_weights=added_rows),
        )

    assert adapter_file.read_bytes() == original_bytes
    assert {path.name for path in tmp_path.iterdir()} == {
        adapter_file.name, "added_tokens.safetensors", "added_tokens_info.json",
    }


@pytest.fixture(params=[(True, 42), (True, 73), (False, 42), (False, 73)],
                ids=["tied-42", "tied-73", "untied-42", "untied-73"])
def trained_expansion(tmp_path, request):
    tied, seed = request.param
    base = _make_tiny_llama(tmp_path / "base", tied=tied)
    adapter = tmp_path / "adapter"
    cfg = SoupConfig(
        base=str(base), backend="mlx", output=str(adapter),
        data={"train": "unused.jsonl", "train_on_responses_only": False, "max_length": 64,
              "add_new_tokens": ["<new_word>"], "new_special_tokens": ["<new_special>"]},
        training={"quantization": "none", "epochs": 1, "batch_size": 1, "seed": seed,
                  "lr": 0.05, "scheduler": "constant", "logging_steps": 1,
                  "lora": {"r": 4, "alpha": 8, "dropout": 0}},
    )
    trainer = MLXSFTTrainerWrapper(cfg)
    trainer.setup({"train": [
        {"text": "word_3 <new_special> word_4 <new_word>"},
        {"text": "<new_special> word_5 <new_word> word_6"},
    ]})
    trainer.train()
    trainer.model.eval()
    return base, adapter, trainer, tied


def test_trained_expanded_adapter_chat_infer_and_standalone_merge(
    trained_expansion, tmp_path, monkeypatch,
):
    from typer.testing import CliRunner

    from soup_cli.cli import app
    from soup_cli.utils.mlx_generation import load_native_model
    from tests.conftest import strip_ansi

    base, adapter, trainer, tied = trained_expansion
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    prompt = "word_3 <new_special> <new_word>"
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"prompt": prompt}) + "\n", encoding="utf-8")

    def invoke(*args, input=None):
        result = runner.invoke(app, ["--no-audit-log", "--no-telemetry", *args], input=input)
        assert result.exit_code == 0, (result.output, repr(result.exception))
        return " ".join(strip_ansi(result.output).split())

    chat = invoke("chat", "--backend", "mlx", "--model", str(adapter),
                  "--max-tokens", "2", "--temperature", "0", input=f"{prompt}\n/quit\n")
    assert "Assistant:" in chat and "Goodbye!" in chat
    invoke("infer", "--backend", "mlx", "--model", str(adapter), "--input", str(prompts),
           "--output", "infer.jsonl", "--max-tokens", "2", "--temperature", "0")
    original = json.loads(Path("infer.jsonl").read_text(encoding="utf-8"))
    assert original["prompt"] == prompt and original["tokens_generated"] > 0

    model, tokenizer, config = load_native_model(
        str(adapter), allow_vocab_expansion=True, return_config=True,
    )
    assert config["vocab_size"] == 18
    assert tokenizer.convert_tokens_to_ids(["<new_special>", "<new_word>"]) == [16, 17]
    assert "<new_special>" in tokenizer.all_special_tokens
    assert "<new_word>" not in tokenizer.all_special_tokens
    rows = mx.load(str(adapter / "added_tokens.safetensors"))
    assert mx.array_equal(model.model.embed_tokens.weight[16:], rows["new_embed_tokens"]).item()
    if not tied:
        assert mx.array_equal(model.lm_head.weight[16:], rows["new_lm_head"]).item()
    inputs = mx.array([[3, 16, 17, 4]])
    # Use the published LoRA tensors for the independent reference. The
    # trainer's additive vocabulary modules keep the separate saved rows.
    saved_lora = mx.load(str(adapter / "adapters.safetensors"))
    trainer.model.load_weights(list(saved_lora.items()), strict=False)
    expected = trainer.model(inputs)
    assert expected.shape == (1, 4, 18)
    assert mx.allclose(model(inputs), expected, rtol=1e-5, atol=1e-5).item()

    for dtype in ("float32", "float16", "bfloat16"):
        invoke("merge", "--backend", "mlx", "--adapter", str(adapter),
               "--output", dtype, "--dtype", dtype)
    base.rename(tmp_path / "base-away")
    adapter.rename(tmp_path / "adapter-away")
    for dtype, tolerance in (("float32", 1e-5), ("float16", 0.01), ("bfloat16", 0.07)):
        merged, merged_tokenizer, merged_config = load_native_model(dtype, return_config=True)
        assert merged_config["vocab_size"] == 18
        assert merged_config["tie_word_embeddings"] is tied
        assert merged_tokenizer.encode(prompt) == tokenizer.encode(prompt)
        assert "<new_special>" in merged_tokenizer.all_special_tokens
        weights = dict(tree_flatten(merged.parameters()))
        assert weights["model.embed_tokens.weight"].shape == (18, 32)
        assert not any("new_weights" in key or "lora_" in key for key in weights)
        if not tied:
            assert weights["lm_head.weight"].shape == (18, 32)
        assert mx.allclose(merged(inputs), expected, rtol=tolerance, atol=tolerance).item()
    invoke("infer", "--backend", "mlx", "--model", "float32", "--input", str(prompts),
           "--output", "merged-infer.jsonl", "--max-tokens", "2", "--temperature", "0")
    assert json.loads(Path("merged-infer.jsonl").read_text(encoding="utf-8")) == original


def test_expanded_merge_refuses_invalid_rows_and_tokenizer(
    trained_expansion, tmp_path, monkeypatch,
):
    from typer.testing import CliRunner

    from soup_cli.cli import app
    from tests.conftest import strip_ansi

    base, adapter, _, _ = trained_expansion
    monkeypatch.chdir(tmp_path)
    added_file = adapter / "added_tokens.safetensors"
    weights = mx.load(str(added_file))
    mx.eval(weights)

    def refusal(message):
        result = CliRunner().invoke(
            app, ["merge", "--backend", "mlx", "--adapter", str(adapter), "--output", "bad-output"],
        )
        assert result.exit_code == 1, (result.output, repr(result.exception))
        assert message in " ".join(strip_ansi(result.output).split())
        assert not Path("bad-output").exists()

    mx.save_safetensors(str(added_file), {**weights, "new_embed_tokens": mx.zeros((1, 32))})
    refusal("new_embed_tokens shape")
    mx.save_safetensors(str(added_file), {**weights, "new_embed_tokens": mx.full((2, 32), mx.nan)})
    refusal("Added token tensors must be finite floating point values")
    mx.save_safetensors(str(added_file), {**weights, "unexpected": mx.zeros((1,))})
    refusal("Unexpected tensors in added_tokens.safetensors")
    mx.save_safetensors(str(added_file), weights)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (adapter / name).write_bytes((base / name).read_bytes())
    refusal("Expanded MLX adapter tokenizer does not preserve the base token IDs")


class TestConsumerRefusals:
    def test_generation_read_native_adapter_refuses_expanded_vocab(self, tmp_path):
        from soup_cli.utils.mlx_generation import read_native_adapter

        # Case A: has added_tokens.safetensors
        (tmp_path / "added_tokens.safetensors").write_text("stub", encoding="utf-8")
        with pytest.raises(ValueError, match=r"expanded vocabularies \(#3089\)"):
            read_native_adapter(tmp_path)

        (tmp_path / "added_tokens.safetensors").unlink()

        # Case B: has vocab_expansion: true in adapter_config.json
        (tmp_path / "adapter_config.json").write_text(
            json.dumps({"model": "org/base", "vocab_expansion": True}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match=r"expanded vocabularies \(#3089\)"):
            read_native_adapter(tmp_path)

    def test_soup_merge_refuses_expanded_vocab(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        from typer.testing import CliRunner

        from soup_cli.cli import app

        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        out_dir = tmp_path / "out"

        # Case A: added_tokens.safetensors exists
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "org/base"}), encoding="utf-8"
        )
        (adapter_dir / "added_tokens.safetensors").write_text("stub", encoding="utf-8")

        runner = CliRunner()
        res = runner.invoke(
            app, ["merge", "--adapter", str(adapter_dir), "--output", str(out_dir)]
        )
        assert res.exit_code != 0
        refusal_msg = "soup merge does not support adapters with expanded vocabularies (#3089)"
        assert refusal_msg in res.output

        (adapter_dir / "added_tokens.safetensors").unlink()

        # Case B: vocab_expansion is true in adapter_config.json
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "org/base", "vocab_expansion": True}),
            encoding="utf-8",
        )
        res = runner.invoke(
            app, ["merge", "--adapter", str(adapter_dir), "--output", str(out_dir)]
        )
        assert res.exit_code != 0
        assert refusal_msg in res.output

        (adapter_dir / "adapter_config.json").unlink()

        # Case C: --backend mlx with added_tokens.safetensors (#3089, #2124)
        (adapter_dir / "added_tokens.safetensors").write_text("stub", encoding="utf-8")
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({
                "model": "org/base",
                "fine_tune_type": "lora",
                "lora_parameters": {"rank": 4, "scale": 1.0, "keys": ["q_proj"]},
            }),
            encoding="utf-8",
        )
        res = runner.invoke(
            app,
            ["merge", "--backend", "mlx", "--adapter", str(adapter_dir), "--output", str(out_dir)],
        )
        assert res.exit_code != 0
        assert "Expanded MLX adapter requires vocab_expansion: true" in res.output

        (adapter_dir / "added_tokens.safetensors").unlink()

        # Case D: --backend mlx with vocab_expansion: true in adapter_config.json (#3089, #2124)
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({
                "model": "org/base",
                "fine_tune_type": "lora",
                "lora_parameters": {"rank": 4, "scale": 1.0, "keys": ["q_proj"]},
                "vocab_expansion": True,
            }),
            encoding="utf-8",
        )
        res = runner.invoke(
            app,
            ["merge", "--backend", "mlx", "--adapter", str(adapter_dir), "--output", str(out_dir)],
        )
        assert res.exit_code != 0
        assert "Expanded MLX adapter requires added_tokens.safetensors" in res.output

    def test_padded_embeddings_unaligned_with_tokenizer_refused(self, tmp_path, monkeypatch):
        base_path = tmp_path / "base_padded"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)

        cfg = SoupConfig(
            base=str(base_path),
            backend="mlx",
            output=str(tmp_path / "out"),
            data={
                "train": "unused.jsonl",
                "train_on_responses_only": False,
                "max_length": 64,
                "add_new_tokens": ["<new_tok>"],
            },
            training={
                "quantization": "none",
                "epochs": 1,
                "batch_size": 1,
                "lora": {"r": 4, "alpha": 8, "dropout": 0, "target_modules": "auto"},
            },
        )
        trainer = MLXSFTTrainerWrapper(cfg)

        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        # Artificially expand model embed_tokens to 32 rows to simulate padded model
        model.model.embed_tokens = nn.Embedding(32, 32)

        import soup_cli.utils.mlx as mlx_mod

        monkeypatch.setattr(mlx_mod, "load_mlx_model", lambda *a, **kw: (model, tok))
        with pytest.raises(ValueError, match="does not match base embedding table rows"):
            trainer.setup({"train": [{"text": "word_3"}]})


class TestArtifactLoaderValidation:
    def test_base_vocab_size_mismatch_raises(self, tmp_path):
        base_path = tmp_path / "base"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        art_dir = tmp_path / "art"
        art_dir.mkdir()
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {"new_embed_tokens": mx.random.normal((2, 32))},
        )
        (art_dir / "added_tokens_info.json").write_text(
            json.dumps({
                "base_vocab_size": 32,  # mismatch with model's 16
                "added_vocab_size": 2,
                "is_tied": True,
                "added_tokens": ["<t1>", "<t2>"],
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"base_vocab_size \(32\) does not match"):
            load_expanded_vocab_artifact(art_dir, model, tok)

    def test_hidden_dim_mismatch_raises(self, tmp_path):
        base_path = tmp_path / "base"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        art_dir = tmp_path / "art"
        art_dir.mkdir()
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {"new_embed_tokens": mx.random.normal((2, 64))},  # hidden dim 64 != 32
        )
        (art_dir / "added_tokens_info.json").write_text(
            json.dumps({
                "base_vocab_size": 16,
                "added_vocab_size": 2,
                "is_tied": True,
                "added_tokens": ["<t1>", "<t2>"],
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="new_embed_tokens shape .* does not match expected"):
            load_expanded_vocab_artifact(art_dir, model, tok)

    def test_tied_status_mismatch_raises(self, tmp_path):
        base_path = tmp_path / "base"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        art_dir = tmp_path / "art"
        art_dir.mkdir()
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {
                "new_embed_tokens": mx.random.normal((2, 32)),
                "new_lm_head": mx.random.normal((2, 32)),
            },
        )
        (art_dir / "added_tokens_info.json").write_text(
            json.dumps({
                "base_vocab_size": 16,
                "added_vocab_size": 2,
                "is_tied": False,  # model is tied=True
                "added_tokens": ["<t1>", "<t2>"],
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="does not match model tie_word_embeddings"):
            load_expanded_vocab_artifact(art_dir, model, tok)

    def test_token_id_assignment_mismatch_raises(self, tmp_path):
        base_path = tmp_path / "base"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        art_dir = tmp_path / "art"
        art_dir.mkdir()
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {"new_embed_tokens": mx.random.normal((1, 32))},
        )
        # Tokenizer already has 'word_3' at ID 3
        (art_dir / "added_tokens_info.json").write_text(
            json.dumps({
                "base_vocab_size": 16,
                "added_vocab_size": 1,
                "is_tied": True,
                "added_tokens": ["word_3"],  # Existing token has ID 3 != 16
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="assigned ID 3, but expected 16"):
            load_expanded_vocab_artifact(art_dir, model, tok)

    def test_malformed_json_raises(self, tmp_path):
        base_path = tmp_path / "base"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        art_dir = tmp_path / "art"
        art_dir.mkdir()
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {"new_embed_tokens": mx.random.normal((1, 32))},
        )
        (art_dir / "added_tokens_info.json").write_text("not json!", encoding="utf-8")
        with pytest.raises(ValueError, match="Malformed or invalid metadata"):
            load_expanded_vocab_artifact(art_dir, model, tok)

        # Missing required key
        (art_dir / "added_tokens_info.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match=r"Malformed or invalid metadata .* 'base_vocab_size'"):
            load_expanded_vocab_artifact(art_dir, model, tok)

    def test_special_token_status_preserved_after_reload(self, tmp_path):
        base_path = tmp_path / "base"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        art_dir = tmp_path / "art"
        art_dir.mkdir()
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {"new_embed_tokens": mx.random.normal((2, 32))},
        )
        (art_dir / "added_tokens_info.json").write_text(
            json.dumps({
                "base_vocab_size": 16,
                "added_vocab_size": 2,
                "is_tied": True,
                "added_tokens": ["<my_spec>", "<my_reg>"],
                "added_special_tokens": ["<my_spec>"],
                "added_regular_tokens": ["<my_reg>"],
            }),
            encoding="utf-8",
        )
        load_expanded_vocab_artifact(art_dir, model, tok)
        hf_tok = getattr(tok, "_tokenizer", tok)
        assert "<my_spec>" in hf_tok.all_special_tokens
        assert "<my_reg>" not in hf_tok.all_special_tokens

    def test_non_list_added_tokens_metadata_raises(self, tmp_path):
        base_path = tmp_path / "base"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        art_dir = tmp_path / "art"
        art_dir.mkdir()
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {"new_embed_tokens": mx.random.normal((1, 32))},
        )
        (art_dir / "added_tokens_info.json").write_text(
            json.dumps({
                "base_vocab_size": 16,
                "added_vocab_size": 1,
                "is_tied": True,
                "added_tokens": "not a list",
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Malformed or invalid metadata"):
            load_expanded_vocab_artifact(art_dir, model, tok)

    def test_untied_missing_or_mismatched_head_shape_raises(self, tmp_path):
        base_path = tmp_path / "base_untied"
        _make_tiny_llama(base_path, tied=False, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        art_dir = tmp_path / "art"
        art_dir.mkdir()

        # Case 1: missing new_lm_head entirely in untied artifact
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {"new_embed_tokens": mx.random.normal((2, 32))},
        )
        (art_dir / "added_tokens_info.json").write_text(
            json.dumps({
                "base_vocab_size": 16,
                "added_vocab_size": 2,
                "is_tied": False,
                "added_tokens": ["<t1>", "<t2>"],
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing 'new_lm_head'"):
            load_expanded_vocab_artifact(art_dir, model, tok)

        # Case 2: mismatched new_lm_head shape
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {
                "new_embed_tokens": mx.random.normal((2, 32)),
                "new_lm_head": mx.random.normal((2, 64)),
            },
        )
        with pytest.raises(ValueError, match=r"new_lm_head shape .* does not match expected"):
            load_expanded_vocab_artifact(art_dir, model, tok)

    def test_added_vocab_size_mismatch_with_token_count_raises(self, tmp_path):
        base_path = tmp_path / "base"
        _make_tiny_llama(base_path, tied=True, vocab_size=16)
        from soup_cli.utils.mlx import load_mlx_model

        model, tok = load_mlx_model(base_path, quantization="none")
        art_dir = tmp_path / "art"
        art_dir.mkdir()
        mx.save_safetensors(
            str(art_dir / "added_tokens.safetensors"),
            {"new_embed_tokens": mx.random.normal((2, 32))},
        )
        (art_dir / "added_tokens_info.json").write_text(
            json.dumps({
                "base_vocab_size": 16,
                "added_vocab_size": 3,
                "is_tied": True,
                "added_tokens": ["<t1>", "<t2>"],
            }),
            encoding="utf-8",
        )
        with pytest.raises(
            ValueError,
            match=r"added_vocab_size \(3\) does not match length of added_tokens \(2\)",
        ):
            load_expanded_vocab_artifact(art_dir, model, tok)
