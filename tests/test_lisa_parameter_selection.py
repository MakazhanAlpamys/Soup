"""CPU regressions for LISA's embedding, head and final-norm selection (#3504)."""

from types import SimpleNamespace

import pytest


def _selected_layers(model, train_embeddings):
    """Yield the selected layer before and after an actual callback resample."""
    from soup_cli.config.schema import TrainingConfig
    from soup_cli.utils.peft_wiring import apply_lisa_setup, attach_lisa_callback

    config = TrainingConfig(
        lisa_enabled=True,
        lisa_num_layers=1,
        lisa_interval_steps=1,
        lisa_train_embeddings=train_embeddings,
    )
    callbacks = []
    assert apply_lisa_setup(model, config)
    assert attach_lisa_callback(SimpleNamespace(add_callback=callbacks.append), config)
    (callback,) = callbacks
    callback.on_train_begin(None, None, model=model)
    (first,) = callback._active_layers
    yield first
    for step in range(1, 17):
        callback.on_step_end(None, SimpleNamespace(global_step=step), model=model)
        (selected,) = callback._active_layers
        if selected != first:
            yield selected
            return
    pytest.fail("LISA never switched decoder layers")


@pytest.mark.parametrize("train_embeddings", [True, False])
@pytest.mark.parametrize(
    "model_type, family_config, tied, outer_norm, inner_norm",
    [
        (
            "bloom",
            {"n_layer": 2, "n_head": 2},
            True,
            "transformer.ln_f",
            "transformer.h.{}.input_layernorm",
        ),
        (
            "gpt_neox",
            {"num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 32},
            False,
            "gpt_neox.final_layer_norm",
            "gpt_neox.layers.{}.input_layernorm",
        ),
        (
            "opt",
            {
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "ffn_dim": 32,
                "word_embed_proj_dim": 16,
            },
            True,
            "model.decoder.final_layer_norm",
            "model.decoder.layers.{}.final_layer_norm",
        ),
        (
            "llama",
            {
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 32,
            },
            False,
            "model.norm",
            "model.layers.{}.input_layernorm",
        ),
    ],
    ids=["bloom", "gpt-neox", "opt", "llama"],
)
def test_gradients_follow_embedding_policy_across_layer_switch(
    model_type,
    family_config,
    tied,
    outer_norm,
    inner_norm,
    train_embeddings,
):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.AutoConfig.for_model(
        model_type,
        vocab_size=17,
        hidden_size=16,
        tie_word_embeddings=tied,
        **family_config,
    )
    model = transformers.AutoModelForCausalLM.from_config(config)
    embedding = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    assert (embedding is head) is tied
    embedding_group = [embedding, head, model.get_submodule(outer_norm).weight]
    if model_type == "bloom":
        embedding_norm = model.transformer.word_embeddings_layernorm
        embedding_group.extend((embedding_norm.weight, embedding_norm.bias))
    tokens = torch.tensor([[1, 3, 7, 9, 2]])
    for selected in _selected_layers(model, train_embeddings):
        model.zero_grad(set_to_none=True)
        model(tokens, labels=tokens, use_cache=False).loss.backward()
        for weight in embedding_group:
            assert weight.requires_grad is train_embeddings
            assert (weight.grad is not None) is train_embeddings
        for layer in range(2):
            weight = model.get_submodule(inner_norm.format(layer)).weight
            assert weight.requires_grad is (layer == selected)
            assert (weight.grad is not None) is (layer == selected)


@pytest.mark.parametrize("train_embeddings", [True, False])
@pytest.mark.parametrize("stack_name", ["layers", "decoder_layers", "transformer_layers"])
def test_decoder_lookalikes_follow_the_selected_layer(train_embeddings, stack_name):
    nn = pytest.importorskip("torch.nn")
    model = nn.Module()
    layers = nn.ModuleList(
        [
            nn.ModuleDict(
                {
                    "shadow_lm_head": nn.Linear(2, 2),
                    "word_embeddings_backup": nn.Embedding(3, 2),
                    "final_layernorm": nn.LayerNorm(2),
                    "final_layer_norm": nn.LayerNorm(2),
                }
            )
            for _ in range(2)
        ]
    )
    model.add_module(stack_name, layers)
    for selected in _selected_layers(model, train_embeddings):
        for i, layer in enumerate(layers):
            for name, param in layer.named_parameters():
                assert param.requires_grad is (i == selected), name


@pytest.mark.parametrize(
    "name, expected",
    [
        ("transformer.wte.weight", True),
        ("transformer.wpe.weight", True),
        ("model.final_layernorm.bias", True),
        ("wrapped.model.norm.weight", True),
        ("submodel.norm.weight", False),
        ("branch.0.lm_head.weight", True),
        ("transformer.h.0.lm_head.weight", False),
        ("model.layers.0.final_layer_norm.bias", False),
        ("model.word_embeddings_backup.weight", False),
        ("transformer.word_embeddings_layernorm_backup.weight", False),
        ("model.lm_head", False),
        ("", False),
    ],
)
def test_always_on_requires_complete_module_segments(name, expected):
    from soup_cli.utils.lisa import _is_always_on

    assert _is_always_on(name) is expected
