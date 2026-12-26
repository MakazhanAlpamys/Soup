"""Select which decoder layers train their LoRA adapters."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

N_LAYERS = 6
VOCAB = 64


def _model(kind: str = "llama"):
    pytest.importorskip("peft")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(7)
    if kind == "llama":
        config = AutoConfig.for_model(
            "llama",
            vocab_size=VOCAB,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=N_LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        targets = ["q_proj", "v_proj", "down_proj"]
    else:
        config = AutoConfig.for_model(
            "qwen3_5_text",
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            full_attention_interval=4,
            tie_word_embeddings=False,
            max_position_embeddings=64,
        )
        targets = ["q_proj", "v_proj", "in_proj_qkv", "out_proj", "down_proj"]
    model = AutoModelForCausalLM.from_config(config).float()
    return get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=targets, lora_dropout=0.0)
    )


def _batches(n=2, seq=12, seed=3):
    import torch

    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ids = torch.randint(0, VOCAB, (2, seq), generator=gen)
        out.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids})
    return out


def _trainable_layers(model):
    from soup_cli.utils.layer_select import _LAYER_RE

    return sorted(
        {
            int(_LAYER_RE.search(n).group(1))
            for n, p in model.named_parameters()
            if p.requires_grad and "lora_" in n
        }
    )


def test_adapters_are_grouped_by_layer():
    from soup_cli.utils.layer_select import adapter_params_by_layer

    by_layer = adapter_params_by_layer(_model())
    assert sorted(by_layer) == list(range(N_LAYERS))
    assert all("lora_" in name for params in by_layer.values() for name, _p in params)


def test_qwen35_layers_are_found_in_both_layer_types():
    from soup_cli.utils.layer_select import adapter_params_by_layer

    by_layer = adapter_params_by_layer(_model("qwen3_5"))
    assert sorted(by_layer) == [0, 1, 2, 3]
    names = {n for params in by_layer.values() for n, _p in params}
    assert any("in_proj_qkv" in n for n in names) and any("q_proj" in n for n in names)


def test_no_adapter_is_refused():
    import torch

    from soup_cli.utils.layer_select import adapter_params_by_layer

    with pytest.raises(
        ValueError,
        match="the model has no trainable LoRA parameter inside a numbered decoder layer",
    ):
        adapter_params_by_layer(torch.nn.Linear(2, 2))


def test_mask_freezes_the_other_layers_and_refuses_unknown_ones():
    from soup_cli.utils.layer_select import adapter_params_by_layer, apply_layer_mask

    model = _model()
    by_layer = adapter_params_by_layer(model)
    count = apply_layer_mask(by_layer, [1, 4])
    assert _trainable_layers(model) == [1, 4]
    assert count == sum(p.numel() for idx in (1, 4) for _n, p in by_layer[idx])
    apply_layer_mask(by_layer, [0])
    assert _trainable_layers(model) == [0]
    with pytest.raises(
        ValueError, match=r"training\.lora_layers: layer\(s\) \[6\] have no adapter"
    ):
        apply_layer_mask(by_layer, [N_LAYERS])


def test_frozen_layers_get_no_gradient():
    from soup_cli.utils.layer_select import adapter_params_by_layer, apply_layer_mask

    model = _model()
    by_layer = adapter_params_by_layer(model)
    apply_layer_mask(by_layer, [2, 3])
    model(**_batches(1)[0]).loss.backward()
    for idx, params in by_layer.items():
        got = [p.grad is not None for _n, p in params]
        assert all(got) if idx in (2, 3) else not any(got), idx


def test_top_k_and_draw():
    from soup_cli.utils.layer_select import draw, top_k

    assert top_k({0: 0.1, 1: 0.9, 2: 0.5, 3: 0.9}, 2) == [1, 3]
    assert top_k({0: 1.0, 1: 1.0}, 1) == [0]  # ties: the lower index
    assert top_k({0: 1.0}, 3) == [0]
    picked = draw(range(10), 3, random.Random(0))
    assert picked == draw(range(10), 3, random.Random(0)) and len(set(picked)) == 3


def test_grad_scores_cover_every_layer_and_leave_no_grad():
    from soup_cli.utils.layer_select import adapter_params_by_layer, grad_scores

    model = _model()
    by_layer = adapter_params_by_layer(model)
    scores = grad_scores(model, by_layer, _batches(), "cpu")
    assert sorted(scores) == list(range(N_LAYERS))
    assert all(v > 0 for v in scores.values())
    assert all(p.grad is None for p in model.parameters())


def test_angular_scores_are_distances():
    from soup_cli.utils.layer_select import adapter_params_by_layer, angular_scores

    model = _model()
    scores = angular_scores(model, adapter_params_by_layer(model), _batches(), "cpu")
    assert sorted(scores) == list(range(N_LAYERS))
    assert all(0.0 <= v <= 1.0 for v in scores.values())


@pytest.mark.parametrize("method", ["grad", "angular"])
def test_scored_choice_restores_the_rng_and_the_mode(method):
    import torch

    from soup_cli.utils.layer_select import LayerSelectPolicy, adapter_params_by_layer, choose

    model = _model()
    model.train()
    by_layer = adapter_params_by_layer(model)
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    sel = choose(
        LayerSelectPolicy(method, k=2), model, by_layer, _batches(), "cpu", random.Random(0)
    )
    assert torch.equal(torch.random.get_rng_state(), before)
    assert model.training
    assert len(sel.layers) == 2 and set(sel.scores) == set(range(N_LAYERS))
    assert sel.layers == sorted(sel.layers)
    assert set(sel.layers) == set(sorted(sel.scores, key=lambda i: -sel.scores[i])[:2])


@pytest.mark.parametrize("method", ["grad", "angular"])
@pytest.mark.parametrize("probe_fails", [False, True])
def test_scored_choice_restores_mps_rng_without_hardware(monkeypatch, method, probe_fails):
    import torch

    from soup_cli.utils import layer_select

    # Stand in for the MPS default generator on any platform, independently of CPU RNG.
    mps = torch.Generator().manual_seed(17)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda device=None: mps.get_state())
    monkeypatch.setattr(torch.mps, "set_rng_state", lambda state, device=None: mps.set_state(state))
    model = torch.nn.Linear(2, 2).eval()
    cpu_before = torch.random.get_rng_state()
    mps_before = mps.get_state()
    python_before = random.getstate()

    def score(probe_model, _layers, _batches, device):
        assert device.type == "mps"
        assert probe_model.training == (method == "grad")
        torch.rand(8)
        torch.rand(8, generator=mps)
        random.random()
        assert not torch.equal(mps.get_state(), mps_before)
        if probe_fails:
            raise RuntimeError("probe failed")
        return {0: 1.0}

    monkeypatch.setattr(layer_select, f"{method}_scores", score)

    def choose():
        return layer_select.choose(
            layer_select.LayerSelectPolicy(method, k=1), model, {0: []}, [], "mps", random.Random(0)
        )

    if probe_fails:
        with pytest.raises(RuntimeError) as exc_info:
            choose()
        assert str(exc_info.value) == "probe failed"
    else:
        assert choose().layers == [0]
    assert torch.equal(torch.random.get_rng_state(), cpu_before)
    assert torch.equal(mps.get_state(), mps_before)
    assert random.getstate() == python_before
    assert not model.training


@pytest.mark.parametrize("method", ["grad", "angular"])
def test_scored_choice_restores_real_mps_rng(method):
    import torch

    from soup_cli.utils.layer_select import LayerSelectPolicy, adapter_params_by_layer, choose

    if not torch.backends.mps.is_available():
        pytest.skip("requires an MPS device")
    model = _model().to("mps")
    before = torch.mps.get_rng_state()

    def stochastic_batches():
        # Score both methods with a probe that consumes the real device RNG.
        torch.rand(8, device="mps")
        assert not torch.equal(torch.mps.get_rng_state(), before)
        yield from _batches(n=1)

    selection = choose(
        LayerSelectPolicy(method, k=2), model, adapter_params_by_layer(model),
        stochastic_batches(), "mps", random.Random(0),
    )
    assert len(selection.layers) == 2
    assert torch.equal(torch.mps.get_rng_state(), before)


def test_policy_validation():
    from soup_cli.utils.layer_select import LayerSelectPolicy

    with pytest.raises(ValueError):
        LayerSelectPolicy("best", k=2)
    with pytest.raises(ValueError):
        LayerSelectPolicy("fixed")
    with pytest.raises(ValueError):
        LayerSelectPolicy("grad")
    LayerSelectPolicy("fixed", layers=(1, 2))


def _callback(method, tmp_path, **kw):
    from soup_cli.utils import layer_select

    dataset = [{"input_ids": b["input_ids"][0].tolist()} for b in _batches(3)]

    def collator(items):
        import torch

        ids = torch.tensor([it["input_ids"] for it in items])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}

    policy = layer_select.LayerSelectPolicy(method, **kw)
    return layer_select.LayerSelectCallback(
        policy, dataset=dataset, collator=collator, batch_size=2, output_dir=str(tmp_path)
    )


@pytest.mark.parametrize(
    "method,kw",
    [
        ("fixed", {"layers": (0, 5)}),
        ("random", {"k": 3}),
        ("grad", {"k": 2}),
        ("angular", {"k": 2}),
        ("lisa", {"k": 2}),
    ],
)
def test_callback_selects_at_train_begin_and_records(tmp_path, method, kw):
    model = _model()
    cb = _callback(method, tmp_path, **kw)
    args = SimpleNamespace(device="cpu")
    cb.on_train_begin(args, SimpleNamespace(global_step=0), None, model=model)
    layers = _trainable_layers(model)
    assert layers == cb.selection.layers
    assert len(layers) == (2 if method == "fixed" else kw["k"])
    record = json.loads((tmp_path / "lora_layers.json").read_text())
    assert record["method"] == method and record["layers"] == layers
    if method in ("grad", "angular"):
        assert len(record["scores"]) == N_LAYERS


def test_lisa_redraws_on_the_interval_and_clears_optimizer_state(tmp_path):
    import torch

    model = _model()
    cb = _callback("lisa", tmp_path, k=2, interval_steps=3, seed=5)
    args = SimpleNamespace(device="cpu")
    cb.on_train_begin(args, SimpleNamespace(global_step=0), None, model=model)
    first = list(cb.selection.layers)
    optimizer = torch.optim.AdamW([p for _, p in model.named_parameters()])
    for idx in first:
        for _n, p in cb.by_layer[idx]:
            optimizer.state[p] = {"step": torch.tensor(1.0)}
    cb.on_step_end(args, SimpleNamespace(global_step=2), None, model=model, optimizer=optimizer)
    assert cb.selection.layers == first  # not on the interval
    seen = set()
    for step in (3, 6, 9, 12):
        cb.on_step_end(
            args, SimpleNamespace(global_step=step), None, model=model, optimizer=optimizer
        )
        assert _trainable_layers(model) == cb.selection.layers
        seen.add(tuple(cb.selection.layers))
    assert len(seen) > 1
    for idx in set(first) - set(cb.selection.layers):
        for _n, p in cb.by_layer[idx]:
            assert p not in optimizer.state
    record = json.loads((tmp_path / "lora_layers.json").read_text())
    assert [h["step"] for h in record["history"]] == [0, 3, 6, 9, 12]


def test_non_lisa_methods_never_redraw(tmp_path):
    model = _model()
    cb = _callback("random", tmp_path, k=2)
    args = SimpleNamespace(device="cpu")
    cb.on_train_begin(args, SimpleNamespace(global_step=0), None, model=model)
    first = list(cb.selection.layers)
    cb.on_step_end(args, SimpleNamespace(global_step=20), None, model=model)
    assert cb.selection.layers == first


def _cfg(*, task="sft", backend="transformers", modality="text", **training):
    from soup_cli.config.schema import SoupConfig

    settings = {"lora": {"r": 4, "target_modules": ["q_proj"]}}
    settings.update(training)
    return SoupConfig.model_validate(
        {
            "base": "example/model",
            "data": {"train": "train.jsonl", "chat_template": "chatml"},
            "task": task,
            "backend": backend,
            "modality": modality,
            "training": settings,
        }
    )


def test_schema_accepts_each_method():
    assert _cfg(lora_layers={"method": "grad", "k": 8}).training.lora_layers.k == 8
    assert _cfg(lora_layers={"method": "fixed", "layers": [1, 2]}).training.lora_layers.layers
    assert _cfg(lora_layers={"method": "lisa", "k": 2, "interval_steps": 5})
    assert _cfg().training.lora_layers is None


@pytest.mark.parametrize(
    "bad",
    [
        {"method": "grad"},
        {"method": "fixed", "k": 2},
        {"method": "grad", "k": 2, "layers": [1]},
        {"method": "fixed", "layers": [-1]},
        {"method": "grad", "k": 0},
        {"method": "best", "k": 2},
        {"method": "grad", "k": 2, "extra": 1},
    ],
)
def test_schema_refuses_bad_blocks(bad):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="training.lora_layers"):
        _cfg(lora_layers=bad)


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"lora": {"r": 0}}, "training.lora_layers requires training.lora.r > 0"),
        (
            {"freeze_layers": 2},
            "training.lora_layers is mutually exclusive with training.freeze_layers",
        ),
        (
            {"freeze_ratio": 0.5},
            "training.lora_layers is mutually exclusive with training.freeze_ratio",
        ),
        (
            {"unfrozen_parameters": ["q_proj"]},
            "training.lora_layers is mutually exclusive with training.unfrozen_parameters",
        ),
        (
            {"lisa_enabled": True, "lisa_num_layers": 2},
            "training.lora_layers is mutually exclusive with training.lisa_enabled",
        ),
        ({"lisa_num_layers": 3}, "training.lora_layers is mutually exclusive with training.lisa_*"),
        (
            {"lora": {"r": 4, "use_vera": True}},
            "training.lora_layers is mutually exclusive with training.lora.use_vera",
        ),
        (
            {"use_lorafa": True},
            "training.lora_layers is mutually exclusive with training.use_lorafa",
        ),
        (
            {"relora_steps": 20},
            "training.lora_layers is mutually exclusive with training.relora_steps",
        ),
    ],
)
def test_schema_refuses_ambiguous_trainability(settings, message):
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as exc_info:
        _cfg(lora_layers={"method": "grad", "k": 2}, **settings)
    assert message in str(exc_info.value)


@pytest.mark.parametrize(
    "settings",
    [
        {"task": "pretrain"},
        {"backend": "mlx"},
        {"modality": "vision"},
    ],
)
def test_schema_requires_transformers_text_sft(settings):
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as exc_info:
        _cfg(lora_layers={"method": "random", "k": 2}, **settings)
    assert (
        "training.lora_layers requires task='sft', backend='transformers' and modality='text'"
        in str(exc_info.value)
    )


@pytest.mark.parametrize(
    "policy, message",
    [
        ({"method": "fixed", "layers": [True]}, "layers entries must be ints, not bools"),
        ({"method": "fixed", "layers": [1], "k": 2}, "k only applies to sampled or scored methods"),
        ({"method": "random", "k": 2, "interval_steps": 20}, "interval_steps only applies to lisa"),
        (
            {"method": "lisa", "k": 2, "probe_rows": 64},
            "probe_rows only applies to grad and angular",
        ),
        ({"method": "fixed", "layers": [1], "seed": 0}, "seed only applies to random and lisa"),
    ],
)
def test_schema_refuses_inactive_tunables(policy, message):
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as exc_info:
        _cfg(lora_layers=policy)
    assert message in str(exc_info.value)


def test_attach_reads_the_config(tmp_path):
    from soup_cli.utils.layer_select import attach_layer_select_callback

    added = []
    trainer = SimpleNamespace(
        add_callback=added.append,
        train_dataset=[],
        data_collator=None,
        args=SimpleNamespace(per_device_train_batch_size=4),
    )
    tcfg = _cfg(lora_layers={"method": "lisa", "k": 3, "interval_steps": 7}).training
    assert attach_layer_select_callback(trainer, tcfg, str(tmp_path))
    assert added[0].policy.k == 3 and added[0].policy.interval_steps == 7
    assert added[0].batch_size == 4
    assert not attach_layer_select_callback(trainer, _cfg().training, str(tmp_path))


def test_layer_selection_launch_requires_one_process(monkeypatch):
    from soup_cli.trainer.sft import SFTTrainerWrapper

    monkeypatch.setenv("WORLD_SIZE", "2")
    cfg = _cfg(lora_layers={"method": "lisa", "k": 2})
    trainer = SFTTrainerWrapper(cfg)
    with pytest.raises(ValueError) as exc_info:
        trainer.setup({})
    assert str(exc_info.value) == (
        "training.lora_layers requires single-device training without DeepSpeed or FSDP"
    )


def test_trainer_updates_selected_adapters_and_keeps_all_checkpoint_weights(tmp_path):
    from transformers import Trainer, TrainingArguments

    from soup_cli.utils.layer_select import adapter_params_by_layer, attach_layer_select_callback
    from soup_cli.utils.layer_stream_runtime import assert_streamed_adapter_saved

    model = _model()
    before = {
        idx: [(param, param.detach().clone()) for _, param in params]
        for idx, params in adapter_params_by_layer(model).items()
    }
    ids = _batches(n=1)[0]["input_ids"][0].tolist()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path),
            use_cpu=True,
            max_steps=1,
            save_steps=1,
            remove_unused_columns=False,
            report_to=[],
        ),
        train_dataset=[{"input_ids": ids, "labels": ids}],
    )
    tcfg = _cfg(lora_layers={"method": "fixed", "layers": [3]}).training
    attach_layer_select_callback(trainer, tcfg, str(tmp_path))
    trainer.train()

    changed = {idx for idx, params in before.items() if any(not p.equal(v) for p, v in params)}
    assert changed == {3}
    checkpoint = tmp_path / "checkpoint-1"
    assert_streamed_adapter_saved(model, str(checkpoint))
    assert json.loads((checkpoint / "lora_layers.json").read_text())["layers"] == [3]


def test_lisa_checkpoint_restores_mask_and_next_draw(tmp_path):
    args = SimpleNamespace(device="cpu", output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=0)
    model = _model()
    cb = _callback("lisa", tmp_path, k=2, interval_steps=1, seed=5)
    cb.on_train_begin(args, state, model=model)
    (tmp_path / "checkpoint-1").mkdir()
    state.global_step = 1
    cb.on_step_end(args, state, model=model)
    cb.on_save(args, state, model=model)
    record = json.loads((tmp_path / "checkpoint-1" / "lora_layers.json").read_text())
    assert record["policy"] == {
        "method": "lisa",
        "k": 2,
        "layers": [],
        "probe_rows": 64,
        "interval_steps": 1,
        "seed": 5,
    }
    resumed = _callback("lisa", tmp_path, k=2, interval_steps=1, seed=5)
    resumed.resume_checkpoint = str(tmp_path / "checkpoint-1")
    new_model = _model()
    resumed.on_train_begin(args, state, model=new_model)
    assert _trainable_layers(new_model) == _trainable_layers(model)
    state.global_step = 2
    cb.on_step_end(args, state, model=model)
    resumed.on_step_end(args, state, model=new_model)
    assert _trainable_layers(new_model) == _trainable_layers(model)


@pytest.fixture
def layer_sft(tmp_path, monkeypatch):
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    from soup_cli.trainer.sft import SFTTrainerWrapper
    from tests.test_freeze_lora_layers import _dataset, _tiny_llama_dir

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    base = _tiny_llama_dir(tmp_path, n_layers=4)

    def build(output, policy):
        cfg = _cfg(
            lora_layers=policy,
            quantization="none",
            batch_size=1,
            gradient_accumulation_steps=1,
            epochs=1,
            lr=1e-3,
            save_steps=1,
            rewind_log=False,
        )
        cfg = cfg.model_copy(
            update={
                "base": base,
                "output": str(output),
                "data": cfg.data.model_copy(update={"val_split": 0.0, "max_length": 64}),
            }
        )
        wrapper = SFTTrainerWrapper(cfg, device="cpu")
        wrapper.setup(_dataset())
        return wrapper

    return build


@pytest.mark.parametrize("method", ["fixed", "lisa"])
def test_sft_wrapper_resumes_selection_and_optimizer(tmp_path, layer_sft, method):
    import torch
    from transformers import TrainerCallback

    from soup_cli.utils.layer_select import RECORD_NAME

    policy = (
        {"method": "fixed", "layers": [2]}
        if method == "fixed"
        else {"method": "lisa", "k": 1, "interval_steps": 2, "seed": 1}
    )
    source = tmp_path / "source"
    dest = tmp_path / "resumed"
    original = layer_sft(source, policy)
    assert original.train()["total_steps"] == 3
    checkpoint = source / "checkpoint-1"
    assert (checkpoint / "optimizer.pt").is_file()
    saved = json.loads((checkpoint / RECORD_NAME).read_text(encoding="utf-8"))

    class ObserveResume(TrainerCallback):
        def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
            assert state.global_step == 1
            assert _trainable_layers(model) == saved["layers"]
            assert {int(entry["step"]) for entry in optimizer.state.values()} == {1}

    resumed = layer_sft(dest, policy)
    resumed.trainer.add_callback(ObserveResume())
    assert resumed.train(resume_from_checkpoint=str(checkpoint))["total_steps"] == 3
    expected = json.loads((source / "checkpoint-3" / RECORD_NAME).read_text(encoding="utf-8"))
    actual = json.loads((dest / "checkpoint-3" / RECORD_NAME).read_text(encoding="utf-8"))
    assert actual == expected
    if method == "lisa":
        assert [draw["step"] for draw in actual["history"]] == [0, 2]
        assert actual["layers"] != saved["layers"]
    original_parameters = dict(original.model.named_parameters())
    for name, param in resumed.model.named_parameters():
        if "lora_" in name:
            torch.testing.assert_close(param, original_parameters[name])


def test_sft_wrapper_refuses_removing_policy_on_resume(tmp_path, layer_sft):
    from soup_cli.utils.layer_select import RECORD_NAME

    source = tmp_path / "source"
    original = layer_sft(source, {"method": "fixed", "layers": [2]})
    original.train()
    checkpoint = source / "checkpoint-1"
    assert (checkpoint / RECORD_NAME).is_file()
    resumed = layer_sft(tmp_path / "resumed", None)

    with pytest.raises(ValueError) as exc_info:
        resumed.train(resume_from_checkpoint=str(checkpoint))
    assert str(exc_info.value) == (
        f"training.lora_layers cannot resume from {checkpoint / RECORD_NAME}: "
        "the checkpoint used layer selection but the current run has no policy"
    )


@pytest.mark.parametrize("enable_policy", [False, True])
def test_sft_wrapper_resumes_legacy_checkpoint_only_without_policy(
    tmp_path, layer_sft, enable_policy
):
    from soup_cli.utils.layer_select import RECORD_NAME

    source = tmp_path / "source"
    original = layer_sft(source, None)
    assert original.train()["total_steps"] == 3
    checkpoint = source / "checkpoint-1"
    assert not (checkpoint / RECORD_NAME).exists()
    # The run root can carry a record from a separate invocation.
    (source / RECORD_NAME).write_text("{}", encoding="utf-8")

    policy = {"method": "fixed", "layers": [2]} if enable_policy else None
    resumed = layer_sft(tmp_path / "resumed", policy)
    if enable_policy:
        with pytest.raises(ValueError) as exc_info:
            resumed.train(resume_from_checkpoint=str(checkpoint))
        assert str(exc_info.value) == (
            f"training.lora_layers cannot resume from {checkpoint / RECORD_NAME}: "
            "the checkpoint has no layer selection metadata"
        )
    else:
        assert resumed.train(resume_from_checkpoint=str(checkpoint))["total_steps"] == 3
        assert _trainable_layers(resumed.model) == list(range(4))


@pytest.mark.parametrize("method", ["grad", "angular"])
def test_sft_wrapper_scores_prepared_training_data(tmp_path, layer_sft, method):
    from soup_cli.utils.layer_select import RECORD_NAME

    wrapper = layer_sft(tmp_path / "scored", {"method": method, "k": 2, "probe_rows": 2})
    assert wrapper.train()["total_steps"] == 3
    checkpoint = tmp_path / "scored" / "checkpoint-1"
    record = json.loads((checkpoint / RECORD_NAME).read_text(encoding="utf-8"))
    assert record["method"] == method
    assert len(record["layers"]) == 2
    assert set(record["scores"]) == {"0", "1", "2", "3"}
    assert _trainable_layers(wrapper.model) == record["layers"]


def test_resident_cut_keeps_trainable_embedding_adapter():
    import torch

    from soup_cli.utils.layer_select import cut_input_grads

    model = _model()
    embedding = model.get_input_embeddings()
    embedding.register_parameter("offset", torch.nn.Parameter(embedding.weight.new_zeros(1)))
    model.enable_input_require_grads()
    assert cut_input_grads(model) == "kept: the input embedding trains"
    assert embedding._forward_hooks


def test_frozen_adapters_still_count_as_the_saved_adapter(tmp_path):
    """The streamed save guard expects every adapter tensor, frozen by selection or not."""
    from soup_cli.utils.layer_select import adapter_params_by_layer, apply_layer_mask
    from soup_cli.utils.layer_stream_runtime import assert_streamed_adapter_saved

    model = _model()
    apply_layer_mask(adapter_params_by_layer(model), [1])
    model.save_pretrained(str(tmp_path))
    assert_streamed_adapter_saved(model, str(tmp_path))


def test_cut_input_grads_stops_the_backward_and_keeps_the_gradients():
    """Resident path: without the input-grad hook the backward never runs the frozen layers below
    the lowest trainable one, and the trainable adapters get the same gradients."""
    pytest.importorskip("peft")
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    from soup_cli.utils.layer_select import (
        adapter_params_by_layer,
        apply_layer_mask,
        cut_input_grads,
    )

    def build():
        cfg = transformers.LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        torch.manual_seed(0)
        base = transformers.LlamaForCausalLM(cfg)
        for p in base.parameters():
            p.requires_grad_(False)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(
            base, LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
        )
        model.enable_input_require_grads()
        model.train()
        by_layer = adapter_params_by_layer(model)
        apply_layer_mask(by_layer, [3])
        return model, by_layer

    def run(model):
        calls = []
        layer0 = model.base_model.model.model.layers[0]
        handle = layer0.register_full_backward_hook(lambda *a: calls.append(1))
        ids = torch.tensor([[1, 5, 9, 2, 7, 3]])
        model(input_ids=ids, labels=ids).loss.backward()
        handle.remove()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return calls, grads

    hooked, by_layer = build()
    calls_hooked, grads_hooked = run(hooked)
    assert calls_hooked  # the hook drags the backward through layer 0
    cut, _ = build()
    assert cut_input_grads(cut) == "cut: the backward stops at the lowest trainable layer"
    calls_cut, grads_cut = run(cut)
    assert not calls_cut
    assert grads_cut.keys() == grads_hooked.keys() and grads_cut
    for name in grads_cut:
        assert torch.allclose(grads_cut[name], grads_hooked[name], atol=1e-6), name


def test_cut_input_grads_keeps_reentrant_checkpointing():
    import transformers

    from soup_cli.utils.layer_select import cut_input_grads

    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = transformers.LlamaForCausalLM(cfg)
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    assert cut_input_grads(model) == "kept: reentrant gradient checkpointing needs the input grads"


def test_the_probes_refuse_an_empty_probe():
    from soup_cli.utils.layer_select import adapter_params_by_layer, angular_scores, grad_scores

    model = _model()
    by_layer = adapter_params_by_layer(model)
    with pytest.raises(ValueError) as caught:
        grad_scores(model, by_layer, [], "cpu")
    assert str(caught.value) == "training.lora_layers: the probe saw no batch"
    with pytest.raises(ValueError) as caught:
        angular_scores(model, by_layer, [], "cpu")
    assert str(caught.value) == (
        "training.lora_layers: the angular probe saw no tokens for an adapted layer"
    )


def test_a_probe_needs_an_indexable_dataset():
    from soup_cli.utils.layer_select import probe_batches

    with pytest.raises(ValueError) as caught:
        next(probe_batches(iter([{"input_ids": [1]}]), list, rows=4, batch_size=2))
    assert str(caught.value) == (
        "training.lora_layers grad and angular require an indexable training dataset"
    )
    assert list(probe_batches([1, 2, 3, 4, 5], list, rows=3, batch_size=2)) == [[1, 2], [3]]


@pytest.mark.parametrize("method", ["grad", "angular"])
def test_a_scored_method_needs_probe_batches(method):
    from soup_cli.utils.layer_select import LayerSelectPolicy, adapter_params_by_layer, choose

    model = _model()
    with pytest.raises(ValueError) as caught:
        choose(
            LayerSelectPolicy(method, k=2), model, adapter_params_by_layer(model), None,
            "cpu", random.Random(0),
        )
    assert str(caught.value) == f"training.lora_layers.method={method!r} requires probe batches"


def test_non_finite_scores_are_refused(monkeypatch):
    from soup_cli.utils import layer_select

    model = _model()
    by_layer = layer_select.adapter_params_by_layer(model)
    scores = dict.fromkeys(by_layer, 1.0)
    scores[0] = float("nan")
    monkeypatch.setattr(layer_select, "grad_scores", lambda *_args: scores)
    with pytest.raises(ValueError) as caught:
        layer_select.choose(
            layer_select.LayerSelectPolicy("grad", k=2), model, by_layer, _batches(), "cpu",
            random.Random(0),
        )
    assert str(caught.value) == "training.lora_layers: the probe produced non-finite scores"


def test_an_adapter_outside_a_numbered_layer_is_not_a_layer():
    import torch

    from soup_cli.utils.layer_select import adapter_params_by_layer

    model = _model()
    model.register_parameter("lora_head_extra", torch.nn.Parameter(torch.ones(2)))
    assert sorted(adapter_params_by_layer(model)) == list(range(N_LAYERS))


def test_a_model_without_an_input_embedding_keeps_the_input_grads():
    import torch

    from soup_cli.utils.layer_select import cut_input_grads

    assert cut_input_grads(torch.nn.Linear(2, 2)) == "kept: no input embedding"


def test_an_unknown_module_attribute_is_an_attribute_error():
    from soup_cli.utils import layer_select

    with pytest.raises(AttributeError, match="has no attribute 'NoSuchCallback'"):
        layer_select.NoSuchCallback  # noqa: B018


def _saved_lisa(tmp_path):
    from soup_cli.utils.layer_select import RECORD_NAME

    args = SimpleNamespace(device="cpu", output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=0)
    model = _model()
    cb = _callback("lisa", tmp_path, k=2, interval_steps=1, seed=5)
    cb.on_train_begin(args, state, model=model)
    (tmp_path / "checkpoint-1").mkdir()
    state.global_step = 1
    cb.on_step_end(args, state, model=model)
    cb.on_save(args, state, model=model)
    return args, state, tmp_path / "checkpoint-1" / RECORD_NAME


def _resume(tmp_path, args, state):
    resumed = _callback("lisa", tmp_path, k=2, interval_steps=1, seed=5)
    resumed.resume_checkpoint = str(tmp_path / "checkpoint-1")
    with pytest.raises(ValueError) as caught:
        resumed.on_train_begin(args, state, model=_model())
    return str(caught.value)


def _edit(path, change):
    import json

    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_text(json.dumps(record), encoding="utf-8")


def test_a_resume_at_another_step_is_refused(tmp_path):
    args, state, path = _saved_lisa(tmp_path)
    state.global_step = 2
    assert _resume(tmp_path, args, state) == (
        f"training.lora_layers cannot resume from {path}: policy or optimizer step differs"
    )


def test_a_resume_with_tampered_lisa_draws_is_refused(tmp_path):
    args, state, path = _saved_lisa(tmp_path)

    def change(record):
        first = record["history"][0]["layers"]
        record["history"][0]["layers"] = [idx for idx in range(N_LAYERS) if idx not in first][:2]

    _edit(path, change)
    assert _resume(tmp_path, args, state) == (
        f"training.lora_layers cannot resume from {path}: "
        "the saved LISA draws differ from this model or policy"
    )


def test_a_resume_whose_mask_is_not_the_last_draw_is_refused(tmp_path):
    args, state, path = _saved_lisa(tmp_path)

    def change(record):
        last = record["history"][-1]["layers"]
        record["layers"] = [idx for idx in range(N_LAYERS) if idx not in last][:2]

    _edit(path, change)
    assert _resume(tmp_path, args, state) == (
        f"training.lora_layers cannot resume from {path}: "
        "the saved LISA mask differs from the last draw"
    )


def test_a_resume_without_draws_is_refused(tmp_path):
    args, state, path = _saved_lisa(tmp_path)
    _edit(path, lambda record: record.update(history=[]))
    assert _resume(tmp_path, args, state) == (
        f"training.lora_layers cannot resume from {path}: "
        "the saved LISA mask differs from the last draw"
    )


def test_a_resume_without_a_record_names_the_missing_file(tmp_path):
    args, state, path = _saved_lisa(tmp_path)
    path.unlink()
    message = _resume(tmp_path, args, state)
    assert message.startswith(f"training.lora_layers cannot resume from {path}: ")


def test_the_selection_is_reported_on_the_console(tmp_path):
    from io import StringIO

    from rich.console import Console

    out = StringIO()
    cb = _callback("fixed", tmp_path, layers=(0, 5))
    cb.console = Console(file=out, width=200)
    cb.on_train_begin(
        SimpleNamespace(device="cpu", output_dir=str(tmp_path)),
        SimpleNamespace(global_step=0),
        model=_model(),
    )
    assert f"LoRA layers (fixed): training 2 of {N_LAYERS} decoder layers [0, 5]" in out.getvalue()


def test_a_resume_under_another_policy_is_refused(tmp_path):
    args, state, path = _saved_lisa(tmp_path)
    resumed = _callback("lisa", tmp_path, k=2, interval_steps=1, seed=6)
    resumed.resume_checkpoint = str(tmp_path / "checkpoint-1")
    with pytest.raises(ValueError) as caught:
        resumed.on_train_begin(args, state, model=_model())
    assert str(caught.value) == (
        f"training.lora_layers cannot resume from {path}: policy or optimizer step differs"
    )
