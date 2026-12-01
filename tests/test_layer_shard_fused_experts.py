"""Round-trip sharding for fused routed-expert checkpoint tensors."""

from pathlib import Path

import pytest


def test_fused_checkpoint_shards_each_expert(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from soup_cli.utils.expert_shard import ExpertShardReader, aligned_staging
    from soup_cli.utils.layer_shard import expert_paths, shard_checkpoint

    weights = tmp_path / "weights"
    weights.mkdir()
    gate_up = torch.arange(72, dtype=torch.float32).reshape(3, 6, 4)
    down = torch.arange(36, dtype=torch.float32).reshape(3, 4, 3) + 100
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.eye(4),
            "model.layers.0.mlp.experts.gate_up_proj": gate_up,
            "model.layers.0.mlp.experts.down_proj": down,
            "model.norm.weight": torch.ones(4),
        },
        str(weights / "model.safetensors"),
    )

    out = str(tmp_path / "shards")
    index = shard_checkpoint(
        str(weights), out, arch="olmoe", dtype="float32", expert_layout="per_expert"
    )
    assert index.expert_layers == (0,)
    assert index.expert_count == gate_up.shape[0]
    reader = ExpertShardReader(
        expert_paths(out, index)[0],
        count=index.expert_count,
        shapes=index.expert_shapes,
        quant_specs=index.expert_quant_specs,
        dtype=index.dtype,
        direct=False,
    )
    try:
        _owner, staging = aligned_staging(reader.max_span)
        for expert in range(index.expert_count):
            stored = reader.read_host(expert, staging)
            torch.testing.assert_close(stored[f"{expert}.gate_up"], gate_up[expert], rtol=0, atol=0)
            torch.testing.assert_close(stored[f"{expert}.down"], down[expert], rtol=0, atol=0)
    finally:
        reader.close()


def test_fused_source_needs_both_projections() -> None:
    from soup_cli.utils.layer_shard import _FUSED_EXPERT_KEYS, _validate_fused_expert_shapes

    with pytest.raises(ValueError, match="needs gate_up_proj and down_proj"):
        _validate_fused_expert_shapes({_FUSED_EXPERT_KEYS[0]: (3, 6, 4)})


@pytest.mark.parametrize(
    ("gate", "down"),
    [
        ((6, 4), (3, 4, 3)),
        ((3, 6, 4), (4, 3)),
        ((2, 6, 4), (3, 4, 3)),
        ((0, 6, 4), (0, 4, 3)),
        ((3, 7, 4), (3, 4, 3)),
        ((3, 6, 5), (3, 4, 3)),
        ((3, 0, 4), (3, 4, 0)),
    ],
)
def test_fused_source_refuses_incompatible_shapes(gate, down) -> None:
    from soup_cli.utils.layer_shard import _FUSED_EXPERT_KEYS, _validate_fused_expert_shapes

    assert _validate_fused_expert_shapes(dict(zip(_FUSED_EXPERT_KEYS, ((3, 6, 4), (3, 4, 3)))))
    with pytest.raises(ValueError, match="incompatible fused expert source shapes"):
        _validate_fused_expert_shapes(dict(zip(_FUSED_EXPERT_KEYS, (gate, down))))


def test_one_layer_cannot_mix_fused_and_separate_experts(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from soup_cli.utils.layer_shard import _discover_safetensors, estimate_shard_cache_bytes

    experts = "model.layers.0.mlp.experts."
    path = tmp_path / "model.safetensors"
    save_file(
        {
            experts + "gate_up_proj": torch.ones(3, 6, 4),
            experts + "down_proj": torch.ones(3, 4, 3),
            experts + "0.gate_proj.weight": torch.ones(3, 4),
            experts + "0.up_proj.weight": torch.ones(3, 4),
            experts + "0.down_proj.weight": torch.ones(4, 3),
        },
        str(path),
    )
    with pytest.raises(ValueError, match="layer 0 contains both fused and separate expert weights"):
        estimate_shard_cache_bytes(
            _discover_safetensors(str(tmp_path)), dtype="float32", arch="olmoe",
            expert_layout="per_expert",
        )


def test_sharding_refuses_a_layer_with_fused_and_separate_experts(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from soup_cli.utils.layer_shard import shard_checkpoint

    experts = "model.layers.0.mlp.experts."
    weights = tmp_path / "weights"
    weights.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.eye(4),
            experts + "gate_up_proj": torch.ones(3, 6, 4),
            experts + "down_proj": torch.ones(3, 4, 3),
            experts + "0.gate_proj.weight": torch.ones(3, 4),
            experts + "0.up_proj.weight": torch.ones(3, 4),
            experts + "0.down_proj.weight": torch.ones(4, 3),
            "model.norm.weight": torch.ones(4),
        },
        str(weights / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="layer 0 contains both fused and separate expert weights"):
        shard_checkpoint(
            str(weights), str(tmp_path / "shards"), arch="olmoe", dtype="float32",
            expert_layout="per_expert",
        )
