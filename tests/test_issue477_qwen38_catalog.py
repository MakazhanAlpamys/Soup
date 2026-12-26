"""Regression coverage for Qwen3.8-27B text recipes (#477, #275)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.config.loader import load_config_from_string
from soup_cli.recipes.catalog import RECIPES, get_recipe, search_recipes

from .conftest import strip_ansi

runner = CliRunner()
BASE = "Qwen/Qwen3.8-27B"
DPO_RECIPE = "qwen3.8-27b-dpo"
GRPO_RECIPE = "qwen3.8-27b-grpo"


def test_qwen38_27b_recipe_has_expected_text_sft_shape() -> None:
    recipe = get_recipe("qwen3.8-27b-sft")

    assert recipe is not None
    assert recipe.model == BASE
    assert recipe.task == "sft"
    assert recipe.size == "27B"
    assert {"qwen", "qwen3.8", "sft", "text"}.issubset(recipe.tags)

    config = load_config_from_string(recipe.yaml_str)
    assert config.base == recipe.model
    assert config.task == "sft"
    assert config.modality == "text"
    assert config.data.max_length == 4096
    assert config.training.quantization == "4bit"
    assert config.training.lora.r == 16
    assert config.training.lora.alpha == 32
    assert config.training.lora.target_modules == "auto"


def test_qwen38_27b_recipe_is_searchable() -> None:
    matches = search_recipes(query="qwen3.8")
    assert get_recipe("qwen3.8-27b-sft") in matches


@pytest.mark.parametrize(
    ("name", "task", "tags"),
    [
        (DPO_RECIPE, "dpo", {"alignment", "preference"}),
        (GRPO_RECIPE, "grpo", {"reasoning", "thinking"}),
    ],
)
def test_qwen38_27b_variant_metadata(name: str, task: str, tags: set[str]) -> None:
    recipe = get_recipe(name)
    assert recipe is not None
    assert recipe.model == BASE
    assert recipe.task == task
    assert recipe.size == "27B"
    expected_tags = {"qwen", "qwen3.8", task, "text"} | tags
    assert expected_tags <= set(recipe.tags)
    assert recipe in search_recipes(query="qwen3.8", task=task, size="27b")


@pytest.mark.parametrize(("name", "task"), [(DPO_RECIPE, "dpo"), (GRPO_RECIPE, "grpo")])
def test_qwen38_27b_variant_inherits_qwen35_27b_settings(name: str, task: str) -> None:
    config = load_config_from_string(RECIPES[name].yaml_str)
    donor = load_config_from_string(RECIPES[f"qwen3.5-27b-{task}"].yaml_str)

    assert config.base == BASE
    assert config.model_dump(exclude={"base"}) == donor.model_dump(exclude={"base"})


@pytest.mark.parametrize(
    ("name", "task"),
    [("qwen3.8-27b-sft", "sft"), (DPO_RECIPE, "dpo"), (GRPO_RECIPE, "grpo")],
)
def test_qwen38_27b_recipe_show_and_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    task: str,
) -> None:
    show_result = runner.invoke(app, ["recipes", "show", name])
    assert show_result.exit_code == 0
    assert BASE in show_result.output
    # #633: "modality: text" spans three Pygments tokens, so escapes land
    # inside it whenever colour is enabled. The model id above is one token and
    # survives raw, which is why only this line broke.
    assert "modality: text" in strip_ansi(show_result.output)

    monkeypatch.chdir(tmp_path)
    use_result = runner.invoke(
        app,
        ["recipes", "use", name, "--yes"],
    )
    assert use_result.exit_code == 0
    content = (tmp_path / "soup.yaml").read_text(encoding="utf-8")
    config = load_config_from_string(content)
    assert config.base == BASE
    assert config.task == task
    assert config.modality == "text"
    assert content == RECIPES[name].yaml_str
