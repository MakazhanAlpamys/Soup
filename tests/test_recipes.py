"""Tests for soup recipes — ready-made configs for popular models."""

import shlex
from pathlib import Path

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from tests.conftest import strip_ansi

runner = CliRunner()


# ---------------------------------------------------------------------------
# Recipe catalog tests
# ---------------------------------------------------------------------------

class TestRecipeCatalog:
    """Tests for recipe catalog and search."""

    def test_list_recipes(self):
        """list_recipes returns all recipes."""
        from soup_cli.recipes.catalog import RECIPES, list_recipes

        recipes = list_recipes()
        assert len(recipes) > 0
        assert len(recipes) == len(RECIPES)

    def test_get_recipe_exists(self):
        """get_recipe returns a known recipe."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("llama3.1-8b-sft")
        assert recipe is not None
        assert recipe.model == "meta-llama/Llama-3.1-8B-Instruct"
        assert recipe.task == "sft"

    def test_get_recipe_not_exists(self):
        """get_recipe returns None for unknown recipe."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("nonexistent-recipe")
        assert recipe is None

    def test_search_by_task(self):
        """search_recipes filters by task."""
        from soup_cli.recipes.catalog import search_recipes

        results = search_recipes(task="grpo")
        assert len(results) > 0
        assert all(r.task == "grpo" for r in results)

    def test_search_by_keyword(self):
        """search_recipes matches by keyword."""
        from soup_cli.recipes.catalog import search_recipes

        results = search_recipes(query="reasoning")
        assert len(results) > 0

    def test_search_by_size(self):
        """search_recipes filters by matching size token against declared size (#1161, #2930)."""
        from soup_cli.recipes.catalog import search_recipes

        results = search_recipes(size="7b")
        assert len(results) > 0
        for recipe in results:
            assert recipe.size.lower() == "7b"

    def test_search_no_results(self):
        """search_recipes returns empty list for no matches."""
        from soup_cli.recipes.catalog import search_recipes

        results = search_recipes(query="zzzznonexistent")
        assert results == []

    def test_all_recipes_valid_yaml(self):
        """Each recipe loads or refuses with its documented unavailability reason."""
        from soup_cli.recipes.catalog import RECIPES
        from tests.recipe_contracts import load_catalog_config

        for name, recipe in RECIPES.items():
            try:
                config = load_catalog_config(recipe)
                if config is None:
                    continue
                assert config.base is not None, f"Recipe {name} has no base model"
            except Exception as exc:
                pytest.fail(f"Recipe '{name}' is invalid: {exc}")

    def test_recipe_has_required_fields(self):
        """All recipes have model, task, size, tags, yaml_str."""
        from soup_cli.recipes.catalog import RECIPES

        for name, recipe in RECIPES.items():
            assert recipe.model, f"Recipe {name} missing model"
            assert recipe.task, f"Recipe {name} missing task"
            assert recipe.size, f"Recipe {name} missing size"
            assert recipe.yaml_str, f"Recipe {name} missing yaml_str"

    def test_recipe_tasks_match_yaml(self):
        """Recipe.task matches the task in the YAML content."""
        import yaml

        from soup_cli.recipes.catalog import RECIPES

        for name, recipe in RECIPES.items():
            parsed = yaml.safe_load(recipe.yaml_str)
            yaml_task = parsed.get("task", "sft")
            assert recipe.task == yaml_task, (
                f"Recipe '{name}' task mismatch: meta={recipe.task}, yaml={yaml_task}"
            )

    def test_recipe_data_formats_suit_preference_tasks(self):
        """The catalog must not offer vision row formats to preference trainers."""
        import yaml

        from soup_cli.recipes.catalog import RECIPES

        preference_tasks = {
            "dpo", "ipo", "simpo", "orpo", "bco", "preference", "kto", "reward_model",
        }
        vision_preference_formats = {"llava", "sharegpt4v", "video", "multimodal"}
        for name, recipe in RECIPES.items():
            parsed = yaml.safe_load(recipe.yaml_str)
            data_format = parsed.get("data", {}).get("format", "auto")
            assert not (
                recipe.task in preference_tasks and data_format in vision_preference_formats
            ), f"Recipe {name} pairs preference task {recipe.task} with {data_format}"

    def test_recipe_models_match_yaml_base(self):
        """Recipe.model matches the base model in the YAML content."""
        import yaml

        from soup_cli.recipes.catalog import RECIPES

        for name, recipe in RECIPES.items():
            parsed = yaml.safe_load(recipe.yaml_str)
            yaml_base = parsed.get("base")
            assert recipe.model == yaml_base, (
                f"Recipe '{name}' model mismatch: "
                f"meta={recipe.model}, yaml={yaml_base}"
            )

# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------

class TestRecipesCLI:
    """CLI tests for soup recipes command."""

    def test_list_command(self):
        """soup recipes list shows all recipes."""
        result = runner.invoke(app, ["recipes", "list"])
        assert result.exit_code == 0
        assert "llama3.1-8b-sft" in result.output

    def test_list_default(self):
        """soup recipes (no subcommand) shows help (exit 0 or 2 depending on Typer version)."""
        result = runner.invoke(app, ["recipes"])
        assert result.exit_code in (0, 2)

    def test_show_recipe(self):
        """soup recipes show <name> prints YAML."""
        result = runner.invoke(app, ["recipes", "show", "llama3.1-8b-sft"])
        assert result.exit_code == 0
        assert "meta-llama" in result.output

    def test_show_unknown_recipe(self):
        """soup recipes show <unknown> shows error."""
        result = runner.invoke(app, ["recipes", "show", "nonexistent"])
        assert result.exit_code != 0

    def test_use_recipe(self, tmp_path, monkeypatch):
        """soup recipes use <name> writes soup.yaml."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, [
            "recipes", "use", "llama3.1-8b-sft",
            "--yes",
        ])
        assert result.exit_code == 0
        out_path = tmp_path / "soup.yaml"
        assert out_path.exists()
        content = out_path.read_text(encoding="utf-8")
        assert "meta-llama/Llama-3.1-8B-Instruct" in content
        assert "Next: soup train --config soup.yaml" in strip_ansi(result.output).splitlines()

    def test_use_custom_output(self, tmp_path, monkeypatch):
        """soup recipes use <name> -o custom.yaml writes to custom path."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, [
            "recipes", "use", "qwen2.5-7b-sft",
            "-o", "my_config.yaml",
            "--yes",
        ])
        assert result.exit_code == 0
        assert (tmp_path / "my_config.yaml").exists()

    def test_use_hint_keeps_output_as_one_argument(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        output = Path("run configs") / "config [green]&.yaml"
        output.parent.mkdir()
        result = runner.invoke(app, [
            "recipes", "use", "qwen2.5-7b-sft", "-o", str(output), "--yes",
        ])
        assert result.exit_code == 0
        assert output.is_file()
        lines = strip_ansi(result.output).splitlines()
        hint = next(line.removeprefix("Next: ") for line in lines if line.startswith("Next: "))
        assert hint == 'soup train --config "run configs/config [green]&.yaml"'
        assert shlex.split(hint) == ["soup", "train", "--config", output.as_posix()]

    def test_use_hint_describes_shell_specific_output(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        output = Path("config %done%.yaml")
        result = runner.invoke(app, [
            "recipes", "use", "qwen2.5-7b-sft", "-o", str(output), "--yes",
        ])
        assert result.exit_code == 0
        assert output.is_file()
        lines = strip_ansi(result.output).splitlines()
        assert "✓ Recipe qwen2.5-7b-sft written to config %done%.yaml" in lines
        assert "Next: pass the path above as --config to soup train. Quote it for your shell." in (
            lines
        )
        assert not any(line.startswith("Next: soup train --config") for line in lines)

    def test_use_overwrite_confirmation(self, tmp_path, monkeypatch):
        """Existing file asks for confirmation."""
        monkeypatch.chdir(tmp_path)
        out_file = tmp_path / "soup.yaml"
        out_file.write_text("existing content", encoding="utf-8")
        # Deny confirmation
        runner.invoke(app, [
            "recipes", "use", "llama3.1-8b-sft",
        ], input="n\n")
        assert out_file.read_text(encoding="utf-8") == "existing content"

    def test_search_command(self):
        """soup recipes search <query> shows results."""
        result = runner.invoke(app, ["recipes", "search", "reasoning"])
        assert result.exit_code == 0

    def test_search_by_task_flag(self):
        """soup recipes search --task grpo shows GRPO recipes."""
        result = runner.invoke(app, ["recipes", "search", "--task", "grpo"])
        assert result.exit_code == 0
        assert "grpo" in result.output.lower()

    def test_search_by_size_flag(self):
        """soup recipes search --size 7b shows 7B recipes."""
        result = runner.invoke(app, ["recipes", "search", "--size", "7b"])
        assert result.exit_code == 0

    def test_use_output_path_traversal(self, tmp_path, monkeypatch):
        """Output path traversal is blocked."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, [
            "recipes", "use", "llama3.1-8b-sft",
            "-o", "../../../tmp/evil.yaml",
            "--yes",
        ])
        assert result.exit_code != 0

    def test_use_unknown_recipe(self, tmp_path, monkeypatch):
        """soup recipes use <unknown> shows error."""
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, [
            "recipes", "use", "nonexistent-recipe",
            "--yes",
        ])
        assert result.exit_code != 0

    def test_help(self):
        """soup recipes --help shows usage."""
        result = runner.invoke(app, ["recipes", "--help"])
        assert result.exit_code == 0
        assert "recipes" in result.output.lower()


class TestIssue278Qwen35PretrainRecipe:
    """Regression coverage for the qwen3.5-4b-pretrain recipe."""

    def test_recipe_loads_with_expected_pretrain_shape(self) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("qwen3.5-4b-pretrain")
        assert recipe is not None
        assert recipe.model == "Qwen/Qwen3.5-4B-Base"
        assert recipe.task == "pretrain"

        config = load_config_from_string(recipe.yaml_str)
        assert config.base == recipe.model
        assert config.task == "pretrain"
        assert config.data.format == "plaintext"
        assert config.training.epochs == 1

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", "qwen3.5-4b-pretrain"])
        assert show_result.exit_code == 0
        assert "Qwen/Qwen3.5-4B-Base" in show_result.output

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(
            app,
            ["recipes", "use", "qwen3.5-4b-pretrain", "--yes"],
        )
        assert use_result.exit_code == 0
        assert "Qwen/Qwen3.5-4B-Base" in (tmp_path / "soup.yaml").read_text(
            encoding="utf-8"
        )


class TestIssue279DeepSeekV4FlashGrpoRecipe:
    """Regression coverage for the deepseek-v4-flash-grpo recipe."""

    def test_recipe_loads_with_expected_grpo_moe_shape(self) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("deepseek-v4-flash-grpo")
        assert recipe is not None
        assert recipe.model == "deepseek-ai/DeepSeek-V4-Flash"
        assert recipe.task == "grpo"

        config = load_config_from_string(recipe.yaml_str)
        assert config.base == "deepseek-ai/DeepSeek-V4-Flash"
        assert config.task == "grpo"
        assert config.training.grpo_beta == 0.1
        assert config.training.num_generations == 4
        assert config.training.reward_fn == "accuracy"
        assert config.training.moe_lora is True
        assert config.training.gradient_checkpointing is True

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", "deepseek-v4-flash-grpo"])
        assert show_result.exit_code == 0
        assert "deepseek-ai/DeepSeek-V4-Flash" in show_result.output

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(
            app,
            ["recipes", "use", "deepseek-v4-flash-grpo", "--yes"],
        )
        assert use_result.exit_code == 0
        assert "deepseek-ai/DeepSeek-V4-Flash" in (tmp_path / "soup.yaml").read_text(
            encoding="utf-8"
        )


class TestIssue277Qwen35GrpoRecipe:
    """Regression coverage for the qwen3.5-9b-grpo recipe."""

    def test_recipe_loads_with_expected_grpo_shape(self) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("qwen3.5-9b-grpo")
        assert recipe is not None
        assert recipe.model == "Qwen/Qwen3.5-9B"
        assert recipe.task == "grpo"

        config = load_config_from_string(recipe.yaml_str)
        assert config.base == "Qwen/Qwen3.5-9B"
        assert config.task == "grpo"
        assert config.training.grpo_beta == 0.1
        assert config.training.num_generations == 4
        assert config.training.reward_fn == "accuracy"
        assert config.training.quantization == "4bit"
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.data.train == "./data/reasoning_train.jsonl"
        assert config.data.max_length == 4096

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", "qwen3.5-9b-grpo"])
        assert show_result.exit_code == 0
        assert "Qwen/Qwen3.5-9B" in show_result.output

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(
            app,
            ["recipes", "use", "qwen3.5-9b-grpo", "--yes"],
        )
        assert use_result.exit_code == 0
        assert "Qwen/Qwen3.5-9B" in (tmp_path / "soup.yaml").read_text(
            encoding="utf-8"
        )


class TestQwen35SmallGrpoRecipes:
    """Regression coverage for qwen3.5-0.8b-grpo / qwen3.5-2b-grpo (#848, #275).

    The 0.8B and 2B siblings shipped SFT only; small enough that a contributor
    might actually run them, unlike most #275 rows. Same two-surface
    discipline as ``TestDeepSeekV4FlashDpoRecipe``: the model id is pinned on
    ``RecipeMeta.model`` and on the YAML ``base:`` in two separate tests, so a
    mutation to either alone names the surface it broke. LR follows the GRPO
    precedent (1e-5, the majority across existing GRPO recipes) rather than
    the SFT siblings' 2e-4/3e-4; LoRA r=16/alpha=32 and max_length: 4096
    follow the GRPO template (``qwen3.5-9b-grpo``), not the SFT siblings'
    r=8/alpha=16/2048 — reasoning completions run long.
    """

    RECIPES = {
        "qwen3.5-0.8b-grpo": "Qwen/Qwen3.5-0.8B",
        "qwen3.5-2b-grpo": "Qwen/Qwen3.5-2B",
    }

    @pytest.mark.parametrize("name,model", list(RECIPES.items()))
    def test_recipe_meta_pins_the_model_id(self, name: str, model: str) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(name)
        assert recipe is not None, f"{name} is missing from the catalog"
        assert recipe.model == model
        assert recipe.task == "grpo"

    @pytest.mark.parametrize("name,model", list(RECIPES.items()))
    def test_yaml_base_pins_the_model_id(self, name: str, model: str) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(name)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == model
        assert parsed["task"] == "grpo"

    @pytest.mark.parametrize("name,model", list(RECIPES.items()))
    def test_recipe_loads_with_expected_grpo_shape(self, name: str, model: str) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(name)
        assert recipe is not None

        config = load_config_from_string(recipe.yaml_str)
        assert config.base == model
        assert config.task == "grpo"
        assert config.training.grpo_beta == 0.1
        assert config.training.num_generations == 4
        assert config.training.reward_fn == "accuracy"
        assert config.training.quantization == "4bit"
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.training.gradient_accumulation_steps == 8
        assert config.data.train == "./data/reasoning_train.jsonl"
        assert config.data.max_length == 4096

    @pytest.mark.parametrize("name,model", list(RECIPES.items()))
    def test_show_and_use_recipe(
        self,
        name: str,
        model: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", name])
        assert show_result.exit_code == 0
        assert model in show_result.output

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", name, "--yes"])
        assert use_result.exit_code == 0
        assert model in (tmp_path / "soup.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize(("name", "model"), [
    ("glm-5-dpo", "zai-org/GLM-5"),
    ("glm-5.1-dpo", "zai-org/GLM-5.1"),
])
class TestGlmDpoRecipes:
    def test_recipe_loads_with_expected_dpo_moe_shape(
        self, name: str, model: str,
    ) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(name)
        assert recipe is not None
        assert recipe.model == model
        assert recipe.task == "dpo"

        config = load_config_from_string(recipe.yaml_str)
        assert config.base == model
        assert config.task == "dpo"
        assert config.data.format == "dpo"
        assert config.training.dpo_beta == 0.1
        assert config.training.batch_size == 1
        assert config.training.gradient_accumulation_steps == 16
        assert config.training.lora.r == 32
        assert config.training.lora.alpha == 64
        assert config.training.lora.dropout == 0.0
        assert config.training.moe_lora is True
        assert config.training.gradient_checkpointing is True

    def test_show_and_use_recipe(
        self,
        name: str,
        model: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from soup_cli.config.loader import load_config

        monkeypatch.chdir(tmp_path)
        shown = runner.invoke(app, ["recipes", "show", name])
        assert shown.exit_code == 0, shown.output
        assert model in strip_ansi(shown.output).split()

        used = runner.invoke(app, ["recipes", "use", name, "--yes"])
        assert used.exit_code == 0, used.output
        config = load_config(tmp_path / "soup.yaml")
        assert config.base == model
        assert config.task == "dpo"


def test_glm5_dpo_inherits_glm51_settings_without_explicit_aux_loss() -> None:
    import yaml

    from soup_cli.config.loader import load_config_from_string
    from soup_cli.recipes.catalog import RECIPES

    recipe = RECIPES["glm-5-dpo"]
    assert recipe.size == "744B"
    original = recipe.yaml_str
    config = load_config_from_string(original)
    reference = load_config_from_string(RECIPES["glm-5.1-dpo"].yaml_str)
    assert config.data == reference.data
    assert config.training == reference.training
    assert "moe_aux_loss_coeff" not in yaml.safe_load(original)["training"]


class TestGlm51GrpoRecipe:
    """Regression coverage for the glm-5.1-grpo recipe (#275).

    GLM-5.1 shipped SFT (v0.71.24) and DPO (#280) but no reasoning variant.
    The model id is pinned on two independent surfaces — ``RecipeMeta.model``
    and the YAML ``base:`` — in two separate tests, so a mutation to either
    one alone names the surface it broke, and an edit that repairs one while
    forgetting the other cannot go green.
    """

    RECIPE = "glm-5.1-grpo"
    MODEL = "zai-org/GLM-5.1"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "grpo"

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``.

        Deliberately does not read ``RecipeMeta.model`` — otherwise the two
        surfaces would be one assertion wearing two hats.
        """
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "grpo"

    def test_recipe_loads_with_expected_grpo_moe_shape(self) -> None:
        """The loaded config, not the source text — behaviour is what ships."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "grpo"
        # Fields whose recipe value differs from its schema default: these are
        # the ones a stripped line actually changes.
        assert config.data.max_length == 8192
        assert config.training.lr == 1e-5
        assert config.training.batch_size == 1
        assert config.training.gradient_accumulation_steps == 16
        assert config.training.lora.r == 32
        assert config.training.lora.alpha == 64
        assert config.training.moe_lora is True
        assert config.training.gradient_checkpointing is True
        # Fields that match their schema default. Pinned as recipe intent, and
        # reported as equivalent mutations in the PR body rather than counted
        # as kills they are not.
        assert config.training.grpo_beta == 0.1
        assert config.training.num_generations == 4
        assert config.training.reward_fn == "accuracy"
        assert config.training.moe_aux_loss_coeff == 0.01

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The CLI path a user actually takes, run rather than asserted about."""
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        written = (tmp_path / "soup.yaml").read_text(encoding="utf-8")
        assert self.MODEL in written
        assert "task: grpo" in written

    def test_glm51_task_variants_are_three_distinct_entries(self) -> None:
        """The unregister direction: deleting a recipe is not the only way to break this.

        All three GLM-5.1 variants must remain present, share one base, and
        carry three different tasks — so silently repointing this recipe at a
        sibling's task fails here rather than passing as "a recipe exists".
        """
        from soup_cli.recipes.catalog import RECIPES

        variants = {"glm-5.1-sft": "sft", "glm-5.1-dpo": "dpo", self.RECIPE: "grpo"}
        for name, task in variants.items():
            assert name in RECIPES, f"{name} is missing from the catalog"
            assert RECIPES[name].model == self.MODEL
            assert RECIPES[name].task == task
        assert len({RECIPES[n].task for n in variants}) == 3

    def test_shares_base_and_size_with_its_glm51_siblings(self) -> None:
        """``RecipeMeta.size`` was uncovered: mutating 754B -> 30B survived the
        whole suite until this test existed.

        Tying the three variants together is stronger than a bare literal — a
        lone edit to one variant's size fails here, while a genuine correction
        applied consistently to all three does not.
        """
        from soup_cli.recipes.catalog import get_recipe

        grpo = get_recipe(self.RECIPE)
        sft = get_recipe("glm-5.1-sft")
        dpo = get_recipe("glm-5.1-dpo")
        assert grpo is not None and sft is not None and dpo is not None

        assert grpo.size == sft.size == dpo.size == "754B"
        assert grpo.model == sft.model == dpo.model == self.MODEL


class TestGlm5GrpoRecipe:
    RECIPE = "glm-5-grpo"
    MODEL = "zai-org/GLM-5"

    def test_metadata_names_original_glm5(self) -> None:
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        assert (recipe.model, recipe.task, recipe.size) == (self.MODEL, "grpo", "744B")

    def test_cli_writes_original_glm5_with_inherited_grpo_settings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        monkeypatch.chdir(tmp_path)
        shown = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert shown.exit_code == 0, shown.output
        lines = [line.strip("│| ") for line in strip_ansi(shown.output).splitlines()]
        assert f"base: {self.MODEL}" in lines

        used = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert used.exit_code == 0, used.output
        actual = load_config_from_string((tmp_path / "soup.yaml").read_text(encoding="utf-8"))
        assert actual.base == self.MODEL
        assert actual.task == "grpo"

        reference = get_recipe("glm-5.1-grpo")
        assert reference is not None
        inherited = load_config_from_string(reference.yaml_str)
        assert actual.model_dump(exclude={"base"}) == inherited.model_dump(exclude={"base"})


class TestDeepSeekV4FlashDpoRecipe:
    """Regression coverage for the deepseek-v4-flash-dpo recipe (#275).

    DeepSeek-V4-Flash shipped SFT (v0.71.24) and GRPO (#279) but no preference
    variant. Same two-surface discipline as the GLM-5.1 GRPO recipe above: the
    model id is pinned on ``RecipeMeta.model`` and on the YAML ``base:`` in two
    separate tests, so a mutation to either alone names the surface it broke.
    """

    RECIPE = "deepseek-v4-flash-dpo"
    MODEL = "deepseek-ai/DeepSeek-V4-Flash"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "dpo"

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "dpo"

    def test_recipe_loads_with_expected_dpo_moe_shape(self) -> None:
        """The loaded config, not the source text."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "dpo"
        # Fields whose recipe value differs from its schema default.
        assert config.data.format == "dpo"
        assert config.data.max_length == 4096
        # Every DPO recipe in the catalog uses 5e-6; this one is not an outlier.
        assert config.training.lr == 5e-6
        assert config.training.gradient_accumulation_steps == 8
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.training.moe_lora is True
        # Fields equal to their schema default: recipe intent, reported as
        # equivalent mutations in the PR body rather than counted as kills.
        assert config.training.dpo_beta == 0.1
        assert config.training.epochs == 3
        assert config.training.batch_size == "auto"
        assert config.training.moe_aux_loss_coeff == 0.01

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The CLI path a user actually takes, run rather than asserted about."""
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        written = (tmp_path / "soup.yaml").read_text(encoding="utf-8")
        assert self.MODEL in written
        assert "task: dpo" in written

    def test_v4_flash_task_variants_are_three_distinct_entries(self) -> None:
        """The unregister direction, and the shared ``size`` the family declares."""
        from soup_cli.recipes.catalog import RECIPES

        variants = {
            "deepseek-v4-flash-sft": "sft",
            "deepseek-v4-flash-grpo": "grpo",
            self.RECIPE: "dpo",
        }
        for name, task in variants.items():
            assert name in RECIPES, f"{name} is missing from the catalog"
            assert RECIPES[name].model == self.MODEL
            assert RECIPES[name].task == task
        assert len({RECIPES[n].task for n in variants}) == 3
        # ``RecipeMeta.size`` is otherwise uncovered -- see the GLM-5.1 note.
        assert len({RECIPES[n].size for n in variants}) == 1


class TestDeepSeekV4ProDpoRecipe:
    """Regression coverage for the deepseek-v4-pro-dpo recipe (#850).

    DeepSeek-V4-Pro shipped SFT (v0.71.24) but no preference variant. The
    model id is pinned on ``RecipeMeta.model`` and on the YAML ``base:`` in
    two separate tests to prevent silent regressions or typos between Pro and Flash.
    """

    RECIPE = "deepseek-v4-pro-dpo"
    MODEL = "deepseek-ai/DeepSeek-V4-Pro"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "dpo"

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "dpo"

    def test_recipe_loads_with_expected_dpo_moe_shape(self) -> None:
        """The loaded config, not the source text."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "dpo"
        assert config.data.format == "dpo"
        assert config.data.max_length == 4096
        assert config.training.lr == 5e-6
        assert config.training.batch_size == 1
        assert config.training.gradient_accumulation_steps == 32
        assert config.training.lora.r == 32
        assert config.training.lora.alpha == 64
        assert config.training.lora.dropout == 0.0
        assert config.training.moe_lora is True
        assert config.training.gradient_checkpointing is True
        # Schema default survivors
        assert config.training.dpo_beta == 0.1
        assert config.training.epochs == 1
        assert config.training.moe_aux_loss_coeff == 0.01

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The CLI path a user actually takes, run rather than asserted about."""
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        written = (tmp_path / "soup.yaml").read_text(encoding="utf-8")
        assert self.MODEL in written
        assert "task: dpo" in written

    def test_v4_pro_task_variants_are_three_distinct_entries(self) -> None:
        """The unregister direction, and the shared ``size`` the family declares."""
        from soup_cli.recipes.catalog import RECIPES

        variants = {
            "deepseek-v4-pro-sft": "sft",
            self.RECIPE: "dpo",
            "deepseek-v4-pro-grpo": "grpo",
        }
        for name, task in variants.items():
            assert name in RECIPES, f"{name} is missing from the catalog"
            assert RECIPES[name].model == self.MODEL
            assert RECIPES[name].task == task
        assert len({RECIPES[n].task for n in variants}) == 3
        assert len({RECIPES[n].size for n in variants}) == 1


class TestDeepSeekV4ProGrpoRecipe:
    """Regression coverage for the deepseek-v4-pro-grpo recipe (#850).

    DeepSeek-V4-Pro shipped SFT (v0.71.24) but no reasoning variant. The
    model id is pinned on ``RecipeMeta.model`` and on the YAML ``base:`` in
    two separate tests.
    """

    RECIPE = "deepseek-v4-pro-grpo"
    MODEL = "deepseek-ai/DeepSeek-V4-Pro"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "grpo"

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "grpo"

    def test_recipe_loads_with_expected_grpo_moe_shape(self) -> None:
        """The loaded config, not the source text."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "grpo"
        assert config.data.max_length == 8192
        assert config.training.lr == 1e-5
        assert config.training.batch_size == 1
        assert config.training.gradient_accumulation_steps == 16
        assert config.training.lora.r == 32
        assert config.training.lora.alpha == 64
        assert config.training.lora.dropout == 0.0
        assert config.training.moe_lora is True
        assert config.training.gradient_checkpointing is True
        # Schema default survivors
        assert config.training.grpo_beta == 0.1
        assert config.training.epochs == 3
        assert config.training.num_generations == 4
        assert config.training.reward_fn == "accuracy"
        assert config.training.moe_aux_loss_coeff == 0.01

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The CLI path a user actually takes, run rather than asserted about."""
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        written = (tmp_path / "soup.yaml").read_text(encoding="utf-8")
        assert self.MODEL in written
        assert "task: grpo" in written


class TestIssue271SmolLM3Recipe:
    """Regression coverage for the smollm3-3b-sft recipe (#271)."""

    def test_recipe_loads_with_exact_model_id(self) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("smollm3-3b-sft")
        assert recipe is not None
        # The exact model identity is load-bearing — a wrong id must fail here.
        assert recipe.model == "HuggingFaceTB/SmolLM3-3B"
        assert recipe.task == "sft"

        config = load_config_from_string(recipe.yaml_str)
        assert config.base == "HuggingFaceTB/SmolLM3-3B"
        assert config.task == "sft"
        assert config.training.lora.r == 8
        assert config.training.quantization == "8bit"

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", "smollm3-3b-sft"])
        assert show_result.exit_code == 0
        assert "HuggingFaceTB/SmolLM3-3B" in show_result.output

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", "smollm3-3b-sft", "--yes"])
        assert use_result.exit_code == 0
        assert "HuggingFaceTB/SmolLM3-3B" in (tmp_path / "soup.yaml").read_text(
            encoding="utf-8"
        )


class TestIssue276Qwen35A3bDpoRecipe:
    """Regression coverage for the qwen3.5-35b-a3b-dpo recipe (#276)."""

    def test_recipe_loads_with_expected_dpo_moe_shape(self) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("qwen3.5-35b-a3b-dpo")
        assert recipe is not None
        # The exact model identity is load-bearing - a wrong id must fail here.
        assert recipe.model == "Qwen/Qwen3.5-35B-A3B"
        assert recipe.task == "dpo"

        config = load_config_from_string(recipe.yaml_str)
        assert config.base == "Qwen/Qwen3.5-35B-A3B"
        assert config.task == "dpo"
        # The DPO half, taken from the qwen2.5-7b-dpo shape.
        assert config.data.format == "dpo"
        assert config.training.dpo_beta == 0.1
        assert config.training.lr == 5e-6
        # The MoE half, taken from the qwen3.5-35b-a3b-sft sibling.
        assert config.training.moe_lora is True
        assert config.training.moe_aux_loss_coeff == 0.01
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.training.quantization == "4bit"
        assert config.training.gradient_accumulation_steps == 8

    def test_shares_the_base_model_with_its_sft_sibling(self) -> None:
        """#276 is the DPO variant of an existing recipe, not a new model."""
        from soup_cli.recipes.catalog import get_recipe

        dpo = get_recipe("qwen3.5-35b-a3b-dpo")
        sft = get_recipe("qwen3.5-35b-a3b-sft")
        assert dpo is not None and sft is not None
        assert dpo.model == sft.model
        assert dpo.size == sft.size
        assert dpo.task != sft.task

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", "qwen3.5-35b-a3b-dpo"])
        assert show_result.exit_code == 0
        assert "Qwen/Qwen3.5-35B-A3B" in show_result.output

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(
            app,
            ["recipes", "use", "qwen3.5-35b-a3b-dpo", "--yes"],
        )
        assert use_result.exit_code == 0
        assert "Qwen/Qwen3.5-35B-A3B" in (tmp_path / "soup.yaml").read_text(
            encoding="utf-8"
        )


class TestIssue847Qwen35A3bGrpoRecipe:
    """Regression coverage for the qwen3.5-35b-a3b-grpo recipe (#847)."""

    RECIPE = "qwen3.5-35b-a3b-grpo"
    MODEL = "Qwen/Qwen3.5-35B-A3B"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: pin the model identity in ``RecipeMeta``."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "grpo"

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: pin the independently parsed YAML ``base``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "grpo"

    def test_recipe_loads_with_expected_grpo_moe_shape(self) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "grpo"
        assert config.modality == "text"
        assert config.data.format == "auto"
        assert config.data.max_length == 4096
        assert config.training.lr == 1e-5
        assert config.training.batch_size == 1
        assert config.training.gradient_accumulation_steps == 16
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.training.quantization == "4bit"
        assert config.training.moe_lora is True
        assert config.training.gradient_checkpointing is True

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        written = (tmp_path / "soup.yaml").read_text(encoding="utf-8")
        assert self.MODEL in written
        assert "task: grpo" in written

    def test_qwen35_a3b_task_variants_are_complete(self) -> None:
        from soup_cli.recipes.catalog import RECIPES

        variants = {
            "qwen3.5-35b-a3b-sft": "sft",
            "qwen3.5-35b-a3b-dpo": "dpo",
            self.RECIPE: "grpo",
        }
        for name, task in variants.items():
            assert name in RECIPES, f"{name} is missing from the catalog"
            assert RECIPES[name].model == self.MODEL
            assert RECIPES[name].task == task
            assert RECIPES[name].size == "35B"


class TestIssue281KimiK26GrpoRecipe:
    """Regression coverage for the kimi-k2.6-grpo recipe (#281)."""

    def test_recipe_loads_with_exact_model_id(self) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("kimi-k2.6-grpo")
        assert recipe is not None
        # The exact model identity is load-bearing — a wrong id must fail here.
        assert recipe.model == "moonshotai/Kimi-K2.6"
        assert recipe.task == "grpo"
        assert "Modified MIT" in recipe.description

        config = load_config_from_string(recipe.yaml_str)
        assert config.base == "moonshotai/Kimi-K2.6"
        assert config.task == "grpo"
        # The GRPO + MoE giant shape the issue pins (#281).
        assert config.training.grpo_beta == 0.1
        assert config.training.num_generations == 4
        assert config.training.reward_fn == "accuracy"
        assert config.training.moe_lora is True
        assert config.training.gradient_checkpointing is True
        assert config.training.batch_size == 1
        assert config.training.quantization == "4bit"

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", "kimi-k2.6-grpo"])
        assert show_result.exit_code == 0
        assert "moonshotai/Kimi-K2.6" in show_result.output

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", "kimi-k2.6-grpo", "--yes"])
        assert use_result.exit_code == 0
        assert "moonshotai/Kimi-K2.6" in (tmp_path / "soup.yaml").read_text(
            encoding="utf-8"
        )


class TestKimiK26DpoRecipe:
    """Coverage for the kimi-k2.6-dpo recipe (#275 task-variant).

    Kimi-K2.6 shipped SFT (v0.71.24) and GRPO (#281 / #614); this completes the trio
    with the direct preference optimization (DPO) shape. The model id is pinned
    on two independent surfaces — ``RecipeMeta.model`` and the YAML ``base:`` —
    in two separate tests.
    """

    RECIPE = "kimi-k2.6-dpo"
    MODEL = "moonshotai/Kimi-K2.6"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "dpo"
        assert recipe.size == "1T"
        assert "Modified MIT" in recipe.description

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "dpo"

    def test_recipe_loads_with_expected_dpo_moe_shape(self) -> None:
        """The loaded config, verified through schema validation."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "dpo"
        assert config.data.format == "dpo"
        assert config.data.max_length == 8192
        assert config.training.dpo_beta == 0.1
        assert config.training.lr == 5e-6
        assert config.training.batch_size == 1
        assert config.training.gradient_accumulation_steps == 16
        assert config.training.lora.r == 32
        assert config.training.lora.alpha == 64
        assert config.training.quantization == "4bit"
        assert config.training.moe_lora is True
        assert config.training.moe_aux_loss_coeff == 0.01
        assert config.training.gradient_checkpointing is True

    def test_completes_the_task_trio_for_this_base(self) -> None:
        """#275 is about DPO/GRPO/pretrain variants of the shipped SFT recipes."""
        from soup_cli.recipes.catalog import RECIPES

        tasks = {r.task for r in RECIPES.values() if r.model == self.MODEL}
        assert {"sft", "grpo", "dpo"} <= tasks

    def test_shares_base_and_size_with_its_sft_sibling(self) -> None:
        from soup_cli.recipes.catalog import get_recipe

        dpo, sft = get_recipe(self.RECIPE), get_recipe("kimi-k2.6-sft")
        assert dpo is not None and sft is not None
        assert dpo.model == sft.model
        assert dpo.size == sft.size
        assert dpo.task != sft.task

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        assert self.MODEL in (tmp_path / "soup.yaml").read_text(encoding="utf-8")


class TestKimiK25DpoRecipe:
    """Coverage for the kimi-k2.5-dpo recipe (#275 / #851 task-variant).

    Kimi-K2.5 shipped SFT (v0.71.24); this adds the direct preference
    optimization (DPO) shape. The model id is pinned on two independent
    surfaces — ``RecipeMeta.model`` and the YAML ``base:`` — in two
    separate tests.
    """

    RECIPE = "kimi-k2.5-dpo"
    MODEL = "moonshotai/Kimi-K2.5"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "dpo"
        assert recipe.size == "1T"
        assert "dpo" in recipe.tags
        assert "Modified MIT" in recipe.description

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "dpo"

    def test_recipe_loads_with_expected_dpo_moe_shape(self) -> None:
        """The loaded config, verified through schema validation."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "dpo"
        assert config.data.train == "./data/preference_train.jsonl"
        assert config.data.format == "dpo"
        assert config.data.max_length == 8192
        assert config.training.epochs == 1
        assert config.training.dpo_beta == 0.1
        assert config.training.lr == 5e-6
        assert config.training.batch_size == 1
        assert config.training.gradient_accumulation_steps == 16
        assert config.training.lora.r == 32
        assert config.training.lora.alpha == 64
        assert config.training.quantization == "4bit"
        assert config.training.moe_lora is True
        assert config.training.moe_aux_loss_coeff == 0.01
        assert config.training.gradient_checkpointing is True

    def test_completes_the_task_trio_for_this_base(self) -> None:
        """#275 is about DPO/GRPO/pretrain variants of the shipped SFT recipes."""
        from soup_cli.recipes.catalog import RECIPES

        tasks = {r.task for r in RECIPES.values() if r.model == self.MODEL}
        assert {"sft", "grpo", "dpo"} <= tasks

    def test_shares_base_and_size_with_its_sft_sibling(self) -> None:
        from soup_cli.recipes.catalog import get_recipe

        dpo, sft = get_recipe(self.RECIPE), get_recipe("kimi-k2.5-sft")
        assert dpo is not None and sft is not None
        assert dpo.model == sft.model
        assert dpo.size == sft.size
        assert dpo.task != sft.task

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        assert self.MODEL in (tmp_path / "soup.yaml").read_text(encoding="utf-8")


class TestKimiK25GrpoRecipe:
    """Coverage for the kimi-k2.5-grpo recipe (#275 / #851 task-variant).

    Kimi-K2.5 shipped SFT (v0.71.24); this adds the Group Relative Policy
    Optimization (GRPO) reasoning shape. The model id is pinned on two independent
    surfaces — ``RecipeMeta.model`` and the YAML ``base:`` — in two separate tests.
    """

    RECIPE = "kimi-k2.5-grpo"
    MODEL = "moonshotai/Kimi-K2.5"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "grpo"
        assert recipe.size == "1T"
        assert "grpo" in recipe.tags
        assert "Modified MIT" in recipe.description

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "grpo"

    def test_recipe_loads_with_expected_grpo_moe_shape(self) -> None:
        """The loaded config, verified through schema validation."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "grpo"
        assert config.data.train == "./data/reasoning_train.jsonl"
        assert config.data.format == "auto"
        assert config.data.max_length == 8192
        assert config.training.epochs == 3
        assert config.training.lr == 1e-5
        assert config.training.batch_size == 1
        assert config.training.gradient_accumulation_steps == 16
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.training.quantization == "4bit"
        assert config.training.grpo_beta == 0.1
        assert config.training.num_generations == 4
        assert config.training.reward_fn == "accuracy"
        assert config.training.moe_lora is True
        assert config.training.gradient_checkpointing is True

    def test_completes_the_task_trio_for_this_base(self) -> None:
        """#275 is about DPO/GRPO/pretrain variants of the shipped SFT recipes."""
        from soup_cli.recipes.catalog import RECIPES

        tasks = {r.task for r in RECIPES.values() if r.model == self.MODEL}
        assert {"sft", "grpo", "dpo"} <= tasks

    def test_shares_base_and_size_with_its_sft_sibling(self) -> None:
        from soup_cli.recipes.catalog import get_recipe

        grpo, sft = get_recipe(self.RECIPE), get_recipe("kimi-k2.5-sft")
        assert grpo is not None and sft is not None
        assert grpo.model == sft.model
        assert grpo.size == sft.size
        assert grpo.task != sft.task

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        assert self.MODEL in (tmp_path / "soup.yaml").read_text(encoding="utf-8")


class TestQwen35NineBDpoRecipe:
    """Coverage for the qwen3.5-9b-dpo recipe (#275 task-variant)."""

    def test_recipe_loads_with_expected_dpo_shape(self) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("qwen3.5-9b-dpo")
        assert recipe is not None
        # Surface 1: the metadata. Pinned separately from the YAML below so an
        # edit to one that forgets the other cannot pass -- the guard the
        # maintainer named as deciding #512.
        assert recipe.model == "Qwen/Qwen3.5-9B"
        assert recipe.task == "dpo"

        config = load_config_from_string(recipe.yaml_str)
        # Surface 2: the YAML `base:`.
        assert config.base == "Qwen/Qwen3.5-9B"
        assert config.task == "dpo"
        assert config.data.format == "dpo"
        assert config.training.dpo_beta == 0.1
        # Every DPO recipe in the catalog uses 5e-6; this one is not an outlier.
        assert config.training.lr == 5e-6
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.training.quantization == "4bit"

    def test_completes_the_task_trio_for_this_base(self) -> None:
        """#275 is about DPO/GRPO/pretrain variants of the shipped SFT recipes."""
        from soup_cli.recipes.catalog import RECIPES

        tasks = {r.task for r in RECIPES.values() if r.model == "Qwen/Qwen3.5-9B"}
        assert {"sft", "grpo", "dpo"} <= tasks

    def test_shares_base_and_size_with_its_sft_sibling(self) -> None:
        from soup_cli.recipes.catalog import get_recipe

        dpo, sft = get_recipe("qwen3.5-9b-dpo"), get_recipe("qwen3.5-9b-sft")
        assert dpo is not None and sft is not None
        assert dpo.model == sft.model
        assert dpo.size == sft.size
        assert dpo.task != sft.task

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", "qwen3.5-9b-dpo"])
        assert show_result.exit_code == 0
        # `recipes show` renders through `Syntax(...)`. This assertion passed
        # raw only because the id happened to land inside one highlight token,
        # and `Qwen3.5-9B` contains digits that ReprHighlighter is entitled to
        # wrap separately. #635's scanner deliberately ignores single-token
        # assertions, so it would not have caught the day that luck ran out.
        assert "Qwen/Qwen3.5-9B" in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", "qwen3.5-9b-dpo", "--yes"])
        assert use_result.exit_code == 0
        assert "Qwen/Qwen3.5-9B" in (tmp_path / "soup.yaml").read_text(encoding="utf-8")


class TestQwen36DenseTaskVariantRecipes:
    """Coverage for the two Qwen3.6-27B task variants from #845."""

    MODEL = "Qwen/Qwen3.6-27B"
    RECIPES = {
        "qwen3.6-27b-dpo": {
            "task": "dpo",
            "train": "./data/preference_train.jsonl",
            "format": "dpo",
            "lr": 5e-6,
        },
        "qwen3.6-27b-grpo": {
            "task": "grpo",
            "train": "./data/reasoning_train.jsonl",
            "format": "auto",
            "lr": 1e-5,
        },
    }

    @pytest.mark.parametrize("name,expected", list(RECIPES.items()))
    def test_recipe_meta_pins_the_model_id(self, name: str, expected: dict) -> None:
        """Surface 1: metadata must independently pin the Hugging Face id."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(name)
        assert recipe is not None, f"{name} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == expected["task"]
        assert recipe.size == "27B"
        assert expected["task"] in recipe.tags
        assert "Apache-2.0" in recipe.description

    @pytest.mark.parametrize("name,expected", list(RECIPES.items()))
    def test_yaml_base_pins_the_model_id(self, name: str, expected: dict) -> None:
        """Surface 2: YAML must pin the id without reading RecipeMeta.model."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(name)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == expected["task"]

    @pytest.mark.parametrize("name,expected", list(RECIPES.items()))
    def test_recipe_loads_with_expected_dense_shape(self, name: str, expected: dict) -> None:
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(name)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == expected["task"]
        assert config.modality == "text"
        assert config.data.train == expected["train"]
        assert config.data.format == expected["format"]
        assert config.data.max_length == 4096
        assert config.training.epochs == 3
        assert config.training.lr == expected["lr"]
        assert config.training.batch_size == "auto"
        assert config.training.gradient_accumulation_steps == 8
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.training.quantization == "4bit"
        if expected["task"] == "dpo":
            assert config.training.dpo_beta == 0.1
        else:
            assert config.training.grpo_beta == 0.1
            assert config.training.num_generations == 4
            assert config.training.reward_fn == "accuracy"

    def test_completes_the_task_trio_for_this_base(self) -> None:
        from soup_cli.recipes.catalog import RECIPES

        tasks = {recipe.task for recipe in RECIPES.values() if recipe.model == self.MODEL}
        assert {"sft", "dpo", "grpo"} <= tasks

    @pytest.mark.parametrize("name", list(RECIPES))
    def test_shares_base_and_size_with_sft_sibling(self, name: str) -> None:
        from soup_cli.recipes.catalog import get_recipe

        variant = get_recipe(name)
        sft = get_recipe("qwen3.6-27b-sft")
        assert variant is not None and sft is not None
        assert variant.model == sft.model
        assert variant.size == sft.size
        assert variant.task != sft.task

    @pytest.mark.parametrize("name,expected", list(RECIPES.items()))
    def test_show_and_use_recipe(
        self,
        name: str,
        expected: dict,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", name])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", name, "--yes"])
        assert use_result.exit_code == 0
        written = (tmp_path / "soup.yaml").read_text(encoding="utf-8")
        assert self.MODEL in written
        assert f"task: {expected['task']}" in written


class TestQwen36A3bDpoRecipe:
    """Coverage for the qwen3.6-35b-a3b-dpo recipe (#275 / #846 task-variant).

    Qwen3.6-35B-A3B shipped SFT (v0.71.24); this adds the direct preference
    optimization (DPO) shape. The model id is pinned on two independent
    surfaces — ``RecipeMeta.model`` and the YAML ``base:`` — in two
    separate tests.
    """

    RECIPE = "qwen3.6-35b-a3b-dpo"
    MODEL = "Qwen/Qwen3.6-35B-A3B"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "dpo"
        assert recipe.size == "35B"
        assert "dpo" in recipe.tags
        assert "Apache-2.0" in recipe.description
        assert "3B active" in recipe.description

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "dpo"

    def test_recipe_loads_with_expected_dpo_moe_shape(self) -> None:
        """The loaded config, verified through schema validation."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "dpo"
        assert config.modality == "text"
        assert config.data.train == "./data/preference_train.jsonl"
        assert config.data.format == "dpo"
        assert config.data.max_length == 4096
        assert config.training.epochs == 3
        assert config.training.dpo_beta == 0.1
        assert config.training.lr == 5e-6
        assert config.training.batch_size == "auto"
        assert config.training.gradient_accumulation_steps == 8
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.training.quantization == "4bit"
        assert config.training.moe_lora is True
        assert config.training.moe_aux_loss_coeff == 0.01

    def test_completes_the_task_trio_for_this_base(self) -> None:
        """#275 is about DPO/GRPO/pretrain variants of the shipped SFT recipes."""
        from soup_cli.recipes.catalog import RECIPES

        tasks = {r.task for r in RECIPES.values() if r.model == self.MODEL}
        assert {"sft", "grpo", "dpo"} <= tasks

    def test_shares_base_and_size_with_its_sft_sibling(self) -> None:
        from soup_cli.recipes.catalog import get_recipe

        dpo, sft = get_recipe(self.RECIPE), get_recipe("qwen3.6-35b-a3b-sft")
        assert dpo is not None and sft is not None
        assert dpo.model == sft.model
        assert dpo.size == sft.size
        assert dpo.task != sft.task

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        assert self.MODEL in (tmp_path / "soup.yaml").read_text(encoding="utf-8")



class TestQwen36A3bGrpoRecipe:
    """Coverage for the qwen3.6-35b-a3b-grpo recipe (#275 / #846 task-variant).

    Qwen3.6-35B-A3B shipped SFT (v0.71.24); this adds the Group Relative Policy
    Optimization (GRPO) reasoning shape. The model id is pinned on two independent
    surfaces — ``RecipeMeta.model`` and the YAML ``base:`` — in two separate tests.
    """

    RECIPE = "qwen3.6-35b-a3b-grpo"
    MODEL = "Qwen/Qwen3.6-35B-A3B"

    def test_recipe_meta_pins_the_model_id(self) -> None:
        """Surface 1: the catalog metadata, read without touching the YAML."""
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None, f"{self.RECIPE} is missing from the catalog"
        assert recipe.model == self.MODEL
        assert recipe.task == "grpo"
        assert recipe.size == "35B"
        assert "grpo" in recipe.tags
        assert "Apache-2.0" in recipe.description
        assert "3B active" in recipe.description

    def test_yaml_base_pins_the_model_id(self) -> None:
        """Surface 2: the YAML body, parsed directly rather than via ``.model``."""
        import yaml

        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        parsed = yaml.safe_load(recipe.yaml_str)
        assert parsed["base"] == self.MODEL
        assert parsed["task"] == "grpo"

    def test_recipe_loads_with_expected_grpo_moe_shape(self) -> None:
        """The loaded config, verified through schema validation."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe(self.RECIPE)
        assert recipe is not None
        config = load_config_from_string(recipe.yaml_str)

        assert config.base == self.MODEL
        assert config.task == "grpo"
        assert config.modality == "text"
        assert config.data.train == "./data/reasoning_train.jsonl"
        assert config.data.format == "auto"
        assert config.data.max_length == 8192
        assert config.training.epochs == 3
        assert config.training.lr == 1e-5
        assert config.training.batch_size == 1
        assert config.training.gradient_accumulation_steps == 16
        assert config.training.lora.r == 16
        assert config.training.lora.alpha == 32
        assert config.training.quantization == "4bit"
        assert config.training.grpo_beta == 0.1
        assert config.training.num_generations == 4
        assert config.training.reward_fn == "accuracy"
        assert config.training.moe_lora is True
        assert config.training.moe_aux_loss_coeff == 0.01
        assert config.training.gradient_checkpointing is True

    def test_completes_the_task_trio_for_this_base(self) -> None:
        """#275 is about DPO/GRPO/pretrain variants of the shipped SFT recipes."""
        from soup_cli.recipes.catalog import RECIPES

        tasks = {r.task for r in RECIPES.values() if r.model == self.MODEL}
        assert {"sft", "grpo", "dpo"} <= tasks

    def test_shares_base_and_size_with_its_sft_sibling(self) -> None:
        from soup_cli.recipes.catalog import get_recipe

        grpo, sft = get_recipe(self.RECIPE), get_recipe("qwen3.6-35b-a3b-sft")
        assert grpo is not None and sft is not None
        assert grpo.model == sft.model
        assert grpo.size == sft.size
        assert grpo.task != sft.task

    def test_show_and_use_recipe(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        show_result = runner.invoke(app, ["recipes", "show", self.RECIPE])
        assert show_result.exit_code == 0
        assert self.MODEL in strip_ansi(show_result.output)

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(app, ["recipes", "use", self.RECIPE, "--yes"])
        assert use_result.exit_code == 0
        assert self.MODEL in (tmp_path / "soup.yaml").read_text(encoding="utf-8")



# ---------------------------------------------------------------------------
# Part A: v0.25.0 new model recipes (Llama 4, Qwen 3, Gemma 3, DeepSeek V3)
# ---------------------------------------------------------------------------

class TestV025NewRecipes:
    """Tests for the 9 new recipes added in v0.25.0."""

    EXPECTED = [
        ("llama4-scout-17b-sft", "sft", "meta-llama/Llama-4-Scout-17B-16E-Instruct"),
        ("llama4-scout-17b-dpo", "dpo", "meta-llama/Llama-4-Scout-17B-16E-Instruct"),
        ("llama4-scout-17b-grpo", "grpo", "meta-llama/Llama-4-Scout-17B-16E-Instruct"),
        ("qwen3-14b-sft", "sft", "Qwen/Qwen3-14B"),
        ("qwen3-32b-sft", "sft", "Qwen/Qwen3-32B"),
        ("qwen3-8b-grpo", "grpo", "Qwen/Qwen3-8B"),
        ("gemma3-12b-sft", "sft", "google/gemma-3-12b-it"),
        ("gemma3-27b-dpo", "dpo", "google/gemma-3-27b-it"),
        ("deepseek-v3-7b-sft", "sft", "deepseek-ai/DeepSeek-V3-0324"),
    ]

    def test_all_new_recipes_registered(self):
        """All 9 new recipes are in the catalog."""
        from soup_cli.recipes.catalog import RECIPES

        for name, _task, _model in self.EXPECTED:
            assert name in RECIPES, f"Missing recipe: {name}"

    def test_new_recipes_have_correct_task_and_model(self):
        """Each new recipe has the expected task and model."""
        from soup_cli.recipes.catalog import get_recipe

        for name, task, model in self.EXPECTED:
            recipe = get_recipe(name)
            assert recipe is not None
            assert recipe.task == task
            assert recipe.model == model

    def test_new_recipes_load_as_soupconfig(self):
        """All new recipes produce a valid SoupConfig."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        for name, _task, _model in self.EXPECTED:
            recipe = get_recipe(name)
            cfg = load_config_from_string(recipe.yaml_str)
            assert cfg.base == recipe.model
            assert cfg.task == recipe.task

    def test_catalog_size_matches_the_pinned_count(self):
        """Total catalog size — grew with each release.

        The pinned number is ``EXPECTED_RECIPE_COUNT`` in ``tests/recipe_count.py``
        (#1016); the history below is context, not something a new recipe has to
        extend.

        v0.25.0 shipped 43 recipes (29 + 9 Part A + 2 Part B tools + 3 Part E MLX).
        v0.27.0 added 3 multi-GPU recipes -> 46.
        v0.31.0 added 34 (vision/audio/reasoning/edge/domain/multimodal) -> 80.
        v0.51.0 added 26 (model catalog expansion) -> 106.
        v0.52.0 added 6 (5 TTS + Falcon-E BitNet) -> 112.
        v0.53.5 added 1 (deepseek-v3-reasoning) -> 113.
        v0.62.0 added 3 (raft-llama3-8b, ra-dit-retriever, ra-dit-llama3-8b) -> 116.
        v0.71.24 added 17 (2026 model-family expansion) -> 133.
        v0.71.25 added 1 (qwen2.5-coder-7b-sft) -> 134.
        v0.71.30 added 3 (grpo-env-calculator/retrieval-qa/guess-number) -> 137.
        v0.71.31 added 1 (online-dpo-smollm2-135m) -> 138.
        v0.71.32 added 3 (whisper-tiny/base/large-v3-asr) + 1 (smolvlm-256m-sft) -> 142.
        Issue #278 added 1 (qwen3.5-4b-pretrain) -> 143.
        Issue #279 added 1 (deepseek-v4-flash-grpo) -> 144.
        Issue #277 added 1 (qwen3.5-9b-grpo) -> 145.
        Issue #280 added 1 (glm-5.1-dpo) -> 146.
        Issue #477 added 1 (qwen3.8-27b-sft) -> 147.
        Catalog expansion added 7 SFT recipes (Qwen2.5-Coder/Math, R1-Distill-Qwen) -> 154.
        R1-Distill Llama SFT + DPO variants added 4 -> 158.
        Issue #271 added 1 (smollm3-3b-sft) -> 159.
        Issue #276 added 1 (qwen3.5-35b-a3b-dpo) -> 160.
        Issue #281 added 1 (kimi-k2.6-grpo) -> 161.
        Task-variant for #275 added 1 (qwen3.5-9b-dpo) -> 162.
        Task-variant for #275 added 1 (glm-5.1-grpo) -> 163.
        Task-variant for #275 added 1 (deepseek-v4-flash-dpo) -> 164.
        Task-variant for #275 added 1 (kimi-k2.6-dpo) -> 165.
        Task-variant for #275 added 2 (qwen3.5-0.8b-grpo, qwen3.5-2b-grpo) -> 167.
        Task-variant for #275 / #851 added 2 (kimi-k2.5-dpo, kimi-k2.5-grpo) -> 169.
        Issue #849 added 2 (minimax-m3-dpo, mistral-large-3-dpo) -> 171.
        Issue #847 added 1 (qwen3.5-35b-a3b-grpo) -> 172.
        Task-variant for #275 / #846 added 2 (qwen3.6-35b-a3b-dpo, qwen3.6-35b-a3b-grpo) -> 174.
        Issue #845 added 2 (qwen3.6-27b-dpo, qwen3.6-27b-grpo) -> 176.
        Issue #825 retires the unusable Falcon-E BitNet training recipe -> 175.
        PR #1112 removes sesame-csm-tts -> 174.
        Issue #850 added 2 (deepseek-v4-pro-dpo, deepseek-v4-pro-grpo) -> 176.
        PR #1113 removes spark-tts -> 173.
        Issue #1145 removed 3 (mistral-large-3-sft, mistral-large-3-dpo, minimax-m3-dpo) -> 170.
        Issue #1867 retires the unsupported vision-preference recipe -> 169.
        Task-variant for #275 added 1 (qwen3.5-4b-dpo) -> 170.
        Task-variant for #275 added 1 (qwen3.5-2b-dpo) -> 171.
        Task-variant for #275 added 1 (qwen3.5-0.8b-dpo) -> 172.
        Task-variant for #275 added 1 (qwen3.5-27b-dpo) -> 173.
        """
        from soup_cli.recipes.catalog import RECIPES
        from tests.recipe_count import EXPECTED_RECIPE_COUNT, recipe_count_hint

        assert len(RECIPES) == EXPECTED_RECIPE_COUNT, recipe_count_hint(len(RECIPES))

    def test_new_recipes_searchable(self):
        """Search returns the new recipes via keyword/task filter."""
        from soup_cli.recipes.catalog import search_recipes

        llama4_results = search_recipes(query="Llama-4")
        llama4_names = {r.model for r in llama4_results}
        assert "meta-llama/Llama-4-Scout-17B-16E-Instruct" in llama4_names

        qwen3_sft = search_recipes(query="qwen3", task="sft")
        assert any("Qwen/Qwen3-14B" == r.model for r in qwen3_sft)
        assert any("Qwen/Qwen3-32B" == r.model for r in qwen3_sft)

    def test_deepseek_v3_uses_moe_lora(self):
        """deepseek-v3-7b-sft recipe enables moe_lora."""
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("deepseek-v3-7b-sft")
        cfg = load_config_from_string(recipe.yaml_str)
        assert cfg.training.moe_lora is True


class TestNewModelRecipes:
    """Catalog-expansion SFT recipes + Mistral Small repo-id fix (#523)."""

    EXPECTED = [
        ("qwen2.5-coder-1.5b-sft", "sft",
         "Qwen/Qwen2.5-Coder-1.5B-Instruct", 16, 32, 2e-4),
        ("qwen2.5-coder-14b-sft", "sft",
         "Qwen/Qwen2.5-Coder-14B-Instruct", 32, 64, 1e-4),
        ("qwen2.5-coder-32b-sft", "sft",
         "Qwen/Qwen2.5-Coder-32B-Instruct", 32, 64, 1e-4),
        ("qwen2.5-math-1.5b-sft", "sft",
         "Qwen/Qwen2.5-Math-1.5B-Instruct", 16, 32, 2e-4),
        ("qwen2.5-math-7b-sft", "sft",
         "Qwen/Qwen2.5-Math-7B-Instruct", 16, 32, 2e-4),
        ("deepseek-r1-distill-qwen-1.5b-sft", "sft",
         "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", 16, 32, 2e-4),
        ("deepseek-r1-distill-qwen-7b-sft", "sft",
         "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 16, 32, 2e-4),
    ]

    def test_all_new_recipes_registered(self):
        from soup_cli.recipes.catalog import RECIPES

        for name, _task, _model, _r, _alpha, _lr in self.EXPECTED:
            assert name in RECIPES, f"Missing recipe: {name}"

    def test_new_recipes_load_with_expected_shape(self):
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        for name, task, model, r, alpha, lr in self.EXPECTED:
            recipe = get_recipe(name)
            assert recipe is not None
            assert recipe.task == task
            assert recipe.model == model
            cfg = load_config_from_string(recipe.yaml_str)
            assert cfg.base == model
            assert cfg.task == task
            assert cfg.training.quantization == "4bit"
            assert cfg.training.lora.r == r
            assert cfg.training.lora.alpha == alpha
            assert cfg.training.lr == lr
            assert cfg.data.max_length == 4096

    def test_large_coder_recipes_use_gradient_checkpointing(self):
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        for name in ("qwen2.5-coder-14b-sft", "qwen2.5-coder-32b-sft"):
            cfg = load_config_from_string(get_recipe(name).yaml_str)
            assert cfg.training.gradient_checkpointing is True

    def test_new_recipes_searchable(self):
        from soup_cli.recipes.catalog import search_recipes

        coder_models = {r.model for r in search_recipes(query="coder", task="sft")}
        assert "Qwen/Qwen2.5-Coder-1.5B-Instruct" in coder_models
        assert "Qwen/Qwen2.5-Coder-32B-Instruct" in coder_models
        distill = {r.model for r in search_recipes(query="r1-distill")}
        assert "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" in distill

    def test_mistral_small_repo_id_fixed(self):
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        recipe = get_recipe("mistral-small-3-sft")
        assert recipe is not None
        assert recipe.model == "mistralai/Mistral-Small-24B-Instruct-2501"
        cfg = load_config_from_string(recipe.yaml_str)
        assert cfg.base == "mistralai/Mistral-Small-24B-Instruct-2501"

    def test_show_and_use_new_recipe(self, tmp_path, monkeypatch):
        show_result = runner.invoke(app, ["recipes", "show", "qwen2.5-math-7b-sft"])
        assert show_result.exit_code == 0
        assert "Qwen/Qwen2.5-Math-7B-Instruct" in show_result.output

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(
            app, ["recipes", "use", "qwen2.5-math-7b-sft", "--yes"]
        )
        assert use_result.exit_code == 0
        content = (tmp_path / "soup.yaml").read_text(encoding="utf-8")
        assert "Qwen/Qwen2.5-Math-7B-Instruct" in content


class TestR1DistillLlamaAndDpoRecipes:
    """R1-Distill Llama SFT + R1-Distill DPO variants (#523)."""

    EXPECTED = [
        ("deepseek-r1-distill-llama-8b-sft", "sft",
         "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 16, 32, 2e-4),
        ("deepseek-r1-distill-qwen-1.5b-dpo", "dpo",
         "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", 16, 32, 5e-6),
        ("deepseek-r1-distill-qwen-7b-dpo", "dpo",
         "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 16, 32, 5e-6),
        ("deepseek-r1-distill-llama-8b-dpo", "dpo",
         "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 16, 32, 5e-6),
    ]

    def test_all_new_recipes_registered(self):
        from soup_cli.recipes.catalog import RECIPES

        for name, _task, _model, _r, _alpha, _lr in self.EXPECTED:
            assert name in RECIPES, f"Missing recipe: {name}"

    def test_new_recipes_load_with_expected_shape(self):
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        for name, task, model, r, alpha, lr in self.EXPECTED:
            recipe = get_recipe(name)
            assert recipe is not None
            assert recipe.task == task
            assert recipe.model == model
            cfg = load_config_from_string(recipe.yaml_str)
            assert cfg.base == model
            assert cfg.task == task
            assert cfg.training.quantization == "4bit"
            assert cfg.training.lora.r == r
            assert cfg.training.lora.alpha == alpha
            assert cfg.training.lr == lr
            assert cfg.data.max_length == 4096

    def test_dpo_variants_pin_preference_settings(self):
        from soup_cli.config.loader import load_config_from_string
        from soup_cli.recipes.catalog import get_recipe

        for name in ("deepseek-r1-distill-qwen-1.5b-dpo",
                     "deepseek-r1-distill-qwen-7b-dpo",
                     "deepseek-r1-distill-llama-8b-dpo"):
            cfg = load_config_from_string(get_recipe(name).yaml_str)
            assert cfg.data.format == "dpo"
            assert cfg.training.dpo_beta == 0.1

    def test_new_recipes_searchable(self):
        from soup_cli.recipes.catalog import search_recipes

        distill = {r.model for r in search_recipes(query="r1-distill")}
        assert "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" in distill
        dpo = {r.model for r in search_recipes(query="distill", task="dpo")}
        assert "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" in dpo

    def test_show_and_use_new_recipe(self, tmp_path, monkeypatch):
        show_result = runner.invoke(app, ["recipes", "show", "deepseek-r1-distill-llama-8b-sft"])
        assert show_result.exit_code == 0
        assert "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" in show_result.output

        monkeypatch.chdir(tmp_path)
        use_result = runner.invoke(
            app, ["recipes", "use", "deepseek-r1-distill-qwen-7b-dpo", "--yes"]
        )
        assert use_result.exit_code == 0
        content = (tmp_path / "soup.yaml").read_text(encoding="utf-8")
        assert "base: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" in content


class TestQwen35LargeMoeGrpoRecipe:
    """The #275 122B and 397B reasoning rows are discoverable through public catalog APIs."""

    def test_122b_grpo_is_listed_and_searchable(self) -> None:
        from soup_cli.recipes.catalog import get_recipe, list_recipes, search_recipes

        recipe = get_recipe("qwen3.5-122b-a10b-grpo")
        assert recipe is not None
        assert recipe in list_recipes()
        assert recipe in search_recipes(query="reasoning", task="grpo", size="122b")

    def test_397b_grpo_is_listed_and_searchable(self) -> None:
        from soup_cli.recipes.catalog import get_recipe, list_recipes, search_recipes

        recipe = get_recipe("qwen3.5-397b-a17b-grpo")
        assert recipe is not None
        assert recipe in list_recipes()
        assert recipe in search_recipes(query="reasoning", task="grpo", size="397b")
