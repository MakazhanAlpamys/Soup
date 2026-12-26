"""Recipe catalog — ready-made configs for popular models."""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from soup_cli.utils.kimi import (
    KIMI_K2_NO_SUPPORTED_ROUTE_REASON,
    resident_kimi_k2_quantization_refusal,
)

_SIZE_TOKEN_PATTERN = re.compile(r"^\d+(?:\.\d+)?[bmtk]$", re.IGNORECASE)


@dataclass(frozen=True)
class RecipeMeta:
    """Metadata for a recipe."""

    model: str
    task: str
    size: str
    tags: Tuple[str, ...]
    description: str
    yaml_str: str
    unavailable_reason: Optional[str] = None


def list_recipes() -> List[RecipeMeta]:
    """Return all recipes."""
    return list(RECIPES.values())


def get_recipe(name: str) -> Optional[RecipeMeta]:
    """Get a recipe by name. Returns None if not found."""
    return RECIPES.get(name)


def search_recipes(
    query: Optional[str] = None,
    task: Optional[str] = None,
    size: Optional[str] = None,
) -> List[RecipeMeta]:
    """Search recipes by keyword, task, size, or model."""
    results = []
    size_token = size.strip() if size else None
    is_size_token = bool(size_token and _SIZE_TOKEN_PATTERN.match(size_token))
    for name, recipe in RECIPES.items():
        if task and recipe.task != task:
            continue
        if size_token:
            if is_size_token:
                if recipe.size.strip().lower() != size_token.lower():
                    continue
            else:
                s_lower = size_token.lower()
                if (
                    s_lower not in name.lower()
                    and s_lower not in recipe.model.lower()
                    and s_lower not in recipe.description.lower()
                ):
                    continue
        if query:
            searchable = f"{name} {recipe.model} {recipe.task} {recipe.description} "
            searchable += " ".join(recipe.tags)
            if query.lower() not in searchable.lower():
                continue
        results.append(recipe)
    return results


# ---------------------------------------------------------------------------
# Recipe catalog (188 recipes)
# ---------------------------------------------------------------------------

RECIPES: Dict[str, RecipeMeta] = {
    "llama3.1-8b-sft": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="sft",
        size="8B",
        tags=("llama", "sft", "chat", "instruction"),
        description="Llama 3.1 8B instruction tuning with LoRA",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "llama3.1-8b-dpo": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="dpo",
        size="8B",
        tags=("llama", "dpo", "alignment", "preference"),
        description="Llama 3.1 8B DPO alignment",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 2048

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "llama3.1-8b-grpo": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="grpo",
        size="8B",
        tags=("llama", "grpo", "reasoning", "deepseek"),
        description="Llama 3.1 8B GRPO reasoning training",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "llama3.1-8b-kto": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="kto",
        size="8B",
        tags=("llama", "kto", "alignment", "unpaired"),
        description="Llama 3.1 8B KTO unpaired preference alignment",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: kto

data:
  train: ./data/kto_train.jsonl
  format: kto
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  kto_beta: 0.1

output: ./output
""",
    ),
    "llama3.1-70b-sft": RecipeMeta(
        model="meta-llama/Llama-3.1-70B-Instruct",
        task="sft",
        size="70B",
        tags=("llama", "sft", "large", "deepspeed"),
        description="Llama 3.1 70B SFT with DeepSpeed ZeRO-3",
        yaml_str="""\
base: meta-llama/Llama-3.1-70B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "llama3.2-3b-sft": RecipeMeta(
        model="meta-llama/Llama-3.2-3B-Instruct",
        task="sft",
        size="3B",
        tags=("llama", "sft", "small", "edge"),
        description="Llama 3.2 3B instruction tuning (edge-friendly)",
        yaml_str="""\
base: meta-llama/Llama-3.2-3B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "llama3.2-1b-sft": RecipeMeta(
        model="meta-llama/Llama-3.2-1B-Instruct",
        task="sft",
        size="1B",
        tags=("llama", "sft", "tiny", "edge", "mobile"),
        description="Llama 3.2 1B instruction tuning (mobile-friendly)",
        yaml_str="""\
base: meta-llama/Llama-3.2-1B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 3e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 8bit

output: ./output
""",
    ),
    "qwen2.5-coder-7b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-Coder-7B-Instruct",
        task="sft",
        size="7B",
        tags=("qwen", "qwen2.5", "coder", "code", "sft"),
        description="Qwen 2.5 Coder 7B instruction tuning with LoRA",
        yaml_str="""\
base: Qwen/Qwen2.5-Coder-7B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen2.5-7b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-7B-Instruct",
        task="sft",
        size="7B",
        tags=("qwen", "sft", "chat", "instruction"),
        description="Qwen 2.5 7B instruction tuning with LoRA",
        yaml_str="""\
base: Qwen/Qwen2.5-7B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen2.5-7b-dpo": RecipeMeta(
        model="Qwen/Qwen2.5-7B-Instruct",
        task="dpo",
        size="7B",
        tags=("qwen", "dpo", "alignment", "preference"),
        description="Qwen 2.5 7B DPO alignment",
        yaml_str="""\
base: Qwen/Qwen2.5-7B-Instruct
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 2048

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "qwen2.5-7b-grpo": RecipeMeta(
        model="Qwen/Qwen2.5-7B-Instruct",
        task="grpo",
        size="7B",
        tags=("qwen", "grpo", "reasoning"),
        description="Qwen 2.5 7B GRPO reasoning training",
        yaml_str="""\
base: Qwen/Qwen2.5-7B-Instruct
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "qwen2.5-72b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-72B-Instruct",
        task="sft",
        size="72B",
        tags=("qwen", "sft", "large", "deepspeed"),
        description="Qwen 2.5 72B SFT with DeepSpeed ZeRO-3",
        yaml_str="""\
base: Qwen/Qwen2.5-72B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3-8b-sft": RecipeMeta(
        model="Qwen/Qwen3-8B",
        task="sft",
        size="8B",
        tags=("qwen", "sft", "qwen3"),
        description="Qwen 3 8B instruction tuning",
        yaml_str="""\
base: Qwen/Qwen3-8B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3-30b-a3b-sft": RecipeMeta(
        model="Qwen/Qwen3-30B-A3B",
        task="sft",
        size="30B",
        tags=("qwen", "sft", "moe", "mixture-of-experts"),
        description="Qwen 3 30B-A3B MoE instruction tuning",
        yaml_str="""\
base: Qwen/Qwen3-30B-A3B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01

output: ./output
""",
    ),
    "mistral-7b-sft": RecipeMeta(
        model="mistralai/Mistral-7B-Instruct-v0.3",
        task="sft",
        size="7B",
        tags=("mistral", "sft", "chat"),
        description="Mistral 7B instruction tuning",
        yaml_str="""\
base: mistralai/Mistral-7B-Instruct-v0.3
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "mistral-7b-dpo": RecipeMeta(
        model="mistralai/Mistral-7B-Instruct-v0.3",
        task="dpo",
        size="7B",
        tags=("mistral", "dpo", "alignment"),
        description="Mistral 7B DPO alignment",
        yaml_str="""\
base: mistralai/Mistral-7B-Instruct-v0.3
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 2048

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "gemma3-27b-sft": RecipeMeta(
        model="google/gemma-3-27b-it",
        task="sft",
        size="27B",
        tags=("gemma", "google", "sft", "deepspeed"),
        description="Gemma 3 27B SFT with DeepSpeed ZeRO-2",
        yaml_str="""\
base: google/gemma-3-27b-it
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "phi4-14b-sft": RecipeMeta(
        model="microsoft/phi-4",
        task="sft",
        size="14B",
        tags=("phi", "microsoft", "sft", "reasoning"),
        description="Phi-4 14B instruction tuning",
        yaml_str="""\
base: microsoft/phi-4
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "deepseek-r1-8b-grpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        task="grpo",
        size="8B",
        tags=("deepseek", "grpo", "reasoning", "r1"),
        description="DeepSeek R1 8B GRPO reasoning",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Llama-8B
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "deepseek-r1-32b-grpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        task="grpo",
        size="32B",
        tags=("deepseek", "grpo", "reasoning", "r1", "deepspeed"),
        description="DeepSeek R1 32B GRPO with DeepSpeed",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Qwen-32B
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "deepseek-v3-reasoning": RecipeMeta(
        model="deepseek-ai/DeepSeek-V3",
        task="grpo",
        size="N/A",
        tags=("deepseek", "grpo", "reasoning", "v3", "moe", "deepspeed"),
        description=(
            "DeepSeek V3 (671B-parameter MoE) GRPO reasoning recipe (v0.53.5 #17). "
            "Requires multi-node DeepSpeed; verifiable_domain='math' RLVR rewards."
        ),
        yaml_str="""\
base: deepseek-ai/DeepSeek-V3
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: auto
  gradient_accumulation_steps: 16
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy,format
  verifiable_domain: math

output: ./output
""",
    ),
    "llama3.1-8b-orpo": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="orpo",
        size="8B",
        tags=("llama", "orpo", "alignment", "reference-free"),
        description="Llama 3.1 8B ORPO reference-free alignment",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: orpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  orpo_beta: 0.1

output: ./output
""",
    ),
    "llama3.1-8b-simpo": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="simpo",
        size="8B",
        tags=("llama", "simpo", "alignment", "simple"),
        description="Llama 3.1 8B SimPO length-normalized alignment",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: simpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  simpo_gamma: 0.5

output: ./output
""",
    ),
    "llama3.1-8b-embed": RecipeMeta(
        model="meta-llama/Llama-3.1-8B",
        task="embedding",
        size="8B",
        tags=("llama", "embedding", "sentence", "cosine"),
        description="Llama 3.1 8B sentence embedding with cosine loss",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B
task: embedding

data:
  train: ./data/embedding_train.jsonl
  format: embedding
  max_length: 512

training:
  epochs: 3
  lr: 2e-5
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 4bit
  embedding_loss: cosine

output: ./output
""",
    ),
    "qwen2.5-7b-pretrain": RecipeMeta(
        model="Qwen/Qwen2.5-7B",
        task="pretrain",
        size="7B",
        tags=("qwen", "pretrain", "continued", "domain"),
        description="Qwen 2.5 7B continued pre-training",
        yaml_str="""\
base: Qwen/Qwen2.5-7B
task: pretrain

data:
  train: ./data/corpus.jsonl
  format: plaintext
  max_length: 4096

training:
  epochs: 1
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "llama3.2-11b-vision": RecipeMeta(
        model="meta-llama/Llama-3.2-11B-Vision-Instruct",
        task="sft",
        size="11B",
        tags=("llama", "vision", "multimodal", "image"),
        description="Llama 3.2 11B Vision multimodal fine-tuning",
        yaml_str="""\
base: meta-llama/Llama-3.2-11B-Vision-Instruct
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen2.5-7b-reward": RecipeMeta(
        model="Qwen/Qwen2.5-7B-Instruct",
        task="reward_model",
        size="7B",
        tags=("qwen", "reward", "rlhf", "stage2"),
        description="Qwen 2.5 7B reward model (RLHF stage 2)",
        yaml_str="""\
base: Qwen/Qwen2.5-7B-Instruct
task: reward_model

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 2048

training:
  epochs: 1
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output_rm
""",
    ),
    "llama3.1-8b-ppo": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="ppo",
        size="8B",
        tags=("llama", "ppo", "rlhf", "stage3"),
        description="Llama 3.1 8B PPO (RLHF stage 3)",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: ppo

data:
  train: ./data/prompts.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 1
  lr: 1e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  reward_model: ./output_rm
  ppo_epochs: 4
  ppo_clip_ratio: 0.2
  ppo_kl_penalty: 0.05

output: ./output_ppo
""",
    ),
    "llama3.1-8b-longctx": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="sft",
        size="8B",
        tags=("llama", "sft", "longcontext", "yarn", "rope"),
        description="Llama 3.1 8B long-context (32k) with YaRN RoPE scaling",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: sft

data:
  train: ./data/long_context_train.jsonl
  format: auto
  max_length: 32768

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  rope_scaling_type: yarn
  use_flash_attn: true

output: ./output
""",
    ),
    # ---------------- v0.25.0: Llama 4 / Qwen 3 / Gemma 3 / DeepSeek V3 ----------------
    "llama4-scout-17b-sft": RecipeMeta(
        model="meta-llama/Llama-4-Scout-17B-16E-Instruct",
        task="sft",
        size="109B",
        tags=("llama", "llama4", "sft", "chat", "instruction"),
        description="Llama 4 Scout 17B active SFT with LoRA (4bit)",
        yaml_str="""\
base: meta-llama/Llama-4-Scout-17B-16E-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "llama4-scout-17b-dpo": RecipeMeta(
        model="meta-llama/Llama-4-Scout-17B-16E-Instruct",
        task="dpo",
        size="109B",
        tags=("llama", "llama4", "dpo", "alignment", "preference"),
        description="Llama 4 Scout 17B active DPO alignment",
        yaml_str="""\
base: meta-llama/Llama-4-Scout-17B-16E-Instruct
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 2048

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "llama4-scout-17b-grpo": RecipeMeta(
        model="meta-llama/Llama-4-Scout-17B-16E-Instruct",
        task="grpo",
        size="109B",
        tags=("llama", "llama4", "grpo", "reasoning"),
        description="Llama 4 Scout 17B active GRPO reasoning training",
        yaml_str="""\
base: meta-llama/Llama-4-Scout-17B-16E-Instruct
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "qwen3-14b-sft": RecipeMeta(
        model="Qwen/Qwen3-14B",
        task="sft",
        size="14B",
        tags=("qwen", "qwen3", "sft", "chat"),
        description="Qwen 3 14B instruction tuning with LoRA",
        yaml_str="""\
base: Qwen/Qwen3-14B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3-32b-sft": RecipeMeta(
        model="Qwen/Qwen3-32B",
        task="sft",
        size="32B",
        tags=("qwen", "qwen3", "sft", "large", "deepspeed"),
        description="Qwen 3 32B SFT with DeepSpeed ZeRO-2",
        yaml_str="""\
base: Qwen/Qwen3-32B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3-8b-grpo": RecipeMeta(
        model="Qwen/Qwen3-8B",
        task="grpo",
        size="8B",
        tags=("qwen", "qwen3", "grpo", "reasoning"),
        description="Qwen 3 8B GRPO reasoning training",
        yaml_str="""\
base: Qwen/Qwen3-8B
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "gemma3-12b-sft": RecipeMeta(
        model="google/gemma-3-12b-it",
        task="sft",
        size="12B",
        tags=("gemma", "gemma3", "google", "sft", "chat"),
        description="Gemma 3 12B instruction tuning",
        yaml_str="""\
base: google/gemma-3-12b-it
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "gemma3-27b-dpo": RecipeMeta(
        model="google/gemma-3-27b-it",
        task="dpo",
        size="27B",
        tags=("gemma", "gemma3", "google", "dpo", "alignment"),
        description="Gemma 3 27B DPO alignment",
        yaml_str="""\
base: google/gemma-3-27b-it
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 2048

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "deepseek-v3-7b-sft": RecipeMeta(
        model="deepseek-ai/DeepSeek-V3-0324",
        task="sft",
        size="685B",
        tags=("deepseek", "sft", "moe", "mixture-of-experts"),
        description="DeepSeek V3 SFT with MoE LoRA",
        yaml_str="""\
base: deepseek-ai/DeepSeek-V3-0324
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01

output: ./output
""",
    ),
    # ---------------- v0.25.0: Apple Silicon MLX recipes ----------------
    "llama3.1-8b-sft-mlx": RecipeMeta(
        model="mlx-community/Llama-3.1-8B-Instruct-4bit",
        task="sft",
        size="8B",
        tags=("llama", "mlx", "apple-silicon", "sft"),
        description="Llama 3.1 8B SFT on Apple Silicon via MLX (M2+ 16GB)",
        yaml_str="""\
base: mlx-community/Llama-3.1-8B-Instruct-4bit
task: sft
backend: mlx

data:
  train: ./data/train.jsonl
  format: chatml
  max_length: 2048

training:
  epochs: 3
  lr: 1e-4
  batch_size: 2
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3-8b-sft-mlx": RecipeMeta(
        model="mlx-community/Qwen3-8B-4bit",
        task="sft",
        size="8B",
        tags=("qwen", "qwen3", "mlx", "apple-silicon", "sft"),
        description="Qwen 3 8B SFT on Apple Silicon via MLX (M2+ 16GB)",
        yaml_str="""\
base: mlx-community/Qwen3-8B-4bit
task: sft
backend: mlx

data:
  train: ./data/train.jsonl
  format: chatml
  max_length: 2048

training:
  epochs: 3
  lr: 1e-4
  batch_size: 2
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "gemma3-4b-sft-mlx": RecipeMeta(
        model="mlx-community/gemma-3-4b-it-4bit",
        task="sft",
        size="4B",
        tags=("gemma", "gemma3", "mlx", "apple-silicon", "sft"),
        description="Gemma 3 4B SFT on Apple Silicon via MLX (M1+ 16GB)",
        yaml_str="""\
base: mlx-community/gemma-3-4b-it-4bit
task: sft
backend: mlx

data:
  train: ./data/train.jsonl
  format: chatml
  max_length: 2048

training:
  epochs: 3
  lr: 1e-4
  batch_size: 2
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3-8b-tools": RecipeMeta(
        model="Qwen/Qwen3-8B",
        task="sft",
        size="8B",
        tags=("qwen", "qwen3", "sft", "tool-calling", "agentic", "function-calling"),
        description="Qwen 3 8B tool-calling / function-calling SFT",
        yaml_str="""\
base: Qwen/Qwen3-8B
task: sft

data:
  train: ./data/tool_calling_train.jsonl
  format: tool-calling
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "llama4-scout-tools": RecipeMeta(
        model="meta-llama/Llama-4-Scout-17B-16E-Instruct",
        task="sft",
        size="109B",
        tags=("llama", "llama4", "sft", "tool-calling", "agentic", "function-calling"),
        description="Llama 4 Scout 17B active tool-calling / function-calling SFT",
        yaml_str="""\
base: meta-llama/Llama-4-Scout-17B-16E-Instruct
task: sft

data:
  train: ./data/tool_calling_train.jsonl
  format: tool-calling
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  gradient_accumulation_steps: 4
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "llama3.1-8b-ipo": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="ipo",
        size="8B",
        tags=("llama", "ipo", "alignment", "regularized"),
        description="Llama 3.1 8B IPO regularized preference alignment",
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: ipo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  ipo_tau: 0.1

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # Multi-GPU Mastery recipes (v0.27.0)
    # ------------------------------------------------------------------
    "llama3-70b-fsdp2": RecipeMeta(
        model="meta-llama/Llama-3.1-70B-Instruct",
        task="sft",
        size="70B",
        tags=("llama", "sft", "fsdp2", "multi-gpu", "torch-compile"),
        description=(
            "Llama 3.1 70B SFT with FSDP2 full shard + torch.compile. "
            "Requires 8 x A100/H100 80GB."
        ),
        yaml_str="""\
base: meta-llama/Llama-3.1-70B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 2
  lr: 1e-4
  batch_size: 1
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  bnb_4bit_quant_storage: bfloat16
  use_fsdp2_compile: true
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen3-32b-zeropp": RecipeMeta(
        model="Qwen/Qwen3-32B",
        task="sft",
        size="32B",
        tags=("qwen", "sft", "zeropp", "deepspeed", "multi-gpu"),
        description=(
            "Qwen3 32B SFT with DeepSpeed ZeRO++ (quantized gradients + "
            "hierarchical partitioning). Launch with --deepspeed zero++."
        ),
        yaml_str="""\
base: Qwen/Qwen3-32B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "deepseek-v3-pipeline": RecipeMeta(
        model="deepseek-ai/DeepSeek-V3",
        task="sft",
        size="671B",
        tags=("deepseek", "sft", "pipeline", "multi-gpu", "moe"),
        description=(
            "DeepSeek V3 SFT scaffold with pipeline parallelism (4 stages). "
            "Pipeline execution wiring ships in v0.27.1."
        ),
        yaml_str="""\
base: deepseek-ai/DeepSeek-V3
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-5
  batch_size: 1
  gradient_accumulation_steps: 32
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  parallelism: pipeline
  pipeline_stages: 4
  gradient_checkpointing: true

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.31.0 Part A — Vision recipes (expand)
    # ------------------------------------------------------------------
    "llama3.2-vision-90b-sft": RecipeMeta(
        model="meta-llama/Llama-3.2-90B-Vision-Instruct",
        task="sft",
        size="90B",
        tags=("llama", "vision", "multimodal", "image", "large"),
        description="Llama 3.2 90B Vision multimodal SFT (8 x A100/H100 80GB)",
        yaml_str="""\
base: meta-llama/Llama-3.2-90B-Vision-Instruct
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 1
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "pixtral-12b-sft": RecipeMeta(
        model="mistralai/Pixtral-12B-2409",
        task="sft",
        size="12B",
        tags=("mistral", "pixtral", "vision", "multimodal", "image"),
        description="Pixtral 12B vision-language SFT with LoRA",
        yaml_str="""\
base: mistralai/Pixtral-12B-2409
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen2-vl-7b-sft": RecipeMeta(
        model="Qwen/Qwen2-VL-7B-Instruct",
        task="sft",
        size="7B",
        tags=("qwen", "qwen2", "vision", "multimodal", "image"),
        description="Qwen2-VL 7B vision-language SFT",
        yaml_str="""\
base: Qwen/Qwen2-VL-7B-Instruct
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: sharegpt4v
  image_dir: ./data/images
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen2-vl-72b-sft": RecipeMeta(
        model="Qwen/Qwen2-VL-72B-Instruct",
        task="sft",
        size="72B",
        tags=("qwen", "qwen2", "vision", "multimodal", "image", "large"),
        description="Qwen2-VL 72B vision-language SFT (multi-GPU recommended)",
        yaml_str="""\
base: Qwen/Qwen2-VL-72B-Instruct
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: sharegpt4v
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "internvl-2.5-8b-sft": RecipeMeta(
        model="OpenGVLab/InternVL2_5-8B",
        task="sft",
        size="8B",
        tags=("internvl", "vision", "multimodal", "image"),
        description="InternVL 2.5 8B vision-language SFT",
        yaml_str="""\
base: OpenGVLab/InternVL2_5-8B
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "minicpm-v-2.6-sft": RecipeMeta(
        model="openbmb/MiniCPM-V-2_6",
        task="sft",
        size="8B",
        tags=("minicpm", "vision", "multimodal", "image", "edge"),
        description="MiniCPM-V 2.6 vision-language SFT (edge-friendly multimodal)",
        yaml_str="""\
base: openbmb/MiniCPM-V-2_6
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 2048

training:
  epochs: 3
  lr: 2e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.31.0 Part B — Audio recipes
    # ------------------------------------------------------------------
    "qwen2-audio-7b-sft": RecipeMeta(
        model="Qwen/Qwen2-Audio-7B-Instruct",
        task="sft",
        size="7B",
        tags=("qwen", "qwen2", "audio", "multimodal", "speech"),
        description="Qwen2-Audio 7B audio-language SFT",
        yaml_str="""\
base: Qwen/Qwen2-Audio-7B-Instruct
task: sft
modality: audio

data:
  train: ./data/audio_train.jsonl
  format: audio
  audio_dir: ./data/audio
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "seamlessm4t-v2-sft": RecipeMeta(
        model="facebook/seamless-m4t-v2-large",
        task="sft",
        size="2.3B",
        tags=("meta", "seamless", "audio", "translation", "multilingual"),
        description="SeamlessM4T v2 multilingual speech-to-text SFT",
        yaml_str="""\
base: facebook/seamless-m4t-v2-large
task: sft
modality: audio

data:
  train: ./data/audio_train.jsonl
  format: audio
  audio_dir: ./data/audio
  max_length: 1024

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "whisper-large-v3-ft": RecipeMeta(
        model="openai/whisper-large-v3",
        task="sft",
        size="1.5B",
        tags=("openai", "whisper", "audio", "asr", "transcription"),
        description="Whisper Large v3 ASR fine-tuning",
        yaml_str="""\
base: openai/whisper-large-v3
task: sft
modality: audio

data:
  train: ./data/audio_train.jsonl
  format: audio
  audio_dir: ./data/audio
  max_length: 448

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 8bit

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.31.0 Part C — Reasoning recipes (R1 distills + Qwen3-Coder + Phi-4)
    # ------------------------------------------------------------------
    "r1-distill-qwen-1.5b-grpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        task="grpo",
        size="1.5B",
        tags=("deepseek", "r1", "qwen", "grpo", "reasoning", "small", "distill"),
        description="DeepSeek-R1-Distill Qwen 1.5B GRPO reasoning training",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "r1-distill-qwen-7b-grpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        task="grpo",
        size="7B",
        tags=("deepseek", "r1", "qwen", "grpo", "reasoning", "distill"),
        description="DeepSeek-R1-Distill Qwen 7B GRPO reasoning training",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "r1-distill-qwen-14b-grpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        task="grpo",
        size="14B",
        tags=("deepseek", "r1", "qwen", "grpo", "reasoning", "distill"),
        description="DeepSeek-R1-Distill Qwen 14B GRPO reasoning training",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Qwen-14B
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "r1-distill-llama-70b-grpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
        task="grpo",
        size="70B",
        tags=("deepseek", "r1", "llama", "grpo", "reasoning", "distill", "large"),
        description="DeepSeek-R1-Distill Llama 70B GRPO reasoning (multi-GPU)",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Llama-70B
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen3-coder-30b-sft": RecipeMeta(
        model="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        task="sft",
        size="30B",
        tags=("qwen", "qwen3", "coder", "code", "sft", "moe"),
        description="Qwen3-Coder 30B (A3B MoE) code-specialist SFT",
        yaml_str="""\
base: Qwen/Qwen3-Coder-30B-A3B-Instruct
task: sft

data:
  train: ./data/code_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  moe_lora: true

output: ./output
""",
    ),
    "qwen3-30b-a3b-reasoning-grpo": RecipeMeta(
        model="Qwen/Qwen3-30B-A3B",
        task="grpo",
        size="30B",
        tags=("qwen", "qwen3", "grpo", "reasoning", "moe", "thinking"),
        description="Qwen3 30B-A3B GRPO reasoning training (MoE thinking model)",
        yaml_str="""\
base: Qwen/Qwen3-30B-A3B
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  moe_lora: true
  gradient_checkpointing: true

output: ./output
""",
    ),
    "phi4-reasoning-grpo": RecipeMeta(
        model="microsoft/phi-4",
        task="grpo",
        size="14B",
        tags=("microsoft", "phi", "phi4", "grpo", "reasoning"),
        description="Phi-4 14B GRPO reasoning training",
        yaml_str="""\
base: microsoft/phi-4
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.31.0 Part D — Small / edge recipes
    # ------------------------------------------------------------------
    "qwen2.5-0.5b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        task="sft",
        size="0.5B",
        tags=("qwen", "qwen2.5", "sft", "tiny", "edge", "mobile"),
        description="Qwen 2.5 0.5B SFT (mobile / edge)",
        yaml_str="""\
base: Qwen/Qwen2.5-0.5B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 5e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 8bit

output: ./output
""",
    ),
    "qwen2.5-1.5b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-1.5B-Instruct",
        task="sft",
        size="1.5B",
        tags=("qwen", "qwen2.5", "sft", "tiny", "edge"),
        description="Qwen 2.5 1.5B SFT (edge-friendly)",
        yaml_str="""\
base: Qwen/Qwen2.5-1.5B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 3e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 8bit

output: ./output
""",
    ),
    "qwen2.5-3b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-3B-Instruct",
        task="sft",
        size="3B",
        tags=("qwen", "qwen2.5", "sft", "small", "edge"),
        description="Qwen 2.5 3B SFT (small / edge)",
        yaml_str="""\
base: Qwen/Qwen2.5-3B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "gemma2-2b-sft": RecipeMeta(
        model="google/gemma-2-2b-it",
        task="sft",
        size="2B",
        tags=("gemma", "gemma2", "google", "sft", "small", "edge"),
        description="Gemma 2 2B SFT (edge-friendly)",
        yaml_str="""\
base: google/gemma-2-2b-it
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "smollm2-135m-sft": RecipeMeta(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        task="sft",
        size="135M",
        tags=("smollm", "smollm2", "huggingface", "sft", "tiny", "edge", "mobile"),
        description="SmolLM2 135M SFT (ultra-tiny / mobile)",
        yaml_str="""\
base: HuggingFaceTB/SmolLM2-135M-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 5e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: none

output: ./output
""",
    ),
    "online-dpo-smollm2-135m": RecipeMeta(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        task="online_dpo",
        size="135M",
        tags=("smollm", "smollm2", "online_dpo", "judge", "rlhf", "tiny", "edge"),
        description="SmolLM2 135M Online DPO — on-policy generation judged by a "
        "pairwise LLM judge (point training.online_dpo_judge at a local ollama model)",
        yaml_str="""\
base: HuggingFaceTB/SmolLM2-135M-Instruct
task: online_dpo

data:
  train: ./data/prompts.jsonl
  format: auto
  max_length: 1024

training:
  # On-policy: the model generates 2 completions per prompt each step and the
  # judge picks chosen/rejected. Point online_dpo_judge at a local judge, OR set
  # reward_model instead (exactly one of the two).
  online_dpo_judge: "ollama://llama3.1"
  online_dpo_loss_type: sigmoid
  online_dpo_max_new_tokens: 64
  dpo_beta: 0.1
  epochs: 1
  lr: 5e-5
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: none
  gradient_checkpointing: true

output: ./output
""",
    ),
    "whisper-tiny-asr": RecipeMeta(
        model="openai/whisper-tiny",
        task="asr",
        size="39M",
        tags=("whisper", "asr", "speech", "audio", "tiny", "edge"),
        description="Whisper tiny (39M) ASR fine-tune with LoRA on q/v "
        "projections — fits a 4 GB GPU. Rows: {\"audio\": path, \"text\": "
        "transcript}",
        yaml_str="""\
base: openai/whisper-tiny
task: asr

data:
  train: ./data/train.jsonl
  format: asr
  # Relative audio paths resolve against audio_dir (defaults to the data dir).
  audio_dir: ./data/audio

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  asr_language: en
  asr_task: transcribe
  asr_lora: true
  lora:
    r: 16
    alpha: 32
    target_modules: [q_proj, v_proj]
  quantization: none

output: ./output
""",
    ),
    "whisper-base-asr": RecipeMeta(
        model="openai/whisper-base",
        task="asr",
        size="74M",
        tags=("whisper", "asr", "speech", "audio", "base", "edge"),
        description="Whisper base (74M) ASR fine-tune with LoRA on q/v "
        "projections — fits a 4 GB GPU",
        yaml_str="""\
base: openai/whisper-base
task: asr

data:
  train: ./data/train.jsonl
  format: asr
  audio_dir: ./data/audio

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  asr_language: en
  asr_task: transcribe
  asr_lora: true
  lora:
    r: 16
    alpha: 32
    target_modules: [q_proj, v_proj]
  quantization: none

output: ./output
""",
    ),
    "whisper-large-v3-asr": RecipeMeta(
        model="openai/whisper-large-v3",
        task="asr",
        size="1.5B",
        tags=("whisper", "asr", "speech", "audio", "large", "multi-gpu"),
        description="Whisper large-v3 (1.5B) ASR fine-tune with LoRA — needs a "
        "larger GPU (>= 16 GB); the tiny/base recipes fit a 4 GB card",
        yaml_str="""\
base: openai/whisper-large-v3
task: asr

data:
  train: ./data/train.jsonl
  format: asr
  audio_dir: ./data/audio

training:
  epochs: 2
  lr: 5e-5
  batch_size: auto
  asr_language: en
  asr_task: transcribe
  asr_lora: true
  lora:
    r: 32
    alpha: 64
    target_modules: [q_proj, v_proj]
  quantization: none

output: ./output
""",
    ),
    "smolvlm-256m-sft": RecipeMeta(
        model="HuggingFaceTB/SmolVLM-256M-Instruct",
        task="sft",
        size="256M",
        tags=("smolvlm", "vision", "multimodal", "vlm", "sft", "tiny", "edge"),
        description="SmolVLM 256M vision SFT (llava format) — a tiny VLM. "
        "SmolVLM uses an Idefics3 processor; Soup mirrors its nested tokenizer "
        "surface and performs processor-aware vision collation so image-token "
        "expansion and pixel_values reach the model (#302). target_modules are "
        "pinned to q_proj/v_proj (auto cannot infer them for Idefics3).",
        yaml_str="""\
base: HuggingFaceTB/SmolVLM-256M-Instruct
task: sft
modality: vision

data:
  train: ./data/train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 2048

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: [q_proj, v_proj]
  quantization: none

output: ./output
""",
    ),
    "smollm2-360m-sft": RecipeMeta(
        model="HuggingFaceTB/SmolLM2-360M-Instruct",
        task="sft",
        size="360M",
        tags=("smollm", "smollm2", "huggingface", "sft", "tiny", "edge", "mobile"),
        description="SmolLM2 360M SFT (tiny / mobile)",
        yaml_str="""\
base: HuggingFaceTB/SmolLM2-360M-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 5e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: none

output: ./output
""",
    ),
    "smollm2-1.7b-sft": RecipeMeta(
        model="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        task="sft",
        size="1.7B",
        tags=("smollm", "smollm2", "huggingface", "sft", "small", "edge"),
        description="SmolLM2 1.7B SFT (small / edge)",
        yaml_str="""\
base: HuggingFaceTB/SmolLM2-1.7B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 3e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 8bit

output: ./output
""",
    ),
    "smollm3-3b-sft": RecipeMeta(
        model="HuggingFaceTB/SmolLM3-3B",
        task="sft",
        size="3B",
        tags=("smollm", "smollm3", "huggingface", "sft", "small", "edge"),
        description="SmolLM3 3B SFT (small / edge)",
        yaml_str="""\
base: HuggingFaceTB/SmolLM3-3B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 3e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 8bit

output: ./output
""",
    ),
    "phi3.5-mini-sft": RecipeMeta(
        model="microsoft/Phi-3.5-mini-instruct",
        task="sft",
        size="3.8B",
        tags=("microsoft", "phi", "phi3.5", "sft", "small", "edge"),
        description="Phi-3.5-mini 3.8B SFT (small / edge)",
        yaml_str="""\
base: microsoft/Phi-3.5-mini-instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.31.0 Part E — Domain specialists (medical / code / finance / math)
    # ------------------------------------------------------------------
    "biomistral-7b-sft": RecipeMeta(
        model="BioMistral/BioMistral-7B",
        task="sft",
        size="7B",
        tags=("biomistral", "mistral", "medical", "biomedical", "sft", "domain"),
        description="BioMistral 7B medical/biomedical domain SFT",
        yaml_str="""\
base: BioMistral/BioMistral-7B
task: sft

data:
  train: ./data/medical_train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 5e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "meditron-7b-sft": RecipeMeta(
        model="epfl-llm/meditron-7b",
        task="sft",
        size="7B",
        tags=("meditron", "epfl", "medical", "clinical", "sft", "domain"),
        description="Meditron 7B medical / clinical domain SFT",
        yaml_str="""\
base: epfl-llm/meditron-7b
task: sft

data:
  train: ./data/medical_train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 5e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "codellama-70b-sft": RecipeMeta(
        model="codellama/CodeLlama-70b-Instruct-hf",
        task="sft",
        size="70B",
        tags=("codellama", "code", "sft", "domain", "large", "deepspeed"),
        description="Code Llama 70B code-specialist SFT (multi-GPU)",
        yaml_str="""\
base: codellama/CodeLlama-70b-Instruct-hf
task: sft

data:
  train: ./data/code_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "codellama-13b-sft": RecipeMeta(
        model="codellama/CodeLlama-13b-Instruct-hf",
        task="sft",
        size="13B",
        tags=("codellama", "code", "sft", "domain"),
        description="Code Llama 13B code-specialist SFT",
        yaml_str="""\
base: codellama/CodeLlama-13b-Instruct-hf
task: sft

data:
  train: ./data/code_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "magicoder-7b-sft": RecipeMeta(
        model="ise-uiuc/Magicoder-S-DS-6.7B",
        task="sft",
        size="6.7B",
        tags=("magicoder", "deepseek", "code", "sft", "domain"),
        description="Magicoder S-DS 6.7B code-specialist SFT",
        yaml_str="""\
base: ise-uiuc/Magicoder-S-DS-6.7B
task: sft

data:
  train: ./data/code_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 5e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "nemotron-4-340b-sft": RecipeMeta(
        model="nvidia/Nemotron-4-340B-Instruct",
        task="sft",
        size="340B",
        tags=("nvidia", "nemotron", "sft", "large", "domain", "deepspeed"),
        description="Nemotron-4 340B SFT (massive multi-node deployment)",
        yaml_str="""\
base: nvidia/Nemotron-4-340B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 32
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "llama2-13b-finance-sft": RecipeMeta(
        model="meta-llama/Llama-2-13b-hf",
        task="sft",
        size="13B",
        tags=("llama", "llama2", "finance", "financial", "sft", "domain"),
        description="Llama 2 13B finance-domain SFT (FinGPT-style starter recipe)",
        yaml_str="""\
base: meta-llama/Llama-2-13b-hf
task: sft

data:
  train: ./data/finance_train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "mathstral-7b-sft": RecipeMeta(
        model="mistralai/Mathstral-7B-v0.1",
        task="sft",
        size="7B",
        tags=("mistral", "mathstral", "math", "stem", "sft", "domain"),
        description="Mathstral 7B math/STEM-specialist SFT",
        yaml_str="""\
base: mistralai/Mathstral-7B-v0.1
task: sft

data:
  train: ./data/math_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 5e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.31.0 Part F — Multimodal reasoning
    # ------------------------------------------------------------------
    "llama3.2-vision-grpo": RecipeMeta(
        model="meta-llama/Llama-3.2-11B-Vision-Instruct",
        task="grpo",
        size="11B",
        tags=("llama", "vision", "multimodal", "grpo", "reasoning"),
        description="Llama 3.2 11B Vision GRPO multimodal reasoning training",
        yaml_str="""\
base: meta-llama/Llama-3.2-11B-Vision-Instruct
task: grpo
modality: vision

data:
  train: ./data/vision_reasoning_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  gradient_checkpointing: true

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.51.0 Part A — Reasoning + agent (~5 model families)
    # ------------------------------------------------------------------
    "gpt-oss-20b-sft": RecipeMeta(
        model="openai/gpt-oss-20b",
        task="sft",
        size="20B",
        tags=("gpt-oss", "openai", "reasoning", "agent"),
        description="GPT-OSS 20B SFT (reasoning_effort=medium)",
        yaml_str="""\
base: openai/gpt-oss-20b
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "gpt-oss-120b-sft": RecipeMeta(
        model="openai/gpt-oss-120b",
        task="sft",
        size="120B",
        tags=("gpt-oss", "openai", "reasoning", "large"),
        description="GPT-OSS 120B SFT (multi-GPU recommended)",
        yaml_str="""\
base: openai/gpt-oss-120b
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-5
  batch_size: 1
  gradient_accumulation_steps: 32
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "glm-4.6-sft": RecipeMeta(
        model="zai-org/GLM-4.6",
        task="sft",
        size="357B",
        tags=("glm", "zai-org", "chat", "instruction"),
        description="GLM 4.6 MoE instruction tuning with LoRA",
        yaml_str="""\
base: zai-org/GLM-4.6
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "glm-5-sft": RecipeMeta(
        model="zai-org/GLM-5",
        task="sft",
        size="754B",
        tags=("glm", "zai-org", "chat", "next-gen"),
        description="GLM 5 MoE SFT (next-gen GLM family)",
        yaml_str="""\
base: zai-org/GLM-5
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "kimi-k2-sft": RecipeMeta(
        model="moonshotai/Kimi-K2-Base",
        task="sft",
        size="N/A",
        tags=("kimi", "moonshot", "moe", "long-context"),
        description="Kimi K2 SFT: resident unsupported; guarded streaming only (see recipes use).",
        unavailable_reason=resident_kimi_k2_quantization_refusal("4bit"),
        yaml_str="""\
base: moonshotai/Kimi-K2-Base
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 2
  lr: 1e-4
  batch_size: auto
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  moe_lora: true

output: ./output
""",
    ),
    "kimi-k2-thinking-grpo": RecipeMeta(
        model="moonshotai/Kimi-K2-Thinking",
        task="grpo",
        size="N/A",
        tags=("kimi", "moonshot", "thinking", "grpo", "reasoning"),
        description="Kimi K2 Thinking GRPO: unsupported resident route; no supported route yet.",
        unavailable_reason=KIMI_K2_NO_SUPPORTED_ROUTE_REASON,
        yaml_str="""\
base: moonshotai/Kimi-K2-Thinking
task: grpo

data:
  train: ./data/reasoning_prompts.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.04
  num_generations: 4
  reward_fn: accuracy
  verifiable_domain: math

output: ./output
""",
    ),
    "minimax-m2-sft": RecipeMeta(
        model="MiniMaxAI/MiniMax-M2",
        task="sft",
        size="230B",
        tags=("minimax", "chat", "instruction"),
        description="MiniMax M2 MoE SFT instruction tuning",
        yaml_str="""\
base: MiniMaxAI/MiniMax-M2
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwq-32b-grpo": RecipeMeta(
        model="Qwen/QwQ-32B",
        task="grpo",
        size="32B",
        tags=("qwen", "qwq", "reasoning", "grpo"),
        description="QwQ 32B GRPO reasoning training",
        yaml_str="""\
base: Qwen/QwQ-32B
task: grpo

data:
  train: ./data/reasoning_prompts.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.04
  num_generations: 4
  reward_fn: accuracy
  verifiable_domain: math
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qvq-72b-sft": RecipeMeta(
        model="Qwen/QVQ-72B-Preview",
        task="sft",
        size="72B",
        tags=("qwen", "qvq", "vision", "reasoning"),
        description="QVQ 72B vision-reasoning SFT",
        yaml_str="""\
base: Qwen/QVQ-72B-Preview
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 1
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.51.0 Part B — Small / edge / specialist (~6 model families)
    # ------------------------------------------------------------------
    "granite-4-sft": RecipeMeta(
        model="ibm-granite/granite-4.0-h-tiny-base",
        task="sft",
        size="7B",
        tags=("granite", "ibm", "small", "instruction"),
        description="IBM Granite 4.0 tiny SFT",
        yaml_str="""\
base: ibm-granite/granite-4.0-h-tiny-base
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "lfm2-sft": RecipeMeta(
        model="LiquidAI/LFM2-1.2B",
        task="sft",
        size="1.2B",
        tags=("liquid", "lfm2", "small", "edge"),
        description="Liquid LFM2 1.2B SFT (edge-optimised)",
        yaml_str="""\
base: LiquidAI/LFM2-1.2B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "mistral-small-3-sft": RecipeMeta(
        model="mistralai/Mistral-Small-24B-Instruct-2501",
        task="sft",
        size="24B",
        tags=("mistral", "small", "instruction"),
        description="Mistral Small 3 24B SFT",
        yaml_str="""\
base: mistralai/Mistral-Small-24B-Instruct-2501
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "mistral-medium-3-5-sft": RecipeMeta(
        model="mistralai/Mistral-Medium-3.5-128B",
        task="sft",
        size="128B",
        tags=("mistral", "medium", "instruction", "large"),
        description="Mistral Medium 3.5 SFT",
        yaml_str="""\
base: mistralai/Mistral-Medium-3.5-128B
task: sft
modality: vision

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 2
  lr: 1e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "magistral-small-sft": RecipeMeta(
        model="mistralai/Magistral-Small",
        task="sft",
        size="24B",
        tags=("mistral", "magistral", "reasoning", "instruction"),
        description="Magistral Small reasoning SFT",
        yaml_str="""\
base: mistralai/Magistral-Small
task: sft

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "devstral-sft": RecipeMeta(
        model="mistralai/Devstral-Small-2507",
        task="sft",
        size="24B",
        tags=("mistral", "devstral", "code", "agent"),
        description="Devstral Small code/agent SFT",
        yaml_str="""\
base: mistralai/Devstral-Small-2507
task: sft

data:
  train: ./data/code_train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "ministral-sft": RecipeMeta(
        model="mistralai/Ministral-8B-Instruct-2410",
        task="sft",
        size="8B",
        tags=("mistral", "ministral", "small", "instruction"),
        description="Ministral 8B SFT",
        yaml_str="""\
base: mistralai/Ministral-8B-Instruct-2410
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "medgemma-sft": RecipeMeta(
        model="google/medgemma-4b-it",
        task="sft",
        size="4B",
        tags=("gemma", "medgemma", "medical", "domain"),
        description="MedGemma 4B medical SFT",
        yaml_str="""\
base: google/medgemma-4b-it
task: sft

data:
  train: ./data/medical_train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "embedding-gemma-sft": RecipeMeta(
        model="google/embeddinggemma-300m",
        task="embedding",
        size="300M",
        tags=("gemma", "embedding", "small", "sentence"),
        description="EmbeddingGemma 300M sentence-embedding SFT",
        yaml_str="""\
base: google/embeddinggemma-300m
task: embedding

data:
  train: ./data/embedding_train.jsonl
  format: embedding
  max_length: 512

training:
  epochs: 3
  lr: 2e-5
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 4bit
  embedding_loss: cosine

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.51.0 Part C — Vision + multimodal (~7 model families)
    # ------------------------------------------------------------------
    "llava-next-sft": RecipeMeta(
        model="llava-hf/llava-v1.6-mistral-7b-hf",
        task="sft",
        size="7B",
        tags=("llava", "llava-next", "vision", "multimodal"),
        description="LLaVA-Next 7B vision SFT",
        yaml_str="""\
base: llava-hf/llava-v1.6-mistral-7b-hf
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "internvl-3-5-sft": RecipeMeta(
        model="OpenGVLab/InternVL3_5-8B",
        task="sft",
        size="8B",
        tags=("internvl", "vision", "multimodal", "opengvlab"),
        description="InternVL 3.5 vision SFT",
        yaml_str="""\
base: OpenGVLab/InternVL3_5-8B
task: sft
modality: vision

data:
  train: ./data/vision_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "voxtral-sft": RecipeMeta(
        model="mistralai/Voxtral-Mini-3B-2507",
        task="sft",
        size="4.7B",
        tags=("mistral", "voxtral", "audio", "multimodal"),
        description="Voxtral Mini 3B audio SFT",
        yaml_str="""\
base: mistralai/Voxtral-Mini-3B-2507
task: sft
modality: audio

data:
  train: ./data/audio_train.jsonl
  format: audio
  audio_dir: ./data/audio
  max_length: 2048

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "baichuan-sft": RecipeMeta(
        model="baichuan-inc/Baichuan2-13B-Chat",
        task="sft",
        size="13B",
        tags=("baichuan", "chinese", "instruction"),
        description="Baichuan 2 13B chat SFT",
        yaml_str="""\
base: baichuan-inc/Baichuan2-13B-Chat
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  hub: modelscope

output: ./output
""",
    ),
    "qwen-image-sft": RecipeMeta(
        model="Qwen/Qwen-Image",
        task="sft",
        size="N/A",
        tags=("qwen", "image", "image-output", "multimodal"),
        description="Qwen-Image image-output multimodal SFT",
        yaml_str="""\
base: Qwen/Qwen-Image
task: sft
modality: vision

data:
  train: ./data/image_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "deepseek-ocr-sft": RecipeMeta(
        model="deepseek-ai/DeepSeek-OCR",
        task="sft",
        size="N/A",
        tags=("deepseek", "ocr", "vision", "specialised"),
        description="DeepSeek-OCR vision OCR SFT",
        yaml_str="""\
base: deepseek-ai/DeepSeek-OCR
task: sft
modality: vision

data:
  train: ./data/ocr_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "paddle-ocr-sft": RecipeMeta(
        model="PaddlePaddle/PaddleOCR-VL",
        task="sft",
        size="N/A",
        tags=("paddle", "ocr", "vision", "specialised"),
        description="Paddle-OCR-VL OCR SFT",
        yaml_str="""\
base: PaddlePaddle/PaddleOCR-VL
task: sft
modality: vision

data:
  train: ./data/ocr_train.jsonl
  format: llava
  image_dir: ./data/images
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    # ---- v0.52.0 Modality II — TTS / BitNet / classifier / distill ----
    "orpheus-tts-sft": RecipeMeta(
        model="canopylabs/orpheus-3b-0.1-ft",
        task="tts",
        size="3B",
        tags=("tts", "orpheus", "audio_out", "v0.52.0"),
        description="Orpheus emotional TTS — live (v0.71.20)",
        yaml_str="""\
base: canopylabs/orpheus-3b-0.1-ft
task: tts
modality: audio_out

data:
  train: ./data/tts_train.jsonl
  format: audio
  audio_dir: ./data/audio
  max_length: 2048

training:
  epochs: 3
  lr: 5e-5
  batch_size: auto
  tts_family: orpheus
  tts_emotion: neutral
  lora:
    r: 16
    alpha: 32
    target_modules: auto

output: ./output
""",
    ),
    "llasa-tts": RecipeMeta(
        model="HKUSTAudio/Llasa-1B",
        task="tts",
        size="1B",
        tags=("tts", "llasa", "audio_out", "v0.52.0"),
        description="Llasa-TTS — live XCodec2 encode-at-train-time path",
        yaml_str="""\
base: HKUSTAudio/Llasa-1B
task: tts
modality: audio_out

data:
  train: ./data/tts_train.jsonl
  format: audio
  audio_dir: ./data/audio
  max_length: 2048

training:
  epochs: 3
  lr: 5e-5
  batch_size: auto
  tts_family: llasa

output: ./output
""",
    ),
    "oute-tts": RecipeMeta(
        model="OuteAI/OuteTTS-0.3-500M",
        task="tts",
        size="0.5B",
        tags=("tts", "oute", "audio_out", "emotion", "v0.52.0"),
        description="OuteTTS v0.3 pre-encoded SFT; raw-audio live codec refused by upstream pin",
        yaml_str="""\
base: OuteAI/OuteTTS-0.3-500M
task: tts
modality: audio_out

data:
  train: ./data/tts_pre_encoded.jsonl
  format: chatml
  max_length: 2048

training:
  epochs: 3
  lr: 5e-5
  batch_size: auto
  tts_family: oute

output: ./output
""",
    ),
    "ra-dit-retriever": RecipeMeta(
        model="sentence-transformers/all-mpnet-base-v2",
        task="embedding",
        size="N/A",
        tags=("ra-dit", "rag", "retriever", "contrastive", "v0.62.0"),
        description=(
            "RA-DIT stage 1 (Meta 2023) — contrastive retriever training. "
            "Pairs with `ra-dit-llama3-8b` (stage 2) for the full pipeline."
        ),
        yaml_str="""\
base: sentence-transformers/all-mpnet-base-v2
task: embedding

data:
  train: ./data/triples.jsonl
  format: embedding
  max_length: 512

training:
  epochs: 1
  lr: 2e-5
  batch_size: auto
  ra_dit_stage: retriever
  embedding_loss: triplet
  embedding_margin: 0.5

output: ./output
""",
    ),
    "ra-dit-llama3-8b": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="sft",
        size="8B",
        tags=("llama", "sft", "ra-dit", "rag", "raft", "v0.62.0"),
        description=(
            "RA-DIT stage 2 (Meta 2023) — RAFT-style SFT on the generator. "
            "Pairs with `ra-dit-retriever` (stage 1). Uses RAFT data format."
        ),
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: sft

data:
  train: ./data/raft.jsonl
  format: raft
  max_length: 4096

training:
  epochs: 1
  lr: 2e-4
  batch_size: auto
  ra_dit_stage: generator
  ra_dit_retriever_model: sentence-transformers/all-mpnet-base-v2
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "raft-llama3-8b": RecipeMeta(
        model="meta-llama/Llama-3.1-8B-Instruct",
        task="sft",
        size="8B",
        tags=("llama", "sft", "raft", "rag", "v0.62.0"),
        description=(
            "RAFT (Retrieval-Augmented Fine-Tuning, Stanford 2024) — train "
            "an 8B Llama 3.1 to answer queries given a golden doc + "
            "distractor docs. Rows: {query, golden_doc, distractor_docs, "
            "answer}. Live training loop ships in v0.62.1."
        ),
        yaml_str="""\
base: meta-llama/Llama-3.1-8B-Instruct
task: sft

data:
  train: ./data/raft.jsonl
  format: raft
  max_length: 4096

training:
  epochs: 1
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    # ------------------------------------------------------------------
    # v0.71.24 — 2026 model-family expansion (catalog 116 -> 133)
    # 17 SFT recipes for the open-weight models released Feb-Jun 2026.
    # Every base repo-ID verified to resolve on Hugging Face.
    # ------------------------------------------------------------------
    "qwen3.5-0.8b-sft": RecipeMeta(
        model="Qwen/Qwen3.5-0.8B",
        task="sft",
        size="0.8B",
        tags=("qwen", "qwen3.5", "sft", "tiny", "edge", "mobile"),
        description="Qwen 3.5 0.8B SFT (Apache-2.0, tiny / mobile)",
        yaml_str="""\
base: Qwen/Qwen3.5-0.8B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 3e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.5-0.8b-dpo": RecipeMeta(
        model="Qwen/Qwen3.5-0.8B",
        task="dpo",
        size="0.8B",
        tags=("qwen", "qwen3.5", "dpo", "alignment", "preference", "tiny", "edge", "mobile"),
        description="Qwen 3.5 0.8B text DPO alignment (Apache-2.0, tiny / mobile)",
        yaml_str="""\
base: Qwen/Qwen3.5-0.8B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "qwen3.5-0.8b-grpo": RecipeMeta(
        model="Qwen/Qwen3.5-0.8B",
        task="grpo",
        size="0.8B",
        tags=("qwen", "qwen3.5", "grpo", "reasoning", "thinking", "tiny", "edge", "mobile"),
        description="Qwen 3.5 0.8B GRPO reasoning training (Apache-2.0, tiny / mobile)",
        yaml_str="""\
base: Qwen/Qwen3.5-0.8B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "qwen3.5-0.8b-pretrain": RecipeMeta(
        model="Qwen/Qwen3.5-0.8B-Base",
        task="pretrain",
        size="0.8B",
        tags=("qwen", "qwen3.5", "pretrain", "continued", "domain"),
        description="Qwen 3.5 0.8B Base continued pre-training (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-0.8B-Base
task: pretrain
modality: text

data:
  train: ./data/corpus.jsonl
  format: plaintext
  max_length: 4096

training:
  epochs: 1
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.5-2b-sft": RecipeMeta(
        model="Qwen/Qwen3.5-2B",
        task="sft",
        size="2B",
        tags=("qwen", "qwen3.5", "sft", "small", "edge"),
        description="Qwen 3.5 2B SFT (Apache-2.0, small / edge)",
        yaml_str="""\
base: Qwen/Qwen3.5-2B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 2048

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 8
    alpha: 16
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.5-2b-dpo": RecipeMeta(
        model="Qwen/Qwen3.5-2B",
        task="dpo",
        size="2B",
        tags=("qwen", "qwen3.5", "dpo", "alignment", "preference", "small", "edge"),
        description="Qwen 3.5 2B text DPO alignment (Apache-2.0, small / edge)",
        yaml_str="""\
base: Qwen/Qwen3.5-2B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "qwen3.5-2b-grpo": RecipeMeta(
        model="Qwen/Qwen3.5-2B",
        task="grpo",
        size="2B",
        tags=("qwen", "qwen3.5", "grpo", "reasoning", "thinking", "small", "edge"),
        description="Qwen 3.5 2B GRPO reasoning training (Apache-2.0, small / edge)",
        yaml_str="""\
base: Qwen/Qwen3.5-2B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "qwen3.5-2b-pretrain": RecipeMeta(
        model="Qwen/Qwen3.5-2B-Base",
        task="pretrain",
        size="2B",
        tags=("qwen", "qwen3.5", "pretrain", "continued", "domain"),
        description="Qwen 3.5 2B Base continued pre-training (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-2B-Base
task: pretrain
modality: text

data:
  train: ./data/corpus.jsonl
  format: plaintext
  max_length: 4096

training:
  epochs: 1
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.5-4b-sft": RecipeMeta(
        model="Qwen/Qwen3.5-4B",
        task="sft",
        size="4B",
        tags=("qwen", "qwen3.5", "sft", "small"),
        description="Qwen 3.5 4B SFT (Apache-2.0, 262K context)",
        yaml_str="""\
base: Qwen/Qwen3.5-4B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.5-4b-dpo": RecipeMeta(
        model="Qwen/Qwen3.5-4B",
        task="dpo",
        size="4B",
        tags=("qwen", "qwen3.5", "dpo", "alignment", "preference", "small"),
        description="Qwen 3.5 4B text DPO alignment (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-4B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "qwen3.5-4b-grpo": RecipeMeta(
        model="Qwen/Qwen3.5-4B",
        task="grpo",
        size="4B",
        tags=("qwen", "qwen3.5", "grpo", "reasoning", "thinking", "small"),
        description="Qwen 3.5 4B text GRPO reasoning training (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-4B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "qwen3.5-4b-pretrain": RecipeMeta(
        model="Qwen/Qwen3.5-4B-Base",
        task="pretrain",
        size="4B",
        tags=("qwen", "qwen3.5", "pretrain", "continued", "domain"),
        description="Qwen 3.5 4B Base continued pre-training (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-4B-Base
task: pretrain
modality: text

data:
  train: ./data/corpus.jsonl
  format: plaintext
  max_length: 4096

training:
  epochs: 1
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.5-9b-sft": RecipeMeta(
        model="Qwen/Qwen3.5-9B",
        task="sft",
        size="9B",
        tags=("qwen", "qwen3.5", "sft", "chat", "instruction"),
        description="Qwen 3.5 9B SFT (Apache-2.0, 262K context)",
        yaml_str="""\
base: Qwen/Qwen3.5-9B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.5-9b-grpo": RecipeMeta(
        model="Qwen/Qwen3.5-9B",
        task="grpo",
        size="9B",
        tags=("qwen", "qwen3.5", "grpo", "reasoning", "thinking"),
        description="Qwen 3.5 9B GRPO reasoning training (Apache-2.0, 262K context)",
        yaml_str="""\
base: Qwen/Qwen3.5-9B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "qwen3.5-9b-dpo": RecipeMeta(
        model="Qwen/Qwen3.5-9B",
        task="dpo",
        size="9B",
        tags=("qwen", "qwen3.5", "dpo", "alignment", "preference"),
        description="Qwen 3.5 9B DPO alignment (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-9B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "qwen3.5-9b-pretrain": RecipeMeta(
        model="Qwen/Qwen3.5-9B-Base",
        task="pretrain",
        size="9B",
        tags=("qwen", "qwen3.5", "pretrain", "continued", "domain"),
        description="Qwen 3.5 9B Base continued pre-training (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-9B-Base
task: pretrain
modality: text

data:
  train: ./data/corpus.jsonl
  format: plaintext
  max_length: 4096

training:
  epochs: 1
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.5-27b-sft": RecipeMeta(
        model="Qwen/Qwen3.5-27B",
        task="sft",
        size="27B",
        tags=("qwen", "qwen3.5", "sft", "large", "deepspeed"),
        description="Qwen 3.5 27B SFT (Apache-2.0) with DeepSpeed ZeRO-2",
        yaml_str="""\
base: Qwen/Qwen3.5-27B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.5-27b-dpo": RecipeMeta(
        model="Qwen/Qwen3.5-27B",
        task="dpo",
        size="27B",
        tags=("qwen", "qwen3.5", "dpo", "alignment", "preference", "large"),
        description="Qwen 3.5 27B text DPO alignment (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-27B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "qwen3.5-27b-grpo": RecipeMeta(
        model="Qwen/Qwen3.5-27B",
        task="grpo",
        size="27B",
        tags=("qwen", "qwen3.5", "grpo", "reasoning", "thinking", "large"),
        description="Qwen 3.5 27B text GRPO reasoning training (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-27B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "qwen3.5-35b-a3b-sft": RecipeMeta(
        model="Qwen/Qwen3.5-35B-A3B",
        task="sft",
        size="35B",
        tags=("qwen", "qwen3.5", "sft", "moe", "mixture-of-experts"),
        description="Qwen 3.5 35B-A3B MoE SFT (Apache-2.0, 3B active)",
        yaml_str="""\
base: Qwen/Qwen3.5-35B-A3B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01

output: ./output
""",
    ),
    "qwen3.5-35b-a3b-dpo": RecipeMeta(
        model="Qwen/Qwen3.5-35B-A3B",
        task="dpo",
        size="35B",
        tags=("qwen", "qwen3.5", "dpo", "alignment", "preference", "moe", "mixture-of-experts"),
        description="Qwen 3.5 35B-A3B MoE DPO alignment (Apache-2.0, 3B active)",
        yaml_str="""\
base: Qwen/Qwen3.5-35B-A3B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1
  moe_lora: true
  moe_aux_loss_coeff: 0.01

output: ./output
""",
    ),
    "qwen3.5-35b-a3b-grpo": RecipeMeta(
        model="Qwen/Qwen3.5-35B-A3B",
        task="grpo",
        size="35B",
        tags=(
            "qwen",
            "qwen3.5",
            "grpo",
            "reasoning",
            "moe",
            "mixture-of-experts",
        ),
        description="Qwen 3.5 35B-A3B MoE GRPO reasoning (Apache-2.0, 3B active)",
        yaml_str="""\
base: Qwen/Qwen3.5-35B-A3B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen3.5-35b-a3b-pretrain": RecipeMeta(
        model="Qwen/Qwen3.5-35B-A3B-Base",
        task="pretrain",
        size="35B",
        tags=("qwen", "qwen3.5", "pretrain", "continued", "domain", "moe", "mixture-of-experts"),
        description=(
            "Qwen 3.5 35B-A3B Base MoE continued pre-training (Apache-2.0, 3B active)"
        ),
        yaml_str="""\
base: Qwen/Qwen3.5-35B-A3B-Base
task: pretrain
modality: text

data:
  train: ./data/corpus.jsonl
  format: plaintext
  max_length: 4096

training:
  epochs: 1
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  moe_lora: true

output: ./output
""",
    ),
    "qwen3.5-122b-a10b-sft": RecipeMeta(
        model="Qwen/Qwen3.5-122B-A10B",
        task="sft",
        size="122B",
        tags=("qwen", "qwen3.5", "sft", "moe", "large", "multi-gpu"),
        description=(
            "Qwen 3.5 122B-A10B MoE SFT (Apache-2.0, 10B active). "
            "Multi-GPU recommended (8 x A100/H100 80GB)."
        ),
        yaml_str="""\
base: Qwen/Qwen3.5-122B-A10B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen3.5-122b-a10b-dpo": RecipeMeta(
        model="Qwen/Qwen3.5-122B-A10B",
        task="dpo",
        size="122B",
        tags=(
            "qwen", "qwen3.5", "dpo", "alignment", "preference", "moe", "large", "multi-gpu",
        ),
        description=(
            "Qwen 3.5 122B-A10B MoE DPO alignment (Apache-2.0, 10B active). "
            "Inherited starting settings; multi-GPU memory fit is unverified."
        ),
        yaml_str="""\
base: Qwen/Qwen3.5-122B-A10B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1
  moe_lora: true
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen3.5-122b-a10b-grpo": RecipeMeta(
        model="Qwen/Qwen3.5-122B-A10B",
        task="grpo",
        size="122B",
        tags=("qwen", "qwen3.5", "grpo", "reasoning", "moe", "large", "multi-gpu"),
        description=(
            "Qwen 3.5 122B-A10B text MoE GRPO (Apache-2.0, 10B active). "
            "Untuned multi-GPU starting configuration; memory fit is unverified."
        ),
        yaml_str="""\
base: Qwen/Qwen3.5-122B-A10B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen3.5-397b-a17b-sft": RecipeMeta(
        model="Qwen/Qwen3.5-397B-A17B",
        task="sft",
        size="397B",
        tags=("qwen", "qwen3.5", "sft", "moe", "large", "multi-gpu"),
        description=(
            "Qwen 3.5 397B-A17B flagship MoE SFT (Apache-2.0, 17B active). "
            "Requires multi-node DeepSpeed / FSDP."
        ),
        yaml_str="""\
base: Qwen/Qwen3.5-397B-A17B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 32
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen3.5-397b-a17b-dpo": RecipeMeta(
        model="Qwen/Qwen3.5-397B-A17B",
        task="dpo",
        size="397B",
        tags=("qwen", "qwen3.5", "dpo", "alignment", "preference", "moe", "large", "multi-gpu"),
        description="Qwen 3.5 397B-A17B text MoE DPO starting configuration (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.5-397B-A17B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 32
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  dpo_beta: 0.1
  moe_lora: true

output: ./output
""",
    ),
    "qwen3.5-397b-a17b-grpo": RecipeMeta(
        model="Qwen/Qwen3.5-397B-A17B",
        task="grpo",
        size="397B",
        tags=("qwen", "qwen3.5", "grpo", "reasoning", "moe", "large", "multi-gpu"),
        description=(
            "Qwen 3.5 397B-A17B text MoE GRPO (Apache-2.0, 17B active). "
            "Untuned multi-node starting configuration; memory fit is unverified."
        ),
        yaml_str="""\
base: Qwen/Qwen3.5-397B-A17B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 32
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen3.6-27b-sft": RecipeMeta(
        model="Qwen/Qwen3.6-27B",
        task="sft",
        size="27B",
        tags=("qwen", "qwen3.6", "sft", "large", "deepspeed"),
        description="Qwen 3.6 27B SFT (Apache-2.0) with DeepSpeed ZeRO-2",
        yaml_str="""\
base: Qwen/Qwen3.6-27B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.6-27b-dpo": RecipeMeta(
        model="Qwen/Qwen3.6-27B",
        task="dpo",
        size="27B",
        tags=("qwen", "qwen3.6", "dpo", "alignment", "preference", "large", "deepspeed"),
        description="Qwen 3.6 27B DPO alignment (Apache-2.0) with DeepSpeed ZeRO-2",
        yaml_str="""\
base: Qwen/Qwen3.6-27B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "qwen3.6-27b-grpo": RecipeMeta(
        model="Qwen/Qwen3.6-27B",
        task="grpo",
        size="27B",
        tags=("qwen", "qwen3.6", "grpo", "reasoning", "thinking", "large", "deepspeed"),
        description="Qwen 3.6 27B GRPO reasoning training (Apache-2.0) with DeepSpeed ZeRO-2",
        yaml_str="""\
base: Qwen/Qwen3.6-27B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "qwen3.6-35b-a3b-sft": RecipeMeta(
        model="Qwen/Qwen3.6-35B-A3B",
        task="sft",
        size="35B",
        tags=("qwen", "qwen3.6", "sft", "moe", "mixture-of-experts"),
        description="Qwen 3.6 35B-A3B MoE SFT (Apache-2.0, 3B active)",
        yaml_str="""\
base: Qwen/Qwen3.6-35B-A3B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01

output: ./output
""",
    ),
    "qwen3.6-35b-a3b-dpo": RecipeMeta(
        model="Qwen/Qwen3.6-35B-A3B",
        task="dpo",
        size="35B",
        tags=("qwen", "qwen3.6", "dpo", "alignment", "preference", "moe", "mixture-of-experts"),
        description="Qwen 3.6 35B-A3B MoE DPO alignment (Apache-2.0, 3B active)",
        yaml_str="""\
base: Qwen/Qwen3.6-35B-A3B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1
  moe_lora: true
  moe_aux_loss_coeff: 0.01

output: ./output
""",
    ),
    "qwen3.6-35b-a3b-grpo": RecipeMeta(
        model="Qwen/Qwen3.6-35B-A3B",
        task="grpo",
        size="35B",
        tags=("qwen", "qwen3.6", "grpo", "reasoning", "moe", "mixture-of-experts", "thinking"),
        description="Qwen 3.6 35B-A3B MoE GRPO reasoning training (Apache-2.0, 3B active)",
        yaml_str="""\
base: Qwen/Qwen3.6-35B-A3B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen3.8-27b-sft": RecipeMeta(
        model="Qwen/Qwen3.8-27B",
        task="sft",
        size="27B",
        tags=("qwen", "qwen3.8", "sft", "text", "large", "deepspeed"),
        description="Qwen 3.8 27B text-only SFT (Apache-2.0) with DeepSpeed ZeRO-2",
        yaml_str="""\
base: Qwen/Qwen3.8-27B
task: sft
modality: text

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen3.8-27b-dpo": RecipeMeta(
        model="Qwen/Qwen3.8-27B",
        task="dpo",
        size="27B",
        tags=("qwen", "qwen3.8", "dpo", "alignment", "preference", "text", "large"),
        description="Qwen 3.8 27B text DPO alignment (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.8-27B
task: dpo
modality: text

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "qwen3.8-27b-grpo": RecipeMeta(
        model="Qwen/Qwen3.8-27B",
        task="grpo",
        size="27B",
        tags=("qwen", "qwen3.8", "grpo", "reasoning", "thinking", "text", "large"),
        description="Qwen 3.8 27B text GRPO reasoning training (Apache-2.0)",
        yaml_str="""\
base: Qwen/Qwen3.8-27B
task: grpo
modality: text

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-5
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy

output: ./output
""",
    ),
    "deepseek-v4-flash-sft": RecipeMeta(
        model="deepseek-ai/DeepSeek-V4-Flash",
        task="sft",
        size="N/A",
        tags=("deepseek", "deepseek-v4", "sft", "moe", "mixture-of-experts"),
        description="DeepSeek V4 Flash MoE SFT (MIT, efficiency-tier)",
        yaml_str="""\
base: deepseek-ai/DeepSeek-V4-Flash
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01

output: ./output
""",
    ),
    "deepseek-v4-flash-grpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-V4-Flash",
        task="grpo",
        size="N/A",
        tags=("deepseek", "deepseek-v4", "grpo", "reasoning", "moe"),
        description="DeepSeek V4 Flash MoE GRPO reasoning training (MIT, efficiency-tier)",
        yaml_str="""\
base: deepseek-ai/DeepSeek-V4-Flash
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  moe_lora: true
  gradient_checkpointing: true

output: ./output
""",
    ),
    "deepseek-v4-flash-dpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-V4-Flash",
        task="dpo",
        size="N/A",
        tags=(
            "deepseek",
            "deepseek-v4",
            "dpo",
            "alignment",
            "preference",
            "moe",
            "mixture-of-experts",
        ),
        description="DeepSeek V4 Flash MoE DPO alignment (MIT, efficiency-tier)",
        yaml_str="""\
base: deepseek-ai/DeepSeek-V4-Flash
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  gradient_accumulation_steps: 8
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1
  moe_lora: true
  moe_aux_loss_coeff: 0.01

output: ./output
""",
    ),
    "deepseek-v4-pro-sft": RecipeMeta(
        model="deepseek-ai/DeepSeek-V4-Pro",
        task="sft",
        size="N/A",
        tags=("deepseek", "deepseek-v4", "sft", "moe", "large", "multi-gpu"),
        description=(
            "DeepSeek V4 Pro flagship MoE SFT (MIT, 1.6T-class). "
            "Requires multi-node DeepSpeed."
        ),
        yaml_str="""\
base: deepseek-ai/DeepSeek-V4-Pro
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 32
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "deepseek-v4-pro-dpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-V4-Pro",
        task="dpo",
        size="N/A",
        tags=(
            "deepseek",
            "deepseek-v4",
            "dpo",
            "alignment",
            "preference",
            "moe",
            "large",
            "multi-gpu",
        ),
        description=(
            "DeepSeek V4 Pro flagship MoE DPO alignment (MIT, 1.6T-class). "
            "Requires multi-node DeepSpeed."
        ),
        yaml_str="""\
base: deepseek-ai/DeepSeek-V4-Pro
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 32
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "deepseek-v4-pro-grpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-V4-Pro",
        task="grpo",
        size="N/A",
        tags=("deepseek", "deepseek-v4", "grpo", "reasoning", "moe", "large", "multi-gpu"),
        description=(
            "DeepSeek V4 Pro flagship MoE GRPO reasoning training (MIT, 1.6T-class). "
            "Requires multi-node DeepSpeed."
        ),
        yaml_str="""\
base: deepseek-ai/DeepSeek-V4-Pro
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "glm-5.1-sft": RecipeMeta(
        model="zai-org/GLM-5.1",
        task="sft",
        size="754B",
        tags=("glm", "zai-org", "sft", "moe", "large", "multi-gpu"),
        description=(
            "GLM 5.1 MoE SFT (MIT, 754B). Multi-GPU / multi-node recommended."
        ),
        yaml_str="""\
base: zai-org/GLM-5.1
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 1
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "glm-5-dpo": RecipeMeta(
        model="zai-org/GLM-5",
        task="dpo",
        size="744B",
        tags=("glm", "zai-org", "dpo", "alignment", "preference", "moe", "large", "multi-gpu"),
        description="Text DPO for the original GLM-5 (744B MoE, MIT), using GLM-5.1 DPO settings.",
        yaml_str="""\
# Model config checked at Hub revision c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2.
base: zai-org/GLM-5
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 8192

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0
    r: 32
    alpha: 64
    target_modules: auto
  # The fused routed-expert weights stay floating point (see docs/models.md).
  quantization: 4bit
  dpo_beta: 0.1
  moe_lora: true
  gradient_checkpointing: true

output: ./output
""",
    ),
    "glm-5.1-dpo": RecipeMeta(
        model="zai-org/GLM-5.1",
        task="dpo",
        size="754B",
        tags=("glm", "zai-org", "dpo", "alignment", "preference", "moe", "large", "multi-gpu"),
        description=(
            "GLM 5.1 MoE DPO alignment (MIT, 754B). Multi-GPU / multi-node recommended."
        ),
        yaml_str="""\
base: zai-org/GLM-5.1
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 8192

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "glm-5-grpo": RecipeMeta(
        model="zai-org/GLM-5",
        task="grpo",
        size="744B",
        tags=("glm", "zai-org", "grpo", "reasoning", "moe", "large", "multi-gpu"),
        description=(
            "GLM-5 MoE GRPO reasoning (MIT, 744B), using the GLM-5.1 recipe settings. "
            "Multi-GPU / multi-node recommended."
        ),
        yaml_str="""\
base: zai-org/GLM-5
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "glm-5.1-grpo": RecipeMeta(
        model="zai-org/GLM-5.1",
        task="grpo",
        size="754B",
        tags=("glm", "zai-org", "grpo", "reasoning", "moe", "large", "multi-gpu"),
        description=(
            "GLM 5.1 MoE GRPO reasoning training (MIT, 754B). "
            "Multi-GPU / multi-node recommended."
        ),
        yaml_str="""\
base: zai-org/GLM-5.1
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "kimi-k2.5-sft": RecipeMeta(
        model="moonshotai/Kimi-K2.5",
        task="sft",
        size="1T",
        tags=("kimi", "moonshot", "sft", "moe", "large", "multi-gpu"),
        description=(
            "Kimi K2.5 MoE SFT (Modified MIT, ~1T / 32B active). "
            "Requires multi-node DeepSpeed."
        ),
        yaml_str="""\
base: moonshotai/Kimi-K2.5
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 1
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "kimi-k2.5-dpo": RecipeMeta(
        model="moonshotai/Kimi-K2.5",
        task="dpo",
        size="1T",
        tags=("kimi", "moonshot", "dpo", "alignment", "preference", "moe", "large", "multi-gpu"),
        description=(
            "Kimi K2.5 MoE DPO alignment (Modified MIT, ~1T / 32B active). "
            "Requires multi-node DeepSpeed."
        ),
        yaml_str="""\
base: moonshotai/Kimi-K2.5
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 8192

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "kimi-k2.5-grpo": RecipeMeta(
        model="moonshotai/Kimi-K2.5",
        task="grpo",
        size="1T",
        tags=("kimi", "moonshot", "grpo", "reasoning", "moe", "large", "multi-gpu"),
        description=(
            "Kimi K2.5 MoE GRPO reasoning (Modified MIT, ~1T / 32B active). "
            "Requires multi-node DeepSpeed."
        ),
        yaml_str="""\
base: moonshotai/Kimi-K2.5
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  moe_lora: true
  gradient_checkpointing: true

output: ./output
""",
    ),
    "kimi-k2.6-sft": RecipeMeta(
        model="moonshotai/Kimi-K2.6",
        task="sft",
        size="1T",
        tags=("kimi", "moonshot", "sft", "moe", "large", "multi-gpu"),
        description=(
            "Kimi K2.6 MoE SFT (Modified MIT, ~1T / 32B active). "
            "Requires multi-node DeepSpeed."
        ),
        yaml_str="""\
base: moonshotai/Kimi-K2.6
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 32
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "kimi-k2.6-grpo": RecipeMeta(
        model="moonshotai/Kimi-K2.6",
        task="grpo",
        size="1T",
        tags=("kimi", "moonshot", "grpo", "reasoning", "moe", "large", "multi-gpu"),
        description=(
            "Kimi K2.6 MoE GRPO reasoning (Modified MIT, ~1T / 32B active). "
            "Requires multi-node DeepSpeed."
        ),
        yaml_str="""\
base: moonshotai/Kimi-K2.6
task: grpo

data:
  train: ./data/reasoning_train.jsonl
  format: auto
  max_length: 8192

training:
  epochs: 3
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  grpo_beta: 0.1
  num_generations: 4
  reward_fn: accuracy
  moe_lora: true
  gradient_checkpointing: true

output: ./output
""",
    ),
    "kimi-k2.6-dpo": RecipeMeta(
        model="moonshotai/Kimi-K2.6",
        task="dpo",
        size="1T",
        tags=("kimi", "moonshot", "dpo", "alignment", "preference", "moe", "large", "multi-gpu"),
        description=(
            "Kimi K2.6 MoE DPO alignment (Modified MIT, ~1T / 32B active). "
            "Requires multi-node DeepSpeed."
        ),
        yaml_str="""\
base: moonshotai/Kimi-K2.6
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 8192

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # peft's ParamWrapper refuses dropout on fused MoE experts (#798)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1
  moe_lora: true
  moe_aux_loss_coeff: 0.01
  gradient_checkpointing: true

output: ./output
""",
    ),
    "minimax-m3-sft": RecipeMeta(
        model="MiniMaxAI/MiniMax-M3",
        task="sft",
        size="428B",
        tags=("minimax", "sft", "moe", "large", "multi-gpu"),
        description=(
            "MiniMax M3 MoE SFT (428B / 23B active). MiniMax Community License "
            "- commercial use requires a separate agreement. Multi-GPU recommended. "
            "Loads through the vision path, whose processor is custom code: run "
            "soup train --trust-remote-code."
        ),
        yaml_str="""\
base: MiniMaxAI/MiniMax-M3
task: sft
# A vision-language checkpoint (minimax_m3_vl): only the image-text class builds
# it. target_modules: auto attaches to the language tower alone (#1102), so the
# fine-tune stays textual (#1145). The vision collator supervises every token,
# prompt included: train_on_responses_only is not applied on this path (#1156).
modality: vision

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 1
  lr: 1e-5
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # kept from the moe_lora version; this recipe now targets no experts (#1145)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "minimax-m3-dpo": RecipeMeta(
        model="MiniMaxAI/MiniMax-M3",
        task="dpo",
        size="428B",
        tags=("minimax", "dpo", "alignment", "preference", "moe", "large", "multi-gpu"),
        description=(
            "MiniMax M3 MoE DPO alignment (428B / 23B active). MiniMax Community License "
            "- commercial use requires a separate agreement. Multi-GPU recommended. "
            "Loads through the vision path, whose processor is custom code: run "
            "soup train --trust-remote-code."
        ),
        yaml_str="""\
base: MiniMaxAI/MiniMax-M3
task: dpo
# A vision-language checkpoint (minimax_m3_vl): DPO builds it through the
# image-text class since #1393. target_modules: auto attaches to the language
# tower alone (#1102), so the preference tune stays textual: rows are text-only
# prompt / chosen / rejected, tokenized through the processor.
modality: vision

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 1
  lr: 5e-6
  batch_size: 1
  gradient_accumulation_steps: 16
  lora:
    dropout: 0.0        # as minimax-m3-sft; no moe_lora, the minimax experts take none (#1145)
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1
  gradient_checkpointing: true

output: ./output
""",
    ),
    # v0.71.30 — bundled openenv rollout envs (out-of-the-box GRPO).
    "grpo-env-calculator": RecipeMeta(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        task="grpo",
        size="135M",
        tags=("grpo", "openenv", "rollout", "calculator", "reasoning"),
        description="SmolLM2-135M GRPO on the bundled calculator env (openenv rollout)",
        yaml_str="""\
base: HuggingFaceTB/SmolLM2-135M-Instruct
task: grpo

data:
  train: ./data/seed_prompts.jsonl
  format: auto
  max_length: 512

training:
  epochs: 1
  lr: 1e-6
  batch_size: 4
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  gradient_checkpointing: true
  grpo_beta: 0.04
  num_generations: 4
  reward_fn: verifiable
  verifiable_domain: math
  rollout_backend: openenv
  rollout_func: soup_cli.envs.calculator:rollout

output: ./output
""",
    ),
    "grpo-env-retrieval-qa": RecipeMeta(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        task="grpo",
        size="135M",
        tags=("grpo", "openenv", "rollout", "retrieval", "qa"),
        description="SmolLM2-135M GRPO on the bundled retrieval-QA env (openenv rollout)",
        yaml_str="""\
base: HuggingFaceTB/SmolLM2-135M-Instruct
task: grpo

data:
  train: ./data/seed_prompts.jsonl
  format: auto
  max_length: 512

training:
  epochs: 1
  lr: 1e-6
  batch_size: 4
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  gradient_checkpointing: true
  grpo_beta: 0.04
  num_generations: 4
  reward_fn: accuracy
  rollout_backend: openenv
  rollout_func: soup_cli.envs.retrieval_qa:rollout

output: ./output
""",
    ),
    "grpo-env-guess-number": RecipeMeta(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        task="grpo",
        size="135M",
        tags=("grpo", "openenv", "rollout", "deduction", "game"),
        description="SmolLM2-135M GRPO on the bundled number-deduction env (openenv rollout)",
        yaml_str="""\
base: HuggingFaceTB/SmolLM2-135M-Instruct
task: grpo

data:
  train: ./data/seed_prompts.jsonl
  format: auto
  max_length: 512

training:
  epochs: 1
  lr: 1e-6
  batch_size: 4
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  gradient_checkpointing: true
  grpo_beta: 0.04
  num_generations: 4
  reward_fn: verifiable
  verifiable_domain: math
  rollout_backend: openenv
  rollout_func: soup_cli.envs.guess_number:rollout

output: ./output
""",
    ),
    "qwen2.5-coder-1.5b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        task="sft",
        size="1.5B",
        tags=("qwen", "qwen2.5", "coder", "code", "sft"),
        description="Qwen 2.5 Coder 1.5B instruction tuning with LoRA",
        yaml_str="""\
base: Qwen/Qwen2.5-Coder-1.5B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen2.5-coder-14b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-Coder-14B-Instruct",
        task="sft",
        size="14B",
        tags=("qwen", "qwen2.5", "coder", "code", "sft"),
        description="Qwen 2.5 Coder 14B instruction tuning with LoRA",
        yaml_str="""\
base: Qwen/Qwen2.5-Coder-14B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen2.5-coder-32b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-Coder-32B-Instruct",
        task="sft",
        size="32B",
        tags=("qwen", "qwen2.5", "coder", "code", "sft"),
        description="Qwen 2.5 Coder 32B instruction tuning with LoRA",
        yaml_str="""\
base: Qwen/Qwen2.5-Coder-32B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 1e-4
  batch_size: auto
  lora:
    r: 32
    alpha: 64
    target_modules: auto
  quantization: 4bit
  gradient_checkpointing: true

output: ./output
""",
    ),
    "qwen2.5-math-1.5b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-Math-1.5B-Instruct",
        task="sft",
        size="1.5B",
        tags=("qwen", "qwen2.5", "math", "reasoning", "sft"),
        description="Qwen 2.5 Math 1.5B instruction tuning with LoRA",
        yaml_str="""\
base: Qwen/Qwen2.5-Math-1.5B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "qwen2.5-math-7b-sft": RecipeMeta(
        model="Qwen/Qwen2.5-Math-7B-Instruct",
        task="sft",
        size="7B",
        tags=("qwen", "qwen2.5", "math", "reasoning", "sft"),
        description="Qwen 2.5 Math 7B instruction tuning with LoRA",
        yaml_str="""\
base: Qwen/Qwen2.5-Math-7B-Instruct
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "deepseek-r1-distill-qwen-1.5b-sft": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        task="sft",
        size="1.5B",
        tags=("deepseek", "r1", "distill", "sft", "reasoning"),
        description="DeepSeek-R1-Distill Qwen 1.5B reasoning SFT",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "deepseek-r1-distill-qwen-7b-sft": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        task="sft",
        size="7B",
        tags=("deepseek", "r1", "distill", "sft", "reasoning"),
        description="DeepSeek-R1-Distill Qwen 7B reasoning SFT",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "deepseek-r1-distill-llama-8b-sft": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        task="sft",
        size="8B",
        tags=("deepseek", "r1", "distill", "sft", "reasoning"),
        description="DeepSeek-R1-Distill Llama 8B reasoning SFT",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Llama-8B
task: sft

data:
  train: ./data/train.jsonl
  format: auto
  max_length: 4096

training:
  epochs: 3
  lr: 2e-4
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit

output: ./output
""",
    ),
    "deepseek-r1-distill-qwen-1.5b-dpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        task="dpo",
        size="1.5B",
        tags=("deepseek", "r1", "distill", "dpo", "reasoning"),
        description="DeepSeek-R1-Distill Qwen 1.5B DPO alignment",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "deepseek-r1-distill-qwen-7b-dpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        task="dpo",
        size="7B",
        tags=("deepseek", "r1", "distill", "dpo", "reasoning"),
        description="DeepSeek-R1-Distill Qwen 7B DPO alignment",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
    "deepseek-r1-distill-llama-8b-dpo": RecipeMeta(
        model="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        task="dpo",
        size="8B",
        tags=("deepseek", "r1", "distill", "dpo", "reasoning"),
        description="DeepSeek-R1-Distill Llama 8B DPO alignment",
        yaml_str="""\
base: deepseek-ai/DeepSeek-R1-Distill-Llama-8B
task: dpo

data:
  train: ./data/preference_train.jsonl
  format: dpo
  max_length: 4096

training:
  epochs: 3
  lr: 5e-6
  batch_size: auto
  lora:
    r: 16
    alpha: 32
    target_modules: auto
  quantization: 4bit
  dpo_beta: 0.1

output: ./output
""",
    ),
}
