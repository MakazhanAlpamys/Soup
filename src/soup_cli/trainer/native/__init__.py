"""Soup-owned plain-PyTorch training loop for text SFT (#3520).

Hugging Face stays for artifacts (model, tokenizer, PEFT adapter); control
flow lives here. Nothing in this package imports ``transformers.Trainer``,
``trl`` or ``accelerate``, and heavy dependencies are imported inside
functions, so importing the package is cheap.

Modules:

``optim``
    Optimizer, LR scheduler, warmup-step and step-count arithmetic matching
    ``transformers.Trainer`` (checked against transformers 5.24.1).
``data``
    Collator, epoch-seeded sampler, dataloader and accumulation windows
    matching the TRL ``SFTTrainer`` batch stream (checked against trl 0.29.1,
    transformers 5.24.1, accelerate as shipped with them).
``contract``
    The roles the loop talks to: task, step executor, event sink, checkpointer,
    and the resume point.
``executor``
    Default step executor: one forward and backward per micro-batch.
``sft_task``
    Text SFT loss and divisor.
``loop``
    The training loop, including resume after a checkpoint.
``checkpoint``
    ``checkpoint-N`` directories in the Hugging Face layout: writing, rotation,
    reading, and restoring adapter, optimizer, scheduler, RNG and data position
    (checked against transformers 5.24.1, peft 0.22.0).
"""
