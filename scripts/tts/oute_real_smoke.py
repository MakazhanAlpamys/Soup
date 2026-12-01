"""Real Oute preprocessing, ChatML serialization, and one-token CE smoke test."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

MODEL = "OuteAI/OuteTTS-0.3-500M"
TEMPLATE = (
    "{% for message in messages %}"
    "{% generation %}{{ message['content'] }}{% endgeneration %}"
    "{% endfor %}"
)
CLIP_URL = (
    "https://huggingface.co/datasets/bezzam/audio_samples/resolve/main/"
    "librispeech_mr_quilter.wav"
)
TRANSCRIPT = "Mr. Quilter is the apostle of the middle classes."


def main() -> None:
    import soundfile as sf
    import torch
    import torchaudio
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from soup_cli.utils.oute_preprocess import _load_components, prepare_oute_row

    # The fallback is only for local Windows hosts without TorchCodec's FFmpeg
    # DLLs; leave the competition/Linux torchaudio decoder untouched.
    use_torchcodec = os.environ.get("TORCHAUDIO_USE_TORCHCODEC", "").lower()
    if os.name == "nt" and use_torchcodec not in {"1", "true", "yes"}:
        def load_wav(path):
            samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            return torch.from_numpy(samples.T.copy()), sample_rate

        torchaudio.load = load_wav

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    with tempfile.TemporaryDirectory(prefix="soup-265-oute-") as tmp:
        clip = Path(tmp) / "sample.wav"
        urllib.request.urlretrieve(CLIP_URL, clip)
        components = _load_components(device=device)
        row = prepare_oute_row(
            str(clip), TRANSCRIPT,
            aligner=components[0], text_processor=components[1],
            prompt_processor=components[2], audio_codec=components[3],
        )

        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        tokenizer.chat_template = TEMPLATE
        rendered = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=False
        )
        if rendered != row["messages"][0]["content"]:
            raise AssertionError("ChatML pass-through template changed Oute prompt")
        batch = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=False,
            return_assistant_tokens_mask=True,
            return_dict=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        assistant_mask = torch.as_tensor(batch["assistant_masks"], dtype=torch.bool)
        labels[~assistant_mask] = -100
        if not assistant_mask.any():
            raise AssertionError("Oute prompt has no assistant target tokens")

        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
        batch = {key: value.to(device) for key, value in batch.items() if key != "assistant_masks"}
        with torch.inference_mode():
            output = model(**batch, labels=labels.to(device))
        if not torch.isfinite(output.loss):
            raise AssertionError("Causal-LM cross entropy is not finite")

        result = {
            "status": "PASS",
            "device": device,
            "model": MODEL,
            "transformers": __import__("transformers").__version__,
            "clip_seconds": 5.855,
            "prepared_words": len(TRANSCRIPT.split()),
            "serialized_prompt_exact": True,
            "input_tokens": int(batch["input_ids"].shape[-1]),
            "assistant_target_tokens": int(assistant_mask.sum()),
            "one_batch_causal_lm_ce": float(output.loss.detach().cpu()),
            "cuda_peak_memory_bytes": (
                torch.cuda.max_memory_allocated() if device == "cuda" else 0
            ),
        }
        print(json.dumps(result, indent=2))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
