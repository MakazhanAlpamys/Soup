"""Offline OuteTTS v0.3 audio-to-ChatML preparation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def _validate_alignment(
    aligned: list[dict[str, Any]], expected_words: list[str], total_samples: int
) -> None:
    """Refuse missing, reordered, empty, or out-of-clip Oute word spans."""
    found = [str(item.get("word", "")).strip() for item in aligned]
    if found != expected_words:
        raise ValueError(
            "Oute word mismatch; refusing to create a misaligned training row: "
            f"expected {expected_words!r}, received {found!r}"
        )
    previous_start = -1
    previous_end = 0
    for index, item in enumerate(aligned):
        start = int(item["x0"])
        end = int(item["x1"])
        if not 0 <= start < end <= total_samples:
            raise ValueError(f"Invalid word span at index {index}: {start}..{end}")
        if start <= previous_start or start < previous_end:
            raise ValueError(f"Non-monotonic or overlapping word span at index {index}")
        audio = item.get("audio")
        if audio is None or audio.ndim != 2 or audio.shape[-1] <= 0:
            raise ValueError(f"Empty aligned audio at index {index}")
        previous_start, previous_end = start, end


def prepare_oute_row(
    audio_path: str | os.PathLike[str],
    transcript: str,
    *,
    aligner: Any,
    text_processor: Any,
    prompt_processor: Any,
    audio_codec: Any,
) -> dict[str, Any]:
    """Prepare one row with Oute's own v2 aligner, codec, and prompt builder."""
    aligned, processed = align_oute_words(
        audio_path,
        transcript,
        aligner=aligner,
        text_processor=text_processor,
    )
    words = encode_oute_words(
        aligned,
        processed,
        audio_codec=audio_codec,
        sample_rate=aligner.sample_rate,
    )
    return serialize_oute_prompt(
        transcript, words, prompt_processor=prompt_processor
    )


def align_oute_words(
    audio_path: str | os.PathLike[str],
    transcript: str,
    *,
    aligner: Any,
    text_processor: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize and CTC-align a clip, refusing any invalid word alignment."""
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("transcript must be a non-empty string")
    from soup_cli.utils.tts_codec import validate_audio_path

    path = validate_audio_path(audio_path)

    processed = text_processor.process_text(transcript)
    expected_words = [str(item["word"]) for item in processed]
    if not expected_words:
        raise ValueError("Oute text normalization produced no words")

    aligned = aligner.align(path, transcript)
    import torchaudio

    waveform, sample_rate = torchaudio.load(path)
    if sample_rate != aligner.sample_rate:
        waveform = torchaudio.functional.resample(
            waveform, orig_freq=sample_rate, new_freq=aligner.sample_rate
        )
    _validate_alignment(aligned, expected_words, waveform.shape[-1])
    return aligned, processed


def encode_oute_words(
    aligned: list[dict[str, Any]],
    processed: list[dict[str, Any]],
    *,
    audio_codec: Any,
    sample_rate: int,
) -> list[dict[str, Any]]:
    """Encode validated Oute word spans with its upstream 75-token/s codec."""
    import torch

    # Oute concatenates chunks from each CTC x0 to the next x0 (last through x1).
    audio = torch.cat([item["audio"] for item in aligned], dim=1)
    encoded_audio = audio_codec.convert_audio_tensor(
        audio=audio, sr=sample_rate
    ).to(audio_codec.device)
    encoded = audio_codec.encode(encoded_audio)
    values = encoded[0][0].detach().cpu().tolist()

    words: list[dict[str, Any]] = []
    token_start = 0
    for item, word in zip(aligned, processed, strict=True):
        # It assigns codec frames through each word's CTC x1, including gaps.
        token_end = min(len(values), round(item["x1"] / sample_rate * 75))
        word_codes = values[token_start:token_end]
        token_start = token_end
        if not word_codes:
            word_codes = [1]
        entry = dict(word)
        entry.update(
            duration=round(len(word_codes) / 75, 2),
            codes=[int(code) for code in word_codes],
        )
        words.append(entry)
    return words


def serialize_oute_prompt(
    transcript: str, words: list[dict[str, Any]], *, prompt_processor: Any
) -> dict[str, Any]:
    """Serialize encoded words using Oute's v2 ChatML prompt processor."""
    prompt = prompt_processor.get_training_prompt({"text": transcript, "words": words})
    if not isinstance(prompt, str) or not prompt.startswith("<|im_start|>"):
        raise ValueError("Oute prompt processor returned an invalid v0.3 prompt")
    return {"messages": [{"role": "assistant", "content": prompt}]}


def _load_components(device: str | None = None) -> tuple[Any, ...]:
    """Load Oute's optional preparation modules lazily, without its eager init."""
    from importlib.metadata import distribution

    try:
        installed = distribution("outetts")
    except Exception as exc:
        raise ImportError(
            "OuteTTS version unavailable (installed: not installed; required: "
            "0.4.4). Install OuteTTS 0.4.4 to use Oute v0.3 preprocessing."
        ) from exc
    version = installed.version
    if version != "0.4.4":
        raise ImportError(
            f"OuteTTS version mismatch (installed: {version}; required: 0.4.4)."
        )
    package_path = Path(installed.locate_file("outetts"))
    if not package_path.is_dir():
        raise ImportError(f"OuteTTS package directory not found: {package_path}")
    import torch
    aligner_class, prompt_class, text_class, codec_class = (
        _import_oute_classes(package_path)
    )
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    aligner = aligner_class(device=target)
    text_processor = text_class()
    prompt_processor = prompt_class("OuteAI/OuteTTS-0.3-500M")
    audio_codec = codec_class(device=target, load_decoder=False)
    return aligner, text_processor, prompt_processor, audio_codec


def _import_oute_classes(package_path: Path) -> tuple[Any, ...]:
    """Import only Oute modules needed for preprocessing, then restore imports."""
    import sys
    from types import ModuleType

    previous_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "outetts" or name.startswith("outetts.")
    }
    for name in tuple(sys.modules):
        if name == "outetts" or name.startswith("outetts."):
            del sys.modules[name]
    package = ModuleType("outetts")
    package.__path__ = [str(package_path)]
    package.__package__ = "outetts"
    sys.modules["outetts"] = package

    try:
        from outetts.version.v2.alignment import CTCForcedAlignment
        from outetts.version.v2.prompt_processor import PromptProcessor
        from outetts.version.v2.text_processor import TextProcessor
        from outetts.wav_tokenizer.audio_codec import AudioCodec
    finally:
        for name in tuple(sys.modules):
            if name == "outetts" or name.startswith("outetts."):
                del sys.modules[name]
        sys.modules.update(previous_modules)
    return CTCForcedAlignment, PromptProcessor, TextProcessor, AudioCodec


def convert_jsonl(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    device: str | None = None,
) -> int:
    """Convert JSONL incrementally and atomically; errors leave no partial output."""
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    count = 0
    components: tuple[Any, ...] | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination_path.parent, delete=False
        ) as handle:
            temporary = handle.name
            with Path(source).open(encoding="utf-8-sig") as source_file:
                for line_number, line in enumerate(source_file, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ValueError("row must be an object")
                        if "audio" not in row or "transcript" not in row:
                            raise ValueError("row must contain audio and transcript")
                    except Exception as exc:
                        raise ValueError(f"JSONL row {line_number}: {exc}") from exc
                    # Dependency and runtime setup errors describe the environment,
                    # not a bad data row; leave their original exception type intact.
                    if components is None:
                        components = _load_components(device=device)
                    try:
                        prepared = prepare_oute_row(
                            row["audio"],
                            row["transcript"],
                            aligner=components[0],
                            text_processor=components[1],
                            prompt_processor=components[2],
                            audio_codec=components[3],
                        )
                    except Exception as exc:
                        raise ValueError(f"JSONL row {line_number}: {exc}") from exc
                    handle.write(json.dumps(prepared, ensure_ascii=False) + "\n")
                    count += 1
        os.replace(temporary, destination_path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return count
