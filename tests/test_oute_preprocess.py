"""#265: Oute v0.3 offline alignment and prompt serialization contracts."""

from types import SimpleNamespace

import pytest


def _span(word, x0, x1, audio):
    return {"word": word, "x0": x0, "x1": x1, "audio": audio}


def test_alignment_rejects_missing_or_reordered_words():
    from soup_cli.utils.oute_preprocess import _validate_alignment

    with pytest.raises(ValueError, match="word mismatch"):
        _validate_alignment([_span("world", 0, 10, object())], ["hello", "world"], 100)


def test_alignment_rejects_bad_time_spans():
    from soup_cli.utils.oute_preprocess import _validate_alignment

    with pytest.raises(ValueError, match="Invalid word span"):
        _validate_alignment([_span("hello", 40, 20, object())], ["hello"], 100)


def test_alignment_rejects_empty_or_overlapping_audio():
    import torch

    from soup_cli.utils.oute_preprocess import _validate_alignment

    spans = [
        _span("hello", 0, 20, torch.zeros((1, 30))),
        _span("world", 10, 40, torch.zeros((1, 30))),
    ]
    with pytest.raises(ValueError, match="overlapping"):
        _validate_alignment(spans, ["hello", "world"], 50)
    spans[1]["x0"] = 20
    spans[1]["audio"] = torch.zeros((1, 0))
    with pytest.raises(ValueError, match="Empty aligned audio"):
        _validate_alignment(spans, ["hello", "world"], 50)


def test_pass_through_template_preserves_oute_prompt_and_targets():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{% generation %}{{ message['content'] }}{% endgeneration %}"
        "{% endfor %}"
    )
    prompt = "<|im_start|>\n<|text_start|>hello<|audio_end|><|im_end|>\n"
    messages = [{"role": "assistant", "content": prompt}]
    assert tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    ) == prompt
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
        return_dict=True,
    )
    assert encoded["assistant_masks"] == [1]


def test_jsonl_conversion_writes_complete_output_atomically(tmp_path, monkeypatch):
    import json

    import soup_cli.utils.oute_preprocess as preprocess

    source = tmp_path / "input.jsonl"
    destination = tmp_path / "nested" / "output.jsonl"
    source.write_text(
        '{"audio":"clip1.wav","transcript":"hello"}\n'
        '{"audio":"clip2.wav","transcript":"world"}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "soup_cli.utils.tts_codec.validate_audio_path", lambda path: str(path)
    )
    components = (object(), object(), object(), object())
    monkeypatch.setattr(preprocess, "_load_components", lambda device=None: components)
    seen = []

    def prepare(audio, transcript, **kwargs):
        assert kwargs["aligner"] is components[0]
        seen.append((audio, transcript))
        return {"messages": [{"role": "assistant", "content": transcript}]}

    monkeypatch.setattr(
        preprocess, "prepare_oute_row", prepare
    )
    assert preprocess.convert_jsonl(source, destination, device="cpu") == 2
    assert seen == [("clip1.wav", "hello"), ("clip2.wav", "world")]
    assert [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()] == [
        {"messages": [{"role": "assistant", "content": "hello"}]},
        {"messages": [{"role": "assistant", "content": "world"}]},
    ]


def test_jsonl_conversion_preserves_destination_on_row_error(tmp_path, monkeypatch):
    import soup_cli.utils.oute_preprocess as preprocess

    source = tmp_path / "input.jsonl"
    destination = tmp_path / "output.jsonl"
    source.write_text(
        '\ufeff{"audio":"clip.wav","transcript":"hello"}\n'
        '{"audio":"clip.wav"}\n',
        encoding="utf-8",
    )
    destination.write_text("previous output\n", encoding="utf-8")
    monkeypatch.setattr(preprocess, "_load_components", lambda device=None: (1, 2, 3, 4))
    monkeypatch.setattr(
        preprocess,
        "prepare_oute_row",
        lambda *args, **kwargs: {"messages": []},
    )
    with pytest.raises(ValueError, match=r"JSONL row 2: row must contain"):
        preprocess.convert_jsonl(source, destination, device="cpu")
    assert destination.read_text(encoding="utf-8") == "previous output\n"
def test_prepare_row_uses_oute_ctc_end_boundaries_and_prompt(tmp_path, monkeypatch):
    import sys

    import torch

    from soup_cli.utils.oute_preprocess import prepare_oute_row

    audio = tmp_path / "clip.wav"
    audio.touch()
    monkeypatch.setattr(
        "soup_cli.utils.tts_codec.validate_audio_path", lambda path: str(path)
    )

    class FakeTorchaudio:
        @staticmethod
        def load(_path):
            return torch.zeros((1, 24000)), 24000

    monkeypatch.setitem(sys.modules, "torchaudio", FakeTorchaudio)

    class FakeAligner:
        sample_rate = 24000

        def align(self, _path, text):
            assert text == "hello world"
            return [
                _span("hello", 0, 7200, torch.zeros((1, 9600))),
                _span("world", 9600, 19200, torch.zeros((1, 9600))),
            ]

    class FakeCodec:
        device = "cpu"

        def convert_audio_tensor(self, *, audio, sr):
            assert audio.shape == (1, 19200)
            assert sr == 24000
            return audio

        def encode(self, _waveform):
            return torch.arange(60).reshape(1, 1, 60)

    class FakePromptProcessor:
        def get_training_prompt(self, speaker):
            assert [word["word"] for word in speaker["words"]] == ["hello", "world"]
            # Oute's reference uses x1/end timestamps, even when there is a CTC gap.
            assert speaker["words"][0]["codes"] == list(range(22))
            assert speaker["words"][1]["codes"] == list(range(22, 60))
            return "<|im_start|>\n<|text_start|>hello<|audio_end|><|im_end|>\n"

    result = prepare_oute_row(
        audio,
        "hello world",
        aligner=FakeAligner(),
        text_processor=SimpleNamespace(
            process_text=lambda _text: [
                {"word": "hello", "before": [], "after": []},
                {"word": "world", "before": [], "after": []},
            ]
        ),
        prompt_processor=FakePromptProcessor(),
        audio_codec=FakeCodec(),
    )
    assert result["messages"][0]["role"] == "assistant"
    assert result["messages"][0]["content"].startswith("<|im_start|>")


def test_missing_oute_dependency_has_install_guidance(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    import soup_cli.utils.oute_preprocess as preprocess

    def missing_distribution(_name):
        raise PackageNotFoundError

    monkeypatch.setattr("importlib.metadata.distribution", missing_distribution)
    with pytest.raises(ImportError, match="Install OuteTTS 0.4.4"):
        preprocess._load_components(device="cpu")


def test_oute_version_mismatch_names_installed_and_required(monkeypatch, tmp_path):
    import soup_cli.utils.oute_preprocess as preprocess

    monkeypatch.setattr(
        "importlib.metadata.distribution",
        lambda _name: SimpleNamespace(version="0.5.0"),
    )
    with pytest.raises(ImportError, match=r"installed: 0\.5\.0; required: 0\.4\.4"):
        preprocess._load_components(device="cpu")


def test_jsonl_conversion_does_not_wrap_environment_import_error(tmp_path, monkeypatch):
    import soup_cli.utils.oute_preprocess as preprocess

    source = tmp_path / "input.jsonl"
    source.write_text(
        '{"audio":"clip.wav","transcript":"hello"}\n', encoding="utf-8"
    )

    def reject_version(device=None):
        raise ImportError(
            "OuteTTS version mismatch (installed: 0.5.0; required: 0.4.4)."
        )

    monkeypatch.setattr(preprocess, "_load_components", reject_version)
    with pytest.raises(ImportError, match=r"installed: 0\.5\.0; required: 0\.4\.4"):
        preprocess.convert_jsonl(source, tmp_path / "out.jsonl", device="cpu")


def test_oute_import_shim_restores_previous_modules(tmp_path, monkeypatch):
    import sys

    from soup_cli.utils.oute_preprocess import _import_oute_classes

    package = tmp_path / "outetts"
    modules = {
        "version/v2/alignment.py": "class CTCForcedAlignment: pass\n",
        "version/v2/prompt_processor.py": "class PromptProcessor: pass\n",
        "version/v2/text_processor.py": "class TextProcessor: pass\n",
        "wav_tokenizer/audio_codec.py": "class AudioCodec: pass\n",
    }
    for relative, content in modules.items():
        target = package / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        (target.parent / "__init__.py").touch()
    previous = SimpleNamespace(marker="preexisting outetts")
    monkeypatch.setitem(sys.modules, "outetts", previous)

    classes = _import_oute_classes(package)

    assert [cls.__name__ for cls in classes] == [
        "CTCForcedAlignment", "PromptProcessor", "TextProcessor", "AudioCodec"
    ]
    assert sys.modules["outetts"] is previous
    assert not any(name.startswith("outetts.") for name in sys.modules)


def test_validate_audio_path_rejects_non_regular_file(tmp_path):
    from soup_cli.utils.tts_codec import validate_audio_path

    with pytest.raises(ValueError, match="regular file"):
        validate_audio_path(tmp_path)


@pytest.mark.requires_symlink
def test_validate_audio_path_rejects_symlink(tmp_path):
    import os

    from soup_cli.utils.tts_codec import validate_audio_path

    target = tmp_path / "target.wav"
    target.write_bytes(b"not decoded")
    link = tmp_path / "link.wav"
    os.symlink(target, link)
    with pytest.raises(ValueError, match="symlink"):
        validate_audio_path(link)


def test_validate_audio_path_rejects_oversize_before_metadata(tmp_path, monkeypatch):
    import soup_cli.utils.tts_codec as codec

    audio = tmp_path / "large.wav"
    audio.write_bytes(b"12345")
    monkeypatch.setattr(codec, "_MAX_AUDIO_BYTES", 4)
    with pytest.raises(ValueError, match="byte live-codec cap"):
        codec.validate_audio_path(audio)


def test_validate_audio_path_rejects_overlong_clip_before_read(tmp_path, monkeypatch):
    import numpy as np

    sf = pytest.importorskip("soundfile")

    import soup_cli.utils.tts_codec as codec

    audio = tmp_path / "long.wav"
    sf.write(audio, np.zeros(32_000, dtype=np.float32), 16_000)
    monkeypatch.setattr(codec, "_MAX_AUDIO_SECONDS", 1.0)
    with pytest.raises(ValueError, match="exceeds the 1 seconds live-codec cap"):
        codec.validate_audio_path(audio)


def test_jsonl_conversion_wraps_aligner_error_with_row_number(tmp_path, monkeypatch):
    import soup_cli.utils.oute_preprocess as preprocess

    source = tmp_path / "input.jsonl"
    source.write_text(
        '{"audio":"clip.wav","transcript":"hello"}\n', encoding="utf-8"
    )
    monkeypatch.setattr(preprocess, "_load_components", lambda device=None: (1, 2, 3, 4))
    monkeypatch.setattr(
        preprocess,
        "prepare_oute_row",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("aligner broke")),
    )
    with pytest.raises(ValueError, match=r"JSONL row 1: aligner broke"):
        preprocess.convert_jsonl(source, tmp_path / "out.jsonl", device="cpu")
