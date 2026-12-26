"""Native merge dispatch and safe artifact publication contracts."""

import json

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from tests.conftest import strip_ansi

runner = CliRunner()


@pytest.mark.parametrize('argument', ['adapter', 'base'])
@pytest.mark.parametrize('artifact_kind', ['root', 'payload', 'recorded-base'])
def test_reward_native_merge_refused_before_work(tmp_path, argument, artifact_kind):
    from soup_cli.utils.mlx_merge import merge_native_adapter
    from tests.reward_guard_helpers import assert_reward_guard

    root = tmp_path / 'reward'
    root.mkdir()
    member = 'reward.safetensors' if artifact_kind == 'payload' else 'reward_model.json'
    (root / member).write_text('broken')
    if artifact_kind == 'recorded-base':
        adapter = tmp_path / 'lm-adapter'
        adapter.mkdir()
        (adapter / 'adapter_config.json').write_text(
            json.dumps({'base_model_name_or_path': str(root)})
        )
        root = adapter
    kwargs = {'adapter': 'ordinary/adapter', 'base': 'ordinary/base',
              'output': str(tmp_path / 'merged')}
    kwargs[argument] = str(root)
    assert_reward_guard(
        merge_native_adapter, kwargs,
        'from soup_cli.utils.mlx_generation import load_native_model, read_native_adapter',
    )
    assert not (tmp_path / 'merged').exists()


def test_ordinary_native_merge_reaches_first_work(tmp_path):
    from soup_cli.utils.mlx_merge import merge_native_adapter
    from tests.reward_guard_helpers import assert_reward_guard

    assert_reward_guard(
        merge_native_adapter,
        {'adapter': str(tmp_path), 'base': 'ordinary/base', 'output': str(tmp_path / 'merged')},
        'from soup_cli.utils.mlx_generation import load_native_model, read_native_adapter',
        refused=False,
    )


def test_local_base_path_keeps_local_inputs_and_resolves_hub_offline(tmp_path, monkeypatch):
    import huggingface_hub

    from soup_cli.utils.mlx_merge import _local_base_path

    calls = []
    cached = tmp_path / 'cached'
    cached.mkdir()

    def snapshot(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(cached)

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot)
    assert _local_base_path(str(tmp_path)) == tmp_path
    assert calls == []
    assert _local_base_path('owner/base') == cached
    assert calls == [('owner/base', {
        'local_files_only': True,
        'allow_patterns': [
            '*.json', 'model*.safetensors', '*.py', 'tokenizer.model',
            '*.tiktoken', 'tiktoken.model', '*.txt', '*.jsonl', '*.jinja',
        ],
    })]


def _plain(text):
    return " ".join(strip_ansi(text).split())


def _adapter(tmp_path):
    base = tmp_path / 'base'
    base.mkdir()
    adapter = tmp_path / 'adapter'
    adapter.mkdir()
    (adapter / 'adapter_config.json').write_text(json.dumps({
        'model': str(base), 'fine_tune_type': 'lora', 'num_layers': 1,
        'lora_parameters': {'rank': 2, 'scale': 3, 'dropout': 0, 'keys': ['lm_head']},
    }))
    (adapter / 'adapters.safetensors').write_bytes(b'not loaded in portable refusals')
    return adapter, base


def test_native_merge_rejects_peft_metadata_without_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter, _ = _adapter(tmp_path)
    (adapter / 'adapter_config.json').write_text('{"base_model_name_or_path":"owner/base"}')
    result = runner.invoke(app, ['merge', '--backend', 'mlx', '--adapter', str(adapter)])
    assert result.exit_code == 1
    assert 'native MLX metadata' in _plain(result.output)
    assert not (tmp_path / 'merged').exists()


@pytest.mark.parametrize('options, diagnostic', [
    (['--save-format', '4bit'], 'save-format'),
    (['--hub', 'modelscope'], 'hub'),
    (['--double-quant'], 'double-quant'),
    (['--no-double-quant'], 'double-quant'),
    (['--dtype', 'int8'], 'dtype'),
    (['--low-memory'], 'low-memory'),
])
def test_native_merge_refuses_unsupported_controls_before_loading(
    tmp_path, monkeypatch, options, diagnostic,
):
    monkeypatch.chdir(tmp_path)
    adapter, _ = _adapter(tmp_path)
    result = runner.invoke(app, ['merge', '--backend', 'mlx', '--adapter', str(adapter)] + options)
    assert result.exit_code == 1
    assert diagnostic in _plain(result.output)
    assert not (tmp_path / 'merged').exists()


def test_default_merge_refuses_native_adapter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter, _ = _adapter(tmp_path)
    result = runner.invoke(app, ['merge', '--adapter', str(adapter)])
    assert result.exit_code == 1
    assert 'select --backend mlx' in _plain(result.output)
    assert not (tmp_path / 'merged').exists()


def test_native_merge_wrong_base_is_refused_before_loading(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter, _ = _adapter(tmp_path)
    other = tmp_path / 'other'
    other.mkdir()
    result = runner.invoke(app, ['merge', '--backend', 'mlx', '--adapter', str(adapter),
                                '--base', str(other)])
    assert result.exit_code == 1
    assert 'does not match' in _plain(result.output)
    assert not (tmp_path / 'merged').exists()


@pytest.mark.parametrize('kind', ['adapter-child', 'base-child', 'ancestor', 'existing', 'escape'])
def test_native_destination_refusals_have_valid_control(tmp_path, monkeypatch, kind):
    from soup_cli.utils.mlx_merge import _validate_destination

    monkeypatch.chdir(tmp_path)
    adapter, base = _adapter(tmp_path)
    _validate_destination(tmp_path / 'valid-output', adapter, str(base))
    outputs = {
        'adapter-child': adapter / 'fused', 'base-child': base / 'fused',
        'ancestor': tmp_path, 'existing': tmp_path / 'existing',
        'escape': tmp_path.parent / 'outside',
    }
    output = outputs[kind]
    if kind == 'existing':
        output.mkdir()
        (output / 'sentinel').write_text('keep')
    expected = 'overlap' if kind in ('adapter-child', 'base-child', 'ancestor') else (
        'already exists' if kind == 'existing' else 'under cwd'
    )
    with pytest.raises(ValueError, match=expected):
        _validate_destination(output, adapter, str(base))
    result = runner.invoke(app, ['merge', '--backend', 'mlx', '--adapter', str(adapter),
                                '--output', str(output)])
    assert result.exit_code == 1
    assert expected in _plain(result.output)
    assert not list(tmp_path.glob('.soup_mlx_merge_*'))
    if kind == 'existing':
        assert (output / 'sentinel').read_text() == 'keep'


@pytest.mark.requires_symlink
def test_native_merge_symlink_escape_and_dangling_output(tmp_path, monkeypatch):
    from soup_cli.utils.mlx_merge import _validate_destination

    monkeypatch.chdir(tmp_path)
    adapter, base = _adapter(tmp_path)
    escape = tmp_path / 'escape'
    escape.symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match='under cwd'):
        _validate_destination(escape / 'fused', adapter, str(base))
    dangling = tmp_path / 'dangling'
    dangling.symlink_to(tmp_path / 'missing', target_is_directory=True)
    with pytest.raises(ValueError, match='already exists'):
        _validate_destination(dangling, adapter, str(base))


@pytest.mark.parametrize('options, code, diagnostic', [
    (['--dequantize'], 1, '--dequantize requires --backend mlx'),
    (['--backend', 'unknown'], 2, 'must be transformers or mlx'),
])
def test_merge_backend_controls(tmp_path, monkeypatch, options, code, diagnostic):
    monkeypatch.chdir(tmp_path)
    adapter, _ = _adapter(tmp_path)
    result = runner.invoke(app, ['merge', '--adapter', str(adapter), *options])
    assert result.exit_code == code
    assert diagnostic in _plain(result.output)
    assert not (tmp_path / 'merged').exists()


def test_native_merge_requires_adapter_not_base_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, base = _adapter(tmp_path)
    result = runner.invoke(app, ['merge', '--backend', 'mlx', '--adapter', str(base)])
    assert result.exit_code == 1
    assert 'requires a native MLX adapter' in _plain(result.output)
    assert not (tmp_path / 'merged').exists()


@pytest.mark.parametrize('trusted', [False, True])
def test_native_merge_forwards_remote_code_choice(tmp_path, monkeypatch, trusted):
    from soup_cli.utils import mlx_merge

    monkeypatch.chdir(tmp_path)
    adapter, _ = _adapter(tmp_path)
    seen = []

    def boundary(adapter, output, **kwargs):
        seen.append(kwargs['trust_remote_code'])
        return output

    monkeypatch.setattr(mlx_merge, 'merge_native_adapter', boundary)
    args = ['merge', '--backend', 'mlx', '--adapter', str(adapter)]
    result = runner.invoke(app, args + (['--trust-remote-code'] if trusted else []))
    assert result.exit_code == 0, result.output
    assert seen == [trusted]


def test_native_merge_missing_dependency_has_install_hint(tmp_path, monkeypatch):
    import sys

    from soup_cli.utils import mlx_generation

    monkeypatch.chdir(tmp_path)
    adapter, _ = _adapter(tmp_path)

    def unexpected_load(*_args, **_kwargs):
        pytest.fail("merge tried to load the base without its required MLX libraries")

    monkeypatch.setattr(mlx_generation, "load_native_model", unexpected_load)
    for name in ('mlx', 'mlx.core', 'mlx_lm'):
        monkeypatch.setitem(sys.modules, name, None)
    result = runner.invoke(app, ['merge', '--backend', 'mlx', '--adapter', str(adapter)])
    assert result.exit_code == 1
    assert 'soup-cli[mlx]' in _plain(result.output)
    assert 'Apple Silicon' in _plain(result.output)
    assert not (tmp_path / 'merged').exists()
