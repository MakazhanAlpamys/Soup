"""#3727: soup attest emit must not write the attestation over its own signing key."""

from __future__ import annotations


import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from typer.testing import CliRunner

from soup_cli.cli import app

SHA = "a" * 64


def _key_pem() -> bytes:
    return Ed25519PrivateKey.generate().private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def _emit(*extra: str):
    return CliRunner().invoke(
        app,
        [
            "attest", "emit",
            "--stage", "train",
            "--subject", "model",
            "--sha", SHA,
            *extra,
        ],
    )


@pytest.mark.parametrize(
    "spelling", ["signing-key.pem", "./signing-key.pem", "sub/../signing-key.pem"]
)
def test_output_over_key_is_refused(tmp_path, monkeypatch, spelling):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    key = tmp_path / "signing-key.pem"
    original = _key_pem()
    key.write_bytes(original)

    result = _emit(
        "--sign", "ed25519",
        "--key", "signing-key.pem",
        "--output", spelling,
    )

    assert result.exit_code == 2, result.output
    assert "--key" in result.output
    assert key.read_bytes() == original
    # Nothing is half-written: the sidecar must not appear either.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["signing-key.pem", "sub"]


def test_sidecar_over_key_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    key = tmp_path / "stmt.json.sig"
    original = _key_pem()
    key.write_bytes(original)

    result = _emit(
        "--sign", "ed25519",
        "--key", "stmt.json.sig",
        "--output", "stmt.json",
    )

    assert result.exit_code == 2, result.output
    assert key.read_bytes() == original
    assert not (tmp_path / "stmt.json").exists()


def test_env_key_output_alias_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    key = tmp_path / "signing-key.pem"
    original = _key_pem()
    key.write_bytes(original)
    monkeypatch.setenv("SOUP_SIGNING_KEY", "signing-key.pem")

    result = _emit(
        "--sign", "ed25519",
        "--output", "signing-key.pem",
    )

    assert result.exit_code == 2, result.output
    assert key.read_bytes() == original


def test_distinct_output_still_writes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    key = tmp_path / "signing-key.pem"
    key.write_bytes(_key_pem())

    result = _emit(
        "--sign", "ed25519",
        "--key", "signing-key.pem",
        "--output", "attestation.json",
    )

    assert result.exit_code == 0, result.output
    assert key.stat().st_size > 0
    assert (tmp_path / "attestation.json").exists()
    assert (tmp_path / "attestation.json.sig").exists()


def test_sigstore_output_over_key_path_is_allowed(tmp_path, monkeypatch):
    # The ed25519 key path is irrelevant for the keyless sigstore backend.
    monkeypatch.chdir(tmp_path)
    key = tmp_path / "signing-key.pem"
    original = _key_pem()
    key.write_bytes(original)

    result = _emit(
        "--sign", "sigstore",
        "--key", "signing-key.pem",
        "--output", "signing-key.pem",
    )

    # Reaches the signing step (network/OIDC), past the alias guard.
    assert "--key" not in result.output
    assert key.read_bytes() == original
