from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from harbor.agents.installed.cursor_cli import CursorCli


def _agent(tmp_path: Path, extra_env: dict[str, str] | None = None) -> CursorCli:
    return CursorCli(
        logs_dir=tmp_path,
        model_name="cursor/grok-4.6",
        extra_env=extra_env,
    )


def test_explicit_auth_json_path_wins(tmp_path: Path) -> None:
    auth = tmp_path / "auth.json"
    auth.write_text("{}", encoding="utf-8")
    agent = _agent(
        tmp_path,
        {"CURSOR_AUTH_JSON_PATH": str(auth), "CURSOR_FORCE_AUTH_JSON": "0"},
    )
    assert agent._resolve_auth_json_path() == auth
    assert agent._should_force_login() is True


def test_force_auth_json_requires_login_store(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        CursorCli,
        "host_auth_json_candidates",
        staticmethod(lambda: (tmp_path / "missing-auth.json",)),
    )
    agent = _agent(tmp_path, {"CURSOR_FORCE_AUTH_JSON": "1"})
    with pytest.raises(ValueError, match="no Cursor login store"):
        agent._resolve_auth_json_path()


def test_force_auth_json_reads_cursor_home_store(tmp_path: Path, monkeypatch) -> None:
    auth = tmp_path / ".cursor" / "auth.json"
    auth.parent.mkdir(parents=True)
    auth.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        CursorCli,
        "host_auth_json_candidates",
        staticmethod(lambda: (auth,)),
    )
    agent = _agent(tmp_path, {"CURSOR_FORCE_AUTH_JSON": "1"})
    assert agent._resolve_auth_json_path() == auth


def test_missing_auth_without_force_does_not_look_up_login_store(
    tmp_path: Path,
) -> None:
    agent = _agent(tmp_path, {"CURSOR_API_KEY": "cursor_test"})
    assert agent._resolve_auth_json_path() is None
    assert agent._should_force_login() is False


def test_cli_model_id_maps_grok_alias_to_listed_sku() -> None:
    assert CursorCli.cli_model_id("cursor/grok-4.6") == "cursor-grok-4.6-xhigh"
    assert (
        CursorCli.cli_model_id("cursor/cursor-grok-4.6-xhigh")
        == "cursor-grok-4.6-xhigh"
    )
    assert CursorCli.cli_model_id("cursor/composer-2.5") == "composer-2.5"


def test_export_host_login_store_from_darwin_keychain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / ".cursor" / "auth.json"
    monkeypatch.setattr(sys, "platform", "darwin")

    def fake_run(args, **kwargs):
        service = args[args.index("-s") + 1]
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout=f"{service}-secret\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    path = CursorCli.export_host_login_store(dest)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {
        "accessToken": "cursor-access-token-secret",
        "refreshToken": "cursor-refresh-token-secret",
    }
    assert path.stat().st_mode & 0o777 == 0o600


def test_force_auth_json_exports_darwin_keychain_when_file_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / ".cursor" / "auth.json"
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        CursorCli,
        "host_auth_json_candidates",
        staticmethod(lambda: (dest,)),
    )
    def _fake_write(cls, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
        return path

    monkeypatch.setattr(
        CursorCli,
        "_write_auth_json_from_darwin_keychain",
        classmethod(_fake_write),
    )
    agent = _agent(tmp_path, {"CURSOR_FORCE_AUTH_JSON": "1"})
    assert agent._resolve_auth_json_path() == dest
    assert dest.is_file()
