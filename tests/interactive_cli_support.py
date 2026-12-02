"""Offline terminal input and model stubs shared by the CLI tests."""

from pathlib import Path

import pytest

from myagentrun.adapters import ScriptedModel
from myagentrun.cli import main
from myagentrun.domain import ModelResponse


def stub_input(monkeypatch: pytest.MonkeyPatch, lines: list[str]) -> None:
    pending = iter(lines)

    def read(prompt: str = "") -> str:
        del prompt
        try:
            return next(pending)
        except StopIteration as exc:
            raise EOFError from exc

    monkeypatch.setattr("builtins.input", read)


def stub_model(monkeypatch: pytest.MonkeyPatch, responses: list[ModelResponse]) -> ScriptedModel:
    model = ScriptedModel(responses)
    monkeypatch.setattr(ScriptedModel, "from_file", lambda _path: model)
    return model


def run_scripted_chat(tmp_path: Path, *options: str) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "chat",
                "--workspace",
                str(tmp_path),
                "--script",
                "offline.json",
                "--approval-mode",
                "configured",
                *options,
            ]
        )
    assert exc.value.code == 0
