"""Keep automatic credential discovery independent of the user's home directory."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_global_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(
        "MYAGENTRUN_CONFIG_HOME", str(tmp_path.with_name(f"{tmp_path.name}-private"))
    )
