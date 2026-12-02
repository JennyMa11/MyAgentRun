"""Compatibility launcher for the frozen browser interface."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from myagentrun.composition import LocalRuntime, RuntimeOptions
from myagentrun.gui import GuiSession, serve_gui


def launch(  # noqa: PLR0913 - explicit compatibility launcher inputs
    args: argparse.Namespace,
    *,
    workspace: Path,
    options: RuntimeOptions,
    factory: Callable[[], LocalRuntime],
    settings_factory: Callable[[RuntimeOptions, str | None], LocalRuntime],
    label: str,
    priced: bool,
    credentials_editable: bool,
    api_key_available: bool,
) -> int:
    session = GuiSession(
        workspace=workspace,
        runtime_factory=factory,
        model_label=label,
        options=options,
        cost_reportable=priced,
        settings_factory=settings_factory,
        credentials_editable=credentials_editable,
        api_key_available=api_key_available,
    )

    async def browser_session() -> None:
        if args.resume is not None:
            await session.action("resume", {"run_id": args.resume})
        elif getattr(args, "session", None):
            await session.action("session", {"session_id": args.session})
        await serve_gui(session, port=args.port, open_browser=not args.no_open)

    with suppress(KeyboardInterrupt):
        asyncio.run(browser_session())
    return 0
