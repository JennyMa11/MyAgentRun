"""Offline Skills + Verification example; fixed visible check and independent final assertion.

Run both variants in separate processes using --without-extensions for the core.
Fixture setup and final acceptance are trusted host code outside the agent workspace flow.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from myagentrun.adapters import ScriptedModel
from myagentrun.composition import RuntimeOptions, plugin_runtime
from myagentrun.domain import AgentBudget, Event, ModelResponse, RunStatus, ToolCall
from myagentrun.domain.verification import VerificationConfig


async def main(*, extensions: bool = True) -> None:
    with TemporaryDirectory(prefix="myagentrun-coding-demo-") as directory:
        workspace = Path(directory) / "workspace"
        workspace.mkdir()
        if extensions:
            shutil.copytree(Path(__file__).parent / "skills", workspace / "skills")
        (workspace / "value.txt").write_text("broken")
        (workspace / "visible.py").write_text(
            "from pathlib import Path\nassert Path('value.txt').read_text() == 'fixed'\n"
        )
        repair = ModelResponse(
            tool_calls=(
                ToolCall(
                    "repair",
                    "write_file",
                    {"path": "value.txt", "content": "fixed", "overwrite": True},
                ),
            )
        )
        attempted_finish = (
            ModelResponse(tool_calls=(ToolCall("guidance", "load_skill", {"name": "bug_fix"}),)),
            ModelResponse("Candidate ready."),
        )
        model = ScriptedModel(
            [*(attempted_finish if extensions else ()), repair, ModelResponse("Repaired.")],
            measure_input_tokens=True,
        )
        verdicts: list[str] = []

        async def record(event: Event) -> None:
            if event.name == "runtime_verification_completed":
                verdicts.append(str(event.data["runtime_verification"]))

        async with plugin_runtime(
            workspace=workspace,
            model=model,
            plugins=(),
            options=RuntimeOptions(
                skill_roots=("skills",) if extensions else (),
                allow_write=True,
                allow_shell=True,
                allowed_commands=frozenset({Path(sys.executable).name}),
                verification=VerificationConfig((sys.executable, "visible.py"), "demo_visible_v1")
                if extensions
                else None,
            ),
            budget=AgentBudget(
                max_steps=8, max_tokens=8000, max_tool_calls=12, max_duration_seconds=20
            ),
        ) as runtime:
            runtime.events.subscribe("*", record)
            result = await runtime.agent.run(
                "Repair value.txt; its complete content must be fixed."
            )
        # This executable final criterion is outside the agent and is never fed back as guidance.
        accepted = (workspace / "value.txt").read_text() == "fixed"
        assert result.status is RunStatus.FINISHED
        assert accepted
        assert verdicts == (["failed", "passed"] if extensions else [])
        print(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "extensions": ["skills", "verification"] if extensions else [],
                    "runtime_status": result.status.value,
                    "independent_criterion_version": "demo_independent_v1",
                    "independent_acceptance": accepted,
                    "visible_verdicts": verdicts,
                    "steps": result.steps,
                    "tool_calls": result.tool_calls,
                    "total_tokens": result.token_usage.total_tokens,
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-extensions", action="store_true")
    asyncio.run(main(extensions=not parser.parse_args().without_extensions))
