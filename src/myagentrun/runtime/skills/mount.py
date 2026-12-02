"""Expose project Skills through the existing Context and execution interfaces."""

from collections.abc import Callable

from myagentrun.domain import RunResult
from myagentrun.ports.files import FileBackend
from myagentrun.ports.skills import SkillView
from myagentrun.runtime.hooks import HookRegistry
from myagentrun.runtime.skills.service import SkillService
from myagentrun.runtime.skills.tools import DiscoverSkillsTool, LoadSkillTool
from myagentrun.tools import Tool


class SkillMount:
    """Register discovery, loading and end-of-run cleanup only for configured roots."""

    def __init__(self, files: FileBackend, roots: tuple[str, ...]) -> None:
        self._skills = SkillService(files, roots)
        self.load_tool: Tool = LoadSkillTool(self._skills)
        self.discover_tool: Tool = DiscoverSkillsTool(self._skills)
        self._unregister: Callable[[], None] | None = None

    @property
    def view(self) -> SkillView:
        return self._skills

    def register_hooks(self, hooks: HookRegistry) -> None:
        async def ended(result: RunResult) -> None:
            self._skills.release(result.run_id)

        self._unregister = hooks.register_v2("project_skills", "1.0", on_run_end=ended)

    def close(self) -> None:
        self._skills.clear()
        if self._unregister is not None:
            self._unregister()
