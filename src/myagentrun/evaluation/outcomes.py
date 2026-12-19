"""Cross-tabulate task verdicts without inferring them from the loop's stop reason."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel, StrictBool, TypeAdapter, ValidationError

from myagentrun.evaluation.harness_metrics import MetricRate


def verdict_label(*, value: bool | None) -> str:
    """Name an independent result without converting missing evidence to failure."""
    return "unverified" if value is None else "passed" if value else "failed"


class _SavedOutcome(BaseModel):
    status: str
    verified_success: StrictBool | None


@dataclass(frozen=True, slots=True)
class VerificationSummary:
    """One row per loop state and one denominator per recorded attempt, including repeats."""

    by_status: dict[str, dict[str, int]]
    rate: MetricRate

    @classmethod
    def from_outcomes(cls, outcomes: Iterable[tuple[str, bool | None]]) -> VerificationSummary:
        """Keep the checked denominator and the full population together."""
        counts: dict[str, dict[str, int]] = {}
        eligible = checked = passed = 0
        for status, verdict in outcomes:
            row = counts.setdefault(status, {"passed": 0, "failed": 0, "unverified": 0})
            row[verdict_label(value=verdict)] += 1
            eligible += 1
            checked += verdict is not None
            passed += verdict is True
        return cls(dict(sorted(counts.items())), MetricRate(passed, checked, eligible))

    def to_json(self) -> dict[str, object]:
        """Return sufficient statistics for audit and aggregation."""
        return {
            "task_success_rate": self.rate.to_json(),
            "by_status": self.by_status,
            "finished_but_failed": self.by_status.get("finished", {}).get("failed", 0),
            "passed_after_interruption": sum(
                self.by_status.get(key, {}).get("passed", 0)
                for key in ("budget_exhausted", "failed")
            ),
        }

    def markdown(self, *, variant: str | None = None) -> list[str]:
        """Render unknown outcomes explicitly, even when no run could be graded."""
        heading = (
            f"Independent verification for {variant}"
            if variant is not None
            else "Loop status and independent verification"
        )
        return [
            f"## {heading}",
            "",
            f"Graded {self.rate.denominator} of {self.rate.eligible} runs. "
            f"{self.rate.numerator} passed the independent criterion. "
            "Visible tests alone supply no independent verdict.",
            "",
            "| Loop status | Passed | Failed | Unverified |",
            "| --- | ---: | ---: | ---: |",
            *(
                f"| {status} | {row['passed']} | {row['failed']} | {row['unverified']} |"
                for status, row in self.by_status.items()
            ),
            "",
        ]


def archived_verification(
    payload: Mapping[str, object], *, variant: str | None = None
) -> list[str]:
    """Keep old reports readable and check new summaries against their own run records."""
    if "verification" not in payload:
        return []
    try:
        rows = TypeAdapter(list[_SavedOutcome]).validate_python(payload.get("results"))
    except ValidationError as exc:
        raise ValueError("invalid benchmark verification records") from exc
    summary = VerificationSummary.from_outcomes((row.status, row.verified_success) for row in rows)
    if payload["verification"] != summary.to_json():
        raise ValueError("verification summary does not match the benchmark records")
    return summary.markdown(variant=variant)
