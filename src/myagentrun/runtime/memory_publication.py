"""Evidence-to-entry projection and automatic publication authority."""

import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from myagentrun.domain import JsonValue
from myagentrun.domain.memory import (
    MemoryEntry,
    MemoryEvidenceKind,
    MemoryKind,
    MemoryValidationError,
)
from myagentrun.domain.memory_automation import (
    AUTOMATION_APPROVER_PREFIX,
    MemoryAutomationPolicy,
    MemoryPublicationAudit,
    MemoryPublicationFact,
    MemoryPublicationRule,
    digest_data,
)
from myagentrun.ports.memory import (
    MemoryAutomationStore,
    MemoryEvidenceError,
    MemoryPublicationEvidenceSource,
    MemoryStoreError,
)
from myagentrun.tools.runtime import ToolError


class MemoryPublisher:
    def __init__(
        self,
        store: MemoryAutomationStore,
        evidence: MemoryPublicationEvidenceSource | None,
        policy: Callable[[], Awaitable[MemoryAutomationPolicy]],
        check_content: Callable[[MemoryEntry], None],
    ) -> None:
        self._store = store
        self._evidence = evidence
        self._policy = policy
        self._check_content = check_content

    async def verify(self, entry: MemoryEntry) -> None:
        audit = await self._store.publication_for(entry)
        policy = await self._policy()
        if (
            audit is None
            or entry.approved_by != AUTOMATION_APPROVER_PREFIX + audit.rule_sha256
            or entry.evidence_sha256 != audit.evidence_sha256
            or not any(
                rule.rule_id == audit.rule_id
                and rule.version == audit.rule_version
                and policy.binding(rule) == audit.rule_sha256
                for rule in policy.rules
            )
        ):
            raise MemoryEvidenceError("memory_publication_rule_revoked")

    async def publish(self) -> dict[str, JsonValue]:
        policy = await self._policy()
        if not policy.enabled or policy.evidence_root is None or self._evidence is None:
            return {"published": 0}
        counts: dict[str, int] = {}
        for rule in policy.rules:
            for evidence_id in rule.evidence_ids:
                try:
                    fact = await self._evidence.publication_fact(
                        evidence_id, rule.configuration_field, authorized_root=policy.evidence_root
                    )
                    outcome = await self._publish_fact(policy, rule, fact)
                except (
                    MemoryEvidenceError,
                    MemoryStoreError,
                    MemoryValidationError,
                    ToolError,
                ) as exc:
                    outcome = exc.code
                counts[outcome] = counts.get(outcome, 0) + 1
        return {"published": counts.pop("published", 0), "outcomes": dict(counts)}

    async def _publish_fact(
        self,
        policy: MemoryAutomationPolicy,
        rule: MemoryPublicationRule,
        fact: MemoryPublicationFact,
    ) -> str:
        proposal = _proposal(policy, rule, fact)
        self._check_content(proposal)
        validated = proposal.validate(fact.evidence)
        digest = policy.binding(rule)
        approved = validated.approve(
            expected_revision=proposal.revision,
            content_sha256=proposal.content_sha256,
            approver=AUTOMATION_APPROVER_PREFIX + digest,
            approved_at=datetime.now(UTC).isoformat(),
        )
        committed = approved.commit(
            expected_revision=proposal.revision, approval_sha256=approved.approval_sha256
        )
        audit = MemoryPublicationAudit(rule.rule_id, rule.version, digest, fact.evidence.sha256)
        current = await self._policy()
        if not current.enabled or not any(
            current.binding(item) == digest for item in current.rules
        ):
            raise MemoryEvidenceError("memory_publication_rule_revoked")
        try:
            created = await self._store.publish_fact(
                (proposal, validated, approved, committed), audit
            )
        except MemoryStoreError as exc:
            if exc.code != "memory_topic_conflict":
                raise
            return await self._queue_conflict(proposal)
        return "published" if created else "already_seen"

    async def _queue_conflict(self, proposal: MemoryEntry) -> str:
        try:
            await self._store.create(proposal)
        except MemoryStoreError as exc:
            if exc.code != "memory_duplicate":
                raise
        return "pending_conflict"


def _proposal(
    policy: MemoryAutomationPolicy, rule: MemoryPublicationRule, fact: MemoryPublicationFact
) -> MemoryEntry:
    evidence = fact.evidence
    body: dict[str, JsonValue]
    if (
        rule.criterion_sha256 is not None
        and fact.criterion_sha256 == rule.criterion_sha256
        and evidence.kind is MemoryEvidenceKind.INDEPENDENT_ACCEPTANCE
    ):
        kind = MemoryKind.REPAIR
        topic = "criterion_" + digest_data([rule.criterion_sha256, evidence.source_run_id])[:32]
        body = {
            "fact": "independent_criterion_passed",
            "criterion_sha256": rule.criterion_sha256,
            "source_run_id": evidence.source_run_id,
        }
    elif (
        rule.configuration_field is not None
        and fact.configuration_field == rule.configuration_field
        and type(fact.configuration_value) in (bool, int)
        and evidence.kind is MemoryEvidenceKind.OPERATOR_CONFIGURATION
    ):
        kind = MemoryKind.ENVIRONMENT
        topic = "configuration_" + rule.configuration_field
        body = {
            "fact": "confirmed_configuration_value",
            "field": rule.configuration_field,
            "value": fact.configuration_value,
        }
    else:
        raise MemoryEvidenceError("memory_publication_fact_mismatch")
    content = json.dumps(body, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    entry_id = (
        "memory_auto_"
        + digest_data(
            [policy.project_id, policy.applicable_version, topic, content, evidence.sha256]
        )[:40]
    )
    return MemoryEntry.propose(
        entry_id,
        policy.project_id,
        kind,
        topic=topic,
        content=content,
        source_run_id=evidence.source_run_id,
        applicable_version=policy.applicable_version,
    )
