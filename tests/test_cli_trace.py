"""Trace commands and their independent evidence contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from myagentrun.adapters import ModelProfile, ScriptedModel
from myagentrun.cli import main
from myagentrun.domain import ModelRequest, ModelResponse


def _write_trace(path: Path, *, tool: str, context_tokens: int) -> None:
    records = [
        {
            "name": "context_built",
            "run_id": "r1",
            "step_id": 1,
            "data": {"strategy": "full_history", "estimated_tokens": context_tokens},
        },
        {
            "name": "model_call_completed",
            "run_id": "r1",
            "step_id": 1,
            "data": {
                "finish_reason": "tool_calls",
                "content": "working",
                "input_tokens": context_tokens,
                "output_tokens": 4,
                "duration_ms": 12.0,
            },
        },
        {
            "name": "tool_call_completed",
            "run_id": "r1",
            "step_id": 1,
            "data": {
                "tool": tool,
                "status": "succeeded",
                "duration_ms": 3.0,
                "attempt": 1,
                "result": {"ok": True},
            },
        },
        {
            "name": "run_finished",
            "run_id": "r1",
            "step_id": 1,
            "data": {"status": "finished", "duration_ms": 40.0},
        },
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_trace_analyze_reads_independent_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = tmp_path / "run.jsonl"
    _write_trace(trace, tool="read_file", context_tokens=100)
    evidence = tmp_path / "evidence.json"
    evidence.write_text(
        '{"run_id":"r1","source":"held-out test","task_success":false}', encoding="utf-8"
    )
    with pytest.raises(SystemExit) as exit_info:
        main(["trace", "analyze", str(trace), "--evidence", str(evidence)])
    assert exit_info.value.code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"] == {"loop_status": "finished", "verified_success": False}
    assert report["metrics"]["evidence_source"] == "held-out test"
    assert report["findings"][0]["code"] == "finished_verification_failed"


def test_trace_replay_renders_every_stage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = tmp_path / "run.jsonl"
    _write_trace(trace, tool="read_file", context_tokens=100)

    with pytest.raises(SystemExit) as exit_info:
        main(["trace", "replay", str(trace)])

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "**Context**" in out
    assert "`read_file`" in out
    assert "**State**" in out


def test_trace_replay_supports_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = tmp_path / "run.jsonl"
    _write_trace(trace, tool="search", context_tokens=50)

    with pytest.raises(SystemExit):
        main(["trace", "replay", str(trace), "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "finished"
    assert payload["steps"] == 1


def test_trace_diff_reports_the_token_delta(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    _write_trace(left, tool="read_file", context_tokens=100)
    _write_trace(right, tool="read_file", context_tokens=300)

    with pytest.raises(SystemExit) as exit_info:
        main(["trace", "diff", str(left), str(right), "--left-label", "base"])

    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "`base` vs `right`" in out
    assert "+200" in out


@pytest.mark.parametrize(
    ("reference", "expected_status"),
    [(1, "completed"), (999, "invalid_response"), (None, "model_failed")],
)
def test_trace_analyze_explain_keeps_rule_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    reference: int | None,
    expected_status: str,
) -> None:
    trace = tmp_path / "run.jsonl"
    _write_trace(trace, tool="private-tool-name", context_tokens=100)
    original = trace.read_bytes()
    script = tmp_path / "responses.json"
    script.write_text("[]", encoding="utf-8")

    async def complete(_model: ScriptedModel, request: ModelRequest) -> ModelResponse:
        payload = json.loads(request.messages[-1].content)
        assert request.tools == ()
        assert "private-tool-name" not in str(payload)
        assert "working" not in str(payload)
        if reference is None:
            raise RuntimeError("private-provider-error")
        return ModelResponse(
            content=json.dumps(
                {
                    "hypotheses": [
                        {
                            "hypothesis": "Context may have contributed to the behavior.",
                            "record_indices": [reference],
                            "next_check": "Compare context estimates across steps.",
                        }
                    ]
                }
            )
        )

    monkeypatch.setattr(ScriptedModel, "complete", complete)
    args = ["trace", "analyze", str(trace)]
    with pytest.raises(SystemExit) as offline_exit:
        main(args)
    assert offline_exit.value.code == 0
    rules = json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit) as explained_exit:
        main([*args, "--explain", "--provider", "scripted", "--script", str(script)])
    assert explained_exit.value.code == 0
    report = json.loads(capsys.readouterr().out)
    explanation = report.pop("model_analysis")
    assert explanation["status"] == expected_status
    assert "private-provider-error" not in str(explanation)
    assert report == rules
    assert trace.read_bytes() == original


def test_trace_judge_uses_selected_model_and_preserves_independent_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = tmp_path / "run.jsonl"
    _write_trace(trace, tool="private-tool", context_tokens=100)
    evidence = tmp_path / "evidence.json"
    evidence.write_text('{"run_id":"r1","source":"held-out test","task_success":false}')
    answer = tmp_path / "answer.txt"
    answer.write_text("The independent test failed. placeholder-key")

    async def complete(_model: ScriptedModel, request: ModelRequest) -> ModelResponse:
        payload = json.loads(request.messages[-1].content)
        assert "placeholder-key" not in payload["answer"]
        assert payload["verified_success"] is False
        assert request.tools == ()
        return ModelResponse(
            content=json.dumps(
                {
                    "clarity": 2,
                    "verification_reporting": 2,
                    "actionability": 1,
                    "feedback": "Explain the remaining issue.",
                }
            )
        )

    monkeypatch.setattr(ScriptedModel, "complete", complete)
    monkeypatch.setenv("MYAGENTRUN_MODEL", "chosen-model")
    monkeypatch.setenv("MYAGENTRUN_MODEL_ENDPOINT", "https://provider.invalid")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "placeholder-key")

    def provider(
        profile: ModelProfile, *, environ: Mapping[str, str], temperature: float, max_attempts: int
    ) -> ScriptedModel:
        del environ, temperature, max_attempts
        assert profile.model == "chosen-model"
        return ScriptedModel([])

    monkeypatch.setattr("myagentrun.commands.models.build_provider_model", provider)
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "trace",
                "analyze",
                str(trace),
                "--evidence",
                str(evidence),
                "--judge-answer",
                str(answer),
                "--model-profile",
                "deepseek",
                "--allow-unpriced",
                "--workspace",
                str(tmp_path),
            ]
        )
    assert exit_info.value.code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["outcome"]["verified_success"] is False
    assert output["llm_judge"]["model"] == "chosen-model"
    assert output["llm_judge"]["total_score"] == 5
    assert output["llm_judge"]["max_score"] == 6
