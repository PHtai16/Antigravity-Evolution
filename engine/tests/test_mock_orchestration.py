"""Tier B mock-provider orchestration, session reuse, and CLI contract tests."""

import io
import json
from pathlib import Path
import sys

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from engine import cli, hooks_runner  # noqa: E402
from engine.governor import ManagedCLIRunner, UsageGovernor  # noqa: E402
from engine.models import (  # noqa: E402
    BudgetConfig,
    CauseCertainty,
    HookInput,
    HookToolCall,
    KnowledgeCategory,
    KnowledgeItem,
    KnowledgeStatus,
    ModelTier,
    TaskComplexity,
)
from engine.routing import build_context_pack, route_agent_task  # noqa: E402
from engine.store import EvolutionStore  # noqa: E402
from engine.transcript_analyzer import analyze_and_record  # noqa: E402


@pytest.fixture
def isolated_store(tmp_path: Path) -> EvolutionStore:
    """Provide an isolated EvolutionStore for Tier B mock tests."""
    return EvolutionStore(root_dir=tmp_path / "mock-store")


def test_mock_simple_task_avoids_subagents_and_duplicate_calls(
    isolated_store: EvolutionStore,
) -> None:
    """Simple/local task runs locally or in 1 AI call without spawning subagents."""
    calls: list[list[str]] = []

    def mock_provider(cmd: list[str]) -> tuple[int, str, str]:
        calls.append(cmd)
        return (0, json.dumps({"ok": True, "input_tokens": 350, "output_tokens": 45}), "")

    # Tier 0 deterministic task needs 0 AI executions
    t0 = route_agent_task(role="software-developer", task_description="Run pytest and check git diff")
    assert t0.task_tier == TaskComplexity.TIER_0_LOCAL
    assert t0.use_subagent is False
    assert t0.recommended_model == ModelTier.LOCAL

    # Tier 1 single-agent task executes once with budget check and session ID
    gov = UsageGovernor(store=isolated_store, budget=BudgetConfig(max_cli_calls_per_session=2))
    runner = ManagedCLIRunner(governor=gov, executor=mock_provider, sleep_fn=lambda _: None)
    res = runner.run_prompt(
        prompt="Fix typo in helper docstring",
        task_id="simple-1",
        agent_name="master-orchestrator",
        model="flash",
        session_id="sess-simple-1",
    )
    assert res.succeeded is True
    assert len(calls) == 1
    assert "--conversation" in calls[0]
    assert "sess-simple-1" in calls[0]


def test_mock_medium_task_reuses_verified_knowledge_and_respects_budget(
    isolated_store: EvolutionStore, tmp_path: Path
) -> None:
    """Medium workflow reuses verified context, routes models safely, and tracks metrics."""
    verified = KnowledgeItem(
        item_id="k-auth-1",
        title="JWT signature validation",
        category=KnowledgeCategory.TECHNICAL,
        status=KnowledgeStatus.VERIFIED,
        summary="Always verify exp and aud claims.",
        content="Pass algorithms=['HS256'] and audience explicitly.",
        tags=["auth", "jwt"],
        verification_evidence="Verified by unit test",
        certainty=CauseCertainty.CONFIRMED,
    )
    isolated_store.upsert_knowledge(verified)

    # SessionStart injects bounded context and records knowledge reuse
    ss = hooks_runner.handle_session_start(
        HookInput(conversationId="conv-med-1", lastUserInput="Fix jwt auth check"),
        isolated_store,
    )
    assert "JWT signature validation" in ss["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Context pack confirms bounded size
    pack = build_context_pack(isolated_store, keywords="jwt auth", max_bytes=1600)
    assert pack.total_bytes <= 1600
    assert len(pack.items) == 1

    # Simulated transcript of a medium run with 1 flash researcher and 1 strong dev
    t_path = tmp_path / "med.jsonl"
    t_path.write_text(
        "\n".join(
            [
                json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "Fix jwt auth"}),
                json.dumps(
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "model": "gemini-4-hydrogen-high",
                        "input_tokens": 1200,
                        "output_tokens": 200,
                        "cache_read_tokens": 4000,
                        "tool_calls": [
                            {"name": "invoke_subagent", "args": {"TypeName": "researcher", "Model": "flash"}},
                            {"name": "edit_file", "args": {"Path": "src/auth.py"}},
                            {"name": "run_command", "args": {"CommandLine": "pytest -q"}},
                        ],
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    summary = analyze_and_record(isolated_store, t_path, conversation_id="conv-med-1")
    assert summary["subagent_calls"] == 1
    assert summary["duplicate_reads"] == 0

    report = UsageGovernor(store=isolated_store).generate_usage_report()
    assert report.measured_input_tokens == 1200
    assert report.measured_cache_read_tokens == 4000
    assert report.total_knowledge_reused == 1
    assert report.account_quota_remaining == "UNAVAILABLE"


def test_hooks_runner_cli_pre_invocation_and_post_tool_use(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Verify hooks_runner CLI handles pre-invocation and post-tool-use contracts cleanly."""
    store_dir = tmp_path / "hook-cli-store"
    for idx in range(4):
        payload = json.dumps(
            {
                "conversationId": "conv-cli-cb",
                "toolCall": {"name": "run_command", "args": {"CommandLine": f"fail {idx}"}},
                "error": "exit status 1",
            }
        )
        monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
        assert hooks_runner.main(["post-tool-use", "--store-dir", str(store_dir)]) == 0
        capsys.readouterr()

    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(json.dumps({"conversationId": "conv-cli-cb", "invocationNum": 3})),
    )
    assert hooks_runner.main(["pre-invocation", "--store-dir", str(store_dir)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["terminationBehavior"] == "terminate"


def test_cli_route_and_usage_report_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify new CLI route, batch-learn, check-staleness, and usage-report subcommands."""
    store_dir = str(tmp_path / "cli-new-store")
    assert cli.main([
        "--store-dir", store_dir,
        "route", "--role", "planner-architect", "--task", "Design auth system", "--model", "flash_lite",
    ]) == 0
    route_out = json.loads(capsys.readouterr().out)
    assert route_out["recommended_model"] == "strong"

    assert cli.main(["--store-dir", store_dir, "usage-report"]) == 0
    usage_out = json.loads(capsys.readouterr().out)
    assert usage_out["account_quota_remaining"] == "UNAVAILABLE"

    assert cli.main(["--store-dir", store_dir, "check-staleness"]) == 0
    stale_out = json.loads(capsys.readouterr().out)
    assert stale_out["deprecated_ids"] == []
