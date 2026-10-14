"""Regression tests for the generic ingestion production wiring.

These tests intentionally exercise the real generic runtime, built-in profiles,
and ``FourPassIngestionMethod``. Provider calls and the extraction pipeline are
replaced with local fakes so the suite remains deterministic and offline.
"""

from __future__ import annotations

import json
import tarfile
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
)
from src.benchmarks.selection import CaseSelection
from src.ingestion.contracts import (
    CacheMode,
    IngestionCaseResult,
    IngestionRunConfig,
    InteractionIngestionResult,
)
from src.methods.tag_graph.ingestion.decision_audit import (
    build_decision_audit,
    write_decision_audit_atomic,
)
from src.ingestion.deferred_runtime import DeferredRetryConfig
from src.ingestion.errors import FatalIngestionRunError
from src.methods.tag_graph.ingestion.manifest import validate_and_write_ingestion_manifest
from src.methods.tag_graph.ingestion.cache import CasePromptCache
from src.methods.tag_graph.ingestion.method import FourPassIngestionMethod
from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings
from src.methods.tag_graph.ingestion.identity import (
    extraction_prompt_hashes,
)
from src.benchmarks.ingestion_profiles import (
    ATANT_PROFILE,
    LOCOMO_PROFILE,
    LONGMEMEVAL_PROFILE,
)
from src.ingestion.runtime import run_ingestion
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION

_PROFILES = {
    "atant": ATANT_PROFILE,
    "locomo": LOCOMO_PROFILE,
    "longmemeval": LONGMEMEVAL_PROFILE,
}


def make_method(
    adapter,
    *,
    provider: str = "openai",
    model: str = "declared-model",
    cache_mode: CacheMode = CacheMode.DEFAULT,
    rendering_mode: str = "default",
) -> FourPassIngestionMethod:
    profile = _PROFILES[adapter.name]
    resolved_mode = profile.resolve_rendering_mode(rendering_mode)
    settings = FourPassIngestionSettings(
        provider=provider,
        model=model,
        cache_mode=cache_mode,
        provider_attempts=3,
        validation_attempts=3,
        model_context_limit=65_536,
        model_output_limit=32_768,
        source_identity={
            "rendering_mode": resolved_mode,
            "input_modality": profile.input_modality_resolver(resolved_mode),
            "note_identity_version": profile.source_normalization_version,
        },
    )
    return FourPassIngestionMethod(settings=settings)


class StubAdapter(BenchmarkAdapter):
    def __init__(self, name: str, cases: tuple[BenchmarkCase, ...]):
        self.name = name
        self._cases = cases

    def load_cases(self, dataset_path, *, split=None, limit=None):
        cases = self._cases
        return cases if limit is None else cases[:limit]

    def load_queries(self, dataset_path, *, split=None, limit=None):
        return ()

    def output_case_name(self, case):
        return case.case_id

    def is_relevant(self, query, note):
        return False

    def gold_relevance_count(self, query):
        return 0

    def result_metadata(self, query):
        return {}


def make_interaction(
    interaction_id: str = "turn-1",
    *,
    note_ordinal: int = 1,
) -> BenchmarkInteraction:
    return BenchmarkInteraction(
        interaction_id=interaction_id,
        source_id=f"source-{interaction_id}",
        user_text="Remember this fact.",
        assistant_text="I will remember it.",
        occurred_at=datetime(2026, 1, 1, 12, 0, 0),
        note_date=date(2026, 1, 1),
        session_id="session-1",
        note_ordinal=note_ordinal,
        metadata={"speaker": "Alice", "blip_caption": "A blue bicycle"},
    )


def make_case(
    benchmark: str,
    case_id: str = "case-1",
    *,
    interactions: tuple[BenchmarkInteraction, ...] | None = None,
) -> BenchmarkCase:
    return BenchmarkCase(
        benchmark=benchmark,
        case_id=case_id,
        display_name=case_id,
        interactions=(make_interaction(),) if interactions is None else interactions,
    )


def make_context(
    tmp_path: Path,
    adapter: StubAdapter,
    cases: tuple[BenchmarkCase, ...],
    *,
    output=None,
    total_workers: int = 1,
    retry_failed_cases_until_complete: bool = False,
    rendering_mode: str = "default",
    llm=None,
) -> IngestionRunConfig:
    resolved_llm = llm or SimpleNamespace(model_name="incidental-model")
    profile = _PROFILES[adapter.name]
    resolved_mode = profile.resolve_rendering_mode(rendering_mode)
    normalized_cases = profile.to_ingestion_inputs(
        cases,
        rendering_mode=resolved_mode,
        artifact_name_for=adapter.output_case_name,
    )
    return IngestionRunConfig(
        source=adapter.name,
        cases=normalized_cases,
        output_root=tmp_path,
        workers_per_slot=total_workers,
        total_workers=total_workers,
        authentication_slot_count=1,
        case_attempts=1,
        create_worker_client=lambda _worker_id: resolved_llm,
        output=output or MagicMock(),
        retry_failed_cases_until_complete=retry_failed_cases_until_complete,
        deferred_retry_config=DeferredRetryConfig(
            initial_wait_seconds=0,
            max_wait_seconds=0,
            max_attempts=1,
        ),
    )


def case_result(
    case,
    output_dir: Path,
    *,
    metrics=None,
    interactions=(),
) -> IngestionCaseResult:
    return IngestionCaseResult(
        source=case.source,
        case_id=case.case_id,
        output_dir=output_dir,
        interactions=tuple(interactions),
        processed_count=len(case.turns),
        metrics={} if metrics is None else metrics,
    )


def install_runner_stub(monkeypatch, behavior=None):
    """Replace only turn execution while retaining real method construction."""

    import src.methods.tag_graph.ingestion.method as four_pass_module

    instances = []

    class RunnerStub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            instances.append(self)

        def ingest_case(self, case, *, output_dir):
            if behavior is not None:
                return behavior(self, case, output_dir)
            return case_result(case, output_dir)

    monkeypatch.setattr(four_pass_module, "FourPassCaseRunner", RunnerStub)
    return instances


def test_refresh_cache_keeps_manifest_and_note_resume_enabled(
    monkeypatch,
    tmp_path,
):
    case = make_case("atant")
    adapter = StubAdapter("atant", (case,))
    manifest_resume = []

    import src.methods.tag_graph.ingestion.method as method_module

    def capture_manifest(**kwargs):
        manifest_resume.append(kwargs["resume"])

    monkeypatch.setattr(
        method_module,
        "validate_and_write_ingestion_manifest",
        capture_manifest,
    )
    instances = install_runner_stub(monkeypatch)

    summary = run_ingestion(
        make_context(tmp_path, adapter, (case,)),
        method=make_method(adapter, cache_mode=CacheMode.REFRESH),
    )

    assert summary.is_complete
    assert manifest_resume == [True]
    assert len(instances) == 1
    assert instances[0].config.resume is True


def test_refresh_cache_does_not_reprocess_a_committed_note(
    monkeypatch,
    tmp_path,
):
    case = make_case("atant")
    adapter = StubAdapter("atant", (case,))
    case_dir = tmp_path / case.case_id
    case_dir.mkdir()
    validate_and_write_ingestion_manifest(
        case_dir=case_dir,
        case_id=case.case_id,
        benchmark="atant",
        ingestion_mode="four-pass",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes=extraction_prompt_hashes(),
        rendering_mode="default",
        input_modality="text",
        note_identity_version="compact_v0",
        provider="openai",
        model="declared-model",
        resume=True,
        model_context_limit=65_536,
        model_output_limit=32_768,
    )
    note_path = case_dir / "2026-01-01-001-existing.md"
    note_path.write_text("existing note\n", encoding="utf-8")

    audit = build_decision_audit(
        benchmark="atant",
        case_id=case.case_id,
        interaction_id=case.interactions[0].interaction_id,
        note_prefix="2026-01-01-001-",
        memory_worthy=False,
        stage_status={
            "user_concepts": "skip",
            "assistant_concepts": "skip",
            "mapping": "skip",
            "pruning": "skip",
        },
        metrics={"mapping": {}, "pruning": {}},
    )
    audit_path = write_decision_audit_atomic(case_dir, audit)
    before_note_names = tuple(path.name for path in case_dir.glob("*.md"))
    before_audit = audit_path.read_bytes()
    process_turn = MagicMock(
        side_effect=AssertionError("refresh reprocessed a committed note")
    )

    class FakeStore:
        def __init__(self, *_args, **_kwargs):
            pass

        def current_tags(self):
            return []

        def remember_turn(self, **_kwargs):
            raise AssertionError("refresh attempted to write a duplicate note")

    import src.methods.tag_graph.ingestion.method as four_pass_module

    monkeypatch.setattr(four_pass_module, "FileTagGraphStore", FakeStore)
    monkeypatch.setattr(
        four_pass_module,
        "create_case_ingestion_pipeline",
        lambda **_kwargs: SimpleNamespace(process_turn=process_turn),
    )

    summary = run_ingestion(
        make_context(tmp_path, adapter, (case,)),
        method=make_method(adapter, cache_mode=CacheMode.REFRESH),
    )

    assert summary.is_complete
    process_turn.assert_not_called()
    assert tuple(path.name for path in case_dir.glob("*.md")) == before_note_names
    assert audit_path.read_bytes() == before_audit


def test_four_pass_uses_one_structural_tracker_across_cases_and_workers(
    monkeypatch,
    tmp_path,
):
    cases = (make_case("atant", "case-1"), make_case("atant", "case-2"))
    adapter = StubAdapter("atant", cases)
    trackers = []

    import src.methods.tag_graph.ingestion.method as four_pass_module

    def capture_pipeline(**kwargs):
        trackers.append(kwargs["structural_failure_tracker"])
        return SimpleNamespace()

    monkeypatch.setattr(
        four_pass_module,
        "create_case_ingestion_pipeline",
        capture_pipeline,
    )

    def behavior(runner, case, output_dir):
        runner.pipeline_factory(case_dir=output_dir, log_fn=runner.log_fn)
        return case_result(case, output_dir)

    install_runner_stub(monkeypatch, behavior)
    summary = run_ingestion(
        make_context(tmp_path, adapter, cases, total_workers=2),
        method=make_method(adapter),
    )

    assert summary.is_complete
    assert len(trackers) == 2
    assert trackers[0] is trackers[1]


def test_cross_case_structural_threshold_aborts_concurrent_run(
    monkeypatch,
    tmp_path,
):
    cases = (make_case("atant", "case-1"), make_case("atant", "case-2"))
    adapter = StubAdapter("atant", cases)

    import src.methods.tag_graph.ingestion.method as four_pass_module

    monkeypatch.setattr(
        four_pass_module,
        "create_case_ingestion_pipeline",
        lambda **kwargs: SimpleNamespace(
            tracker=kwargs["structural_failure_tracker"]
        ),
    )

    def behavior(runner, case, output_dir):
        pipeline = runner.pipeline_factory(
            case_dir=output_dir,
            log_fn=runner.log_fn,
        )
        for _ in range(4):
            pipeline.tracker.record_structural_failure("mappings")
        return case_result(case, output_dir)

    install_runner_stub(monkeypatch, behavior)

    with pytest.raises(FatalIngestionRunError):
        run_ingestion(
            make_context(tmp_path, adapter, cases, total_workers=2),
            method=make_method(adapter),
        )


def test_deferred_mode_disables_structural_threshold_abort(
    monkeypatch,
    tmp_path,
):
    case = make_case("atant")
    adapter = StubAdapter("atant", (case,))
    trackers = []

    import src.methods.tag_graph.ingestion.method as four_pass_module

    def capture_pipeline(**kwargs):
        trackers.append(kwargs["structural_failure_tracker"])
        return SimpleNamespace()

    monkeypatch.setattr(
        four_pass_module,
        "create_case_ingestion_pipeline",
        capture_pipeline,
    )

    def behavior(runner, current_case, output_dir):
        runner.pipeline_factory(case_dir=output_dir, log_fn=runner.log_fn)
        return case_result(current_case, output_dir)

    install_runner_stub(monkeypatch, behavior)
    summary = run_ingestion(
        make_context(
            tmp_path,
            adapter,
            (case,),
            retry_failed_cases_until_complete=True,
        ),
        method=make_method(adapter),
    )

    assert summary.is_complete
    assert len(trackers) == 1
    assert trackers[0].abort_on_threshold is False


def test_structural_failures_are_included_in_final_run_metrics(
    monkeypatch,
    tmp_path,
):
    case = make_case("atant")
    adapter = StubAdapter("atant", (case,))

    import src.methods.tag_graph.ingestion.method as four_pass_module

    monkeypatch.setattr(
        four_pass_module,
        "create_case_ingestion_pipeline",
        lambda **kwargs: SimpleNamespace(
            tracker=kwargs["structural_failure_tracker"]
        ),
    )

    def behavior(runner, current_case, output_dir):
        pipeline = runner.pipeline_factory(
            case_dir=output_dir,
            log_fn=runner.log_fn,
        )
        pipeline.tracker.record_structural_failure("mappings")
        pipeline.tracker.record_structural_failure("pruning")
        return case_result(current_case, output_dir)

    install_runner_stub(monkeypatch, behavior)
    summary = run_ingestion(
        make_context(tmp_path, adapter, (case,)),
        method=make_method(adapter),
    )

    assert summary.metrics["structural_failures_total"] == 2
    assert summary.metrics["structural_failures_by_stage"] == {
        "concepts": 0,
        "mappings": 1,
        "pruning": 1,
    }


def test_declared_provider_and_model_reach_prompt_cache_identity(
    monkeypatch,
    tmp_path,
):
    case = make_case("atant")
    adapter = StubAdapter("atant", (case,))
    observed_paths = []

    def behavior(runner, current_case, output_dir):
        pipeline = runner.pipeline_factory(
            case_dir=output_dir,
            log_fn=runner.log_fn,
        )
        observed_paths.append(
            pipeline.runner.cache.path_for(
                "stable prompt",
                stage="mapping",
            )
        )
        return case_result(current_case, output_dir)

    install_runner_stub(monkeypatch, behavior)
    summary = run_ingestion(
        make_context(
            tmp_path,
            adapter,
            (case,),
            llm=SimpleNamespace(model_name="incidental-model"),
        ),
        method=make_method(adapter),
    )

    assert summary.is_complete
    expected_path = CasePromptCache(
        tmp_path / case.case_id,
        provider="openai",
        model="declared-model",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="default",
    ).path_for("stable prompt", stage="mapping")
    assert observed_paths == [expected_path]


def test_run_started_receives_resume_aware_work_plan(
    monkeypatch,
    tmp_path,
):
    case = make_case("atant")
    adapter = StubAdapter("atant", (case,))
    case_dir = tmp_path / case.case_id
    case_dir.mkdir()
    (case_dir / "2026-01-01-001-existing.md").write_text(
        "existing note\n",
        encoding="utf-8",
    )
    output = MagicMock()

    monkeypatch.setattr(
        "src.methods.tag_graph.ingestion.method.preflight_all_cases_for_resume",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        "src.methods.tag_graph.ingestion.method.validate_sidecars_for_resume",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        "src.methods.tag_graph.ingestion.method.validate_and_write_ingestion_manifest",
        lambda **_kwargs: None,
    )
    install_runner_stub(monkeypatch)

    summary = run_ingestion(
        make_context(tmp_path, adapter, (case,), output=output),
        method=make_method(adapter),
    )

    assert summary.is_complete
    work_plan = output.run_started.call_args.kwargs["work_plan"]
    assert work_plan.total_sessions == 1
    assert work_plan.total_turns == 1
    assert work_plan.completed_turns == frozenset(
        {(case.case_id, case.interactions[0].interaction_id)}
    )


@pytest.mark.parametrize("skipped_existing", [False, True])
def test_every_settled_interaction_emits_turn_completed(
    monkeypatch,
    tmp_path,
    skipped_existing,
):
    case = make_case("atant")
    adapter = StubAdapter("atant", (case,))
    output = MagicMock()

    def behavior(runner, current_case, output_dir):
        runner.progress_reporter.case_started(current_case)
        interaction = current_case.turns[0]
        runner.progress_reporter.turn_started(
            current_case,
            interaction,
            0,
            1,
        )
        interaction_result = InteractionIngestionResult(
            interaction_id=interaction.turn_id,
            note_path=None,
            skipped_existing=skipped_existing,
            memory_worthy=False,
            stage_status={
                "user_concepts": "skip",
                "mapping": "skip",
                "pruning": "skip",
            },
        )
        runner.progress_reporter.turn_completed(interaction_result)
        result = case_result(
            current_case,
            output_dir,
            interactions=(interaction_result,),
        )
        runner.progress_reporter.case_completed(result)
        return result

    install_runner_stub(monkeypatch, behavior)
    summary = run_ingestion(
        make_context(tmp_path, adapter, (case,), output=output),
        method=make_method(adapter),
    )

    assert summary.is_complete
    output.turn_completed.assert_called_once_with(
        case_id=case.case_id,
        interaction_id=case.interactions[0].interaction_id,
    )


def test_cli_publishes_run_completed_exactly_once(monkeypatch, tmp_path):
    import src.commands.ingest_benchmark as cli_module
    import src.ingestion.runtime as runtime_module

    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]\n", encoding="utf-8")
    case = make_case("atant")
    adapter = StubAdapter("atant", (case,))
    output = MagicMock()

    monkeypatch.setattr(cli_module, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(cli_module, "TerminalIngestionOutput", lambda: output)
    monkeypatch.setattr(cli_module, "get_builtin_adapter", lambda _name: adapter)
    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        lambda *_args, **_kwargs: SimpleNamespace(model_name="declared-model"),
    )
    install_runner_stub(monkeypatch)

    exit_code = cli_module.main(
        [
            "--benchmark",
            "atant",
            "--dataset",
            str(dataset),
            "--output-root",
            str(tmp_path / "output"),
            "--provider",
            "openai",
            "--model",
            "declared-model",
            "--model-context-limit",
            "65536",
            "--model-output-limit",
            "32768",
        ]
    )

    assert exit_code == 0
    assert output.run_completed.call_count == 1


def test_ontology_size_reaches_case_completed_display(
    monkeypatch,
    tmp_path,
):
    case = make_case("atant", interactions=())
    adapter = StubAdapter("atant", (case,))
    output = MagicMock()

    class StoreWithThreeTags:
        def __init__(self, *_args, **_kwargs):
            pass

        def current_tags(self):
            return ["who/alice", "what/bicycle", "where/park"]

    import src.methods.tag_graph.ingestion.method as four_pass_module

    monkeypatch.setattr(
        four_pass_module,
        "FileTagGraphStore",
        StoreWithThreeTags,
    )
    monkeypatch.setattr(
        four_pass_module,
        "create_case_ingestion_pipeline",
        lambda **_kwargs: SimpleNamespace(),
    )

    summary = run_ingestion(
        make_context(tmp_path, adapter, (case,), output=output),
        method=make_method(adapter),
    )

    assert summary.is_complete
    assert output.case_completed.call_args.kwargs["display_metrics"] == {
        "tags": 3
    }


def test_direct_locomo_ingestion_resolves_one_consistent_default_mode(
    monkeypatch,
    tmp_path,
):
    import src.commands.ingest_benchmark as cli_module
    import src.methods.tag_graph.ingestion.method as method_module

    case = make_case("locomo")
    adapter = StubAdapter("locomo", (case,))
    manifest_identity = []

    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        lambda *_args, **_kwargs: SimpleNamespace(model_name="declared-model"),
    )
    original_manifest = method_module.validate_and_write_ingestion_manifest

    def capture_manifest(**kwargs):
        manifest_identity.append(
            (kwargs["rendering_mode"], kwargs["input_modality"])
        )
        original_manifest(**kwargs)

    monkeypatch.setattr(
        method_module,
        "validate_and_write_ingestion_manifest",
        capture_manifest,
    )
    instances = install_runner_stub(monkeypatch)

    summary = cli_module.ingest_benchmark(
        adapter=adapter,
        dataset_path=tmp_path / "dataset.json",
        output_root=tmp_path,
        selection=CaseSelection(),
        ingestion_mode="four-pass",
        provider="openai",
        model="declared-model",
        workers=1,
        cache_mode=CacheMode.DEFAULT,
        runtime_options={
            "model_context_limit": 65_536,
            "model_output_limit": 32_768,
        },
    )

    assert summary.is_complete
    assert manifest_identity == [("speaker_caption", "caption-augmented-text")]
    assert len(instances) == 1


def test_case_log_keeps_run_boundary_and_forwards_details(
    monkeypatch,
    tmp_path,
):
    case = make_case("atant")
    adapter = StubAdapter("atant", (case,))
    output = MagicMock()

    def behavior(runner, current_case, output_dir):
        runner.log_fn("case-detail-event")
        return case_result(current_case, output_dir)

    install_runner_stub(monkeypatch, behavior)
    summary = run_ingestion(
        make_context(tmp_path, adapter, (case,), output=output),
        method=make_method(adapter),
    )

    assert summary.is_complete
    cold_archive = (
        tmp_path
        / case.case_id
        / ".archive"
        / "completed-cache-and-log.tar.gz"
    )
    with tarfile.open(cold_archive, mode="r:gz") as archive:
        log_member = archive.extractfile("ingestion.log")
        assert log_member is not None
        log_text = log_member.read().decode("utf-8")
    assert "===== INGEST RUN" in log_text
    assert "case-detail-event" in log_text
    output.detail.assert_any_call("case-detail-event")


@pytest.mark.parametrize(
    ("benchmark", "profile", "rendering_mode", "input_modality"),
    [
        ("atant", ATANT_PROFILE, "default", "text"),
        ("longmemeval", LONGMEMEVAL_PROFILE, "default", "text"),
        (
            "locomo",
            LOCOMO_PROFILE,
            "speaker_caption",
            "caption-augmented-text",
        ),
    ],
)
def test_small_production_path_for_each_benchmark(
    monkeypatch,
    tmp_path,
    benchmark,
    profile,
    rendering_mode,
    input_modality,
):
    case = make_case(benchmark)
    adapter = StubAdapter(benchmark, (case,))
    output = MagicMock()
    install_runner_stub(monkeypatch)

    summary = run_ingestion(
        make_context(
            tmp_path / benchmark,
            adapter,
            (case,),
            output=output,
            rendering_mode=rendering_mode,
        ),
        method=make_method(adapter, rendering_mode=rendering_mode),
    )

    assert summary.is_complete
    manifest_path = tmp_path / benchmark / case.case_id / "ingestion_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["benchmark"] == benchmark
    assert manifest["ingestion_mode"] == "four-pass"
    assert manifest["rendering_mode"] == rendering_mode
    assert manifest["input_modality"] == input_modality
    output.run_started.assert_called_once()
    output.run_completed.assert_called_once_with(summary)
