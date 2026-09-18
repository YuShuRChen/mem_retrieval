from pathlib import Path
from unittest.mock import ANY, MagicMock

import pytest

from datetime import date, datetime, timezone

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.capabilities import BenchmarkCapabilities
from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.benchmarks.ingestion_builtins import (
    build_builtin_ingestion_profile_registry,
)
from src.benchmarks.ingestion_profiles import BenchmarkIngestionProfile
from src.benchmarks.ingestion_rendering import DefaultInteractionRenderer
from src.benchmarks.selection import CaseSelection
from src.ingestion.contracts import CacheMode
from src.commands.ingest_benchmark import ingest_benchmark
from src.ingestion.errors import LLMClientCreationError


@pytest.fixture(autouse=True)
def register_test_custom_profile(monkeypatch):
    profile = BenchmarkIngestionProfile(
        benchmark="custom",
        renderer_factory=lambda _: DefaultInteractionRenderer(),
        input_modality_resolver=lambda _: "text",
        source_normalization_version="compact_v0",
    )
    original_factory = build_builtin_ingestion_profile_registry

    def registry_with_custom_profile():
        registry = original_factory()
        registry.register(profile)
        return registry

    monkeypatch.setattr(
        "src.commands.ingest_benchmark.build_builtin_ingestion_profile_registry",
        registry_with_custom_profile,
    )
    monkeypatch.setitem(
        __import__(
            "src.commands.ingest_benchmark",
            fromlist=["BENCHMARK_SUPPORTED_INGESTION_METHODS"],
        ).BENCHMARK_SUPPORTED_INGESTION_METHODS,
        "custom",
        ("four-pass",),
    )
    monkeypatch.setitem(
        __import__(
            "src.commands.ingest_benchmark",
            fromlist=["BENCHMARK_DEFAULT_INGESTION_METHODS"],
        ).BENCHMARK_DEFAULT_INGESTION_METHODS,
        "custom",
        "four-pass",
    )
    real_capabilities = __import__(
        "src.benchmarks.capabilities",
        fromlist=["get_benchmark_capabilities"],
    ).get_benchmark_capabilities

    def capabilities_for_test(benchmark):
        if benchmark == "custom":
            return BenchmarkCapabilities(
                benchmark="custom",
                supports_production_ingestion=True,
                supports_retrieval_evaluation=False,
                supports_answer_evaluation=False,
            )
        return real_capabilities(benchmark)

    monkeypatch.setattr(
        "src.commands.ingest_benchmark.get_benchmark_capabilities",
        capabilities_for_test,
    )


class FakeAdapter(BenchmarkAdapter):
    def __init__(self, name: str, cases=None):
        self._name = name
        self.cases = cases or []
        self.load_cases_calls = []

    @property
    def name(self) -> str:
        return self._name

    def load_cases(self, dataset_path: Path, *, split: str | None = "default", limit: int | None = None):
        self.load_cases_calls.append((dataset_path, split))
        return list(self.cases)

    def load_queries(self, dataset_path: Path, *, split: str | None = None, limit: int | None = None):
        return []

    def output_case_name(self, case: BenchmarkCase) -> str:
        return case.case_id

    def is_relevant(self, query, note) -> bool:
        return False

    def gold_relevance_count(self, query) -> int | None:
        return 0

    def result_metadata(self, query):
        return {}


def make_fake_case(case_id: str) -> BenchmarkCase:
    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    return BenchmarkCase(
        benchmark="test_bm",
        case_id=case_id,
        display_name=f"Case {case_id}",
        interactions=(
            BenchmarkInteraction(
                interaction_id="int-1",
                source_id="src-1",
                user_text="Hello",
                assistant_text="Hi",
                occurred_at=now,
                note_date=now.date(),
            ),
        ),
    )


def test_longmemeval_four_pass_dispatch(monkeypatch):
    case1 = make_fake_case("c1")
    case2 = make_fake_case("c2")
    case3 = make_fake_case("c3")
    adapter = FakeAdapter("longmemeval", [case1, case2, case3])

    fake_llm = MagicMock()
    mock_get_llm = MagicMock(return_value=fake_llm)
    monkeypatch.setattr("src.llm.factory.get_llm", mock_get_llm)

    expected_summary = MagicMock()
    mock_run_ingestion = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        mock_run_ingestion,
    )

    selection = CaseSelection(split="test_split", start_index=0, end_index=2, limit=1)
    dataset_path = Path("/fake/dataset")
    output_root = Path("/fake/output")

    res = ingest_benchmark(
        adapter=adapter,
        dataset_path=dataset_path,
        output_root=output_root,
        selection=selection,
        ingestion_mode="four-pass",
        provider="test_provider",
        model="test_model",
        workers=2,
        cache_mode=CacheMode.REFRESH,
        provider_attempts=4,
        validation_attempts=5,
        case_attempts=6,
        runtime_options={
            "api_keys": ("secret", "second-secret"),
            "url": "http://localhost:8000",
            "no_json_mode": False,
            "retry_failed_cases_until_complete": True,
            "model_context_limit": 65536,
            "model_output_limit": 32768,
        },
    )

    assert res is expected_summary
    assert adapter.load_cases_calls == [(dataset_path, "test_split")]
    mock_get_llm.assert_not_called()
    mock_run_ingestion.assert_called_once()
    context = mock_run_ingestion.call_args[0][0]
    method = mock_run_ingestion.call_args[1]["method"]
    assert tuple(case.case_id for case in context.cases) == (case1.case_id,)
    assert context.output_root == output_root
    assert method.settings.provider == "test_provider"
    assert method.settings.model == "test_model"
    assert context.total_workers == 4
    assert method.settings.cache_mode == CacheMode.REFRESH
    assert method.settings.provider_attempts == 4
    assert method.settings.validation_attempts == 5
    assert context.case_attempts == 6
    assert context.retry_failed_cases_until_complete is True
    assert method.settings.model_context_limit == 65536
    assert method.settings.model_output_limit == 32768
    assert method.name == "four-pass"

    worker_factory = context.create_worker_client
    assert worker_factory(0) is fake_llm
    mock_get_llm.assert_called_once_with(
        "test_provider",
        "test_model",
        api_key="secret",
        base_url="http://localhost:8000",
        json_mode=True,
        request_timeout_seconds=145.0,
    )


def test_four_pass_without_explicit_key_delegates_default_auth(monkeypatch):
    case = make_fake_case("c1")
    adapter = FakeAdapter("longmemeval", [case])
    fake_llm = MagicMock()
    mock_get_llm = MagicMock(return_value=fake_llm)
    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        mock_get_llm,
    )
    expected_summary = MagicMock()
    mock_run_ingestion = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        mock_run_ingestion,
    )

    result = ingest_benchmark(
        adapter=adapter,
        dataset_path=Path("/fake/dataset"),
        output_root=Path("/fake/output"),
        selection=CaseSelection(split="default"),
        ingestion_mode="four-pass",
        provider="openai",
        model="gpt-4o",
        workers=8,
        cache_mode=CacheMode.DEFAULT,
        runtime_options={"model_context_limit": 65536, "model_output_limit": 32768},
    )

    assert result is expected_summary
    mock_get_llm.assert_not_called()
    mock_run_ingestion.assert_called_once()
    context = mock_run_ingestion.call_args[0][0]
    assert context.total_workers == 8
    worker_factory = context.create_worker_client
    assert worker_factory(0) is fake_llm
    mock_get_llm.assert_called_once_with(
        "openai",
        "gpt-4o",
        api_key=None,
        base_url=None,
        json_mode=True,
        request_timeout_seconds=145.0,
    )


@pytest.mark.parametrize(
    ("api_keys", "workers", "expected_keys"),
    [
        ((), 4, [None]),
        (("KEY_A",), 4, ["KEY_A", "KEY_A"]),
        (
            ("KEY_A", "KEY_B"),
            2,
            ["KEY_A", "KEY_A", "KEY_B", "KEY_B"],
        ),
    ],
)
def test_runtime_context_exposes_lazy_worker_clients(
    monkeypatch,
    api_keys,
    workers,
    expected_keys,
):
    adapter = FakeAdapter("custom", [make_fake_case("c1")])
    created_clients = []

    def fake_get_llm(provider, model, **kwargs):
        client = object()
        created_clients.append(client)
        return client

    mock_get_llm = MagicMock(side_effect=fake_get_llm)
    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        mock_get_llm,
    )
    captured = {}

    def runtime(context):
        captured["context"] = context
        assert mock_get_llm.call_count == 0
        requested_workers = range(len(expected_keys))
        clients = [
            context.create_worker_client(worker_id)
            for worker_id in requested_workers
        ]
        if requested_workers:
            assert context.create_worker_client(0) is clients[0]
        captured["clients"] = clients
        return "runtime-result"

    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        lambda context, **kwargs: runtime(context),
    )

    result = ingest_benchmark(
        adapter=adapter,
        dataset_path=Path("/fake/dataset"),
        output_root=Path("/fake/output"),
        selection=CaseSelection(),
        ingestion_mode="four-pass",
        provider="openai",
        model="test-model",
        workers=workers,
        cache_mode=CacheMode.DEFAULT,
        runtime_options={
            "api_keys": api_keys,
            "url": "https://example.test/v1",
            "no_json_mode": True,
        },
    )

    context = captured["context"]
    expected_slots = len(api_keys) if api_keys else 1
    assert result == "runtime-result"
    assert context.workers_per_slot == workers
    assert context.authentication_slot_count == expected_slots
    assert context.total_workers == workers * expected_slots
    assert mock_get_llm.call_count == len(expected_keys)
    assert [call.kwargs["api_key"] for call in mock_get_llm.call_args_list] == (
        expected_keys
    )
    assert all(
        call.args == ("openai", "test-model")
        for call in mock_get_llm.call_args_list
    )
    assert all(
        call.kwargs["base_url"] == "https://example.test/v1"
        and call.kwargs["json_mode"] is False
        for call in mock_get_llm.call_args_list
    )
    assert len({id(client) for client in captured["clients"]}) == len(
        expected_keys
    )


def test_runtime_context_repr_does_not_expose_api_keys(monkeypatch):
    adapter = FakeAdapter("custom", [make_fake_case("c1")])
    secrets = ("SECRET_STAGE4_ALPHA", "SECRET_STAGE4_BETA")
    captured = {}

    def runtime(context):
        captured["representation"] = repr(context)
        context.create_worker_client(0)
        return MagicMock()

    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        lambda context, **kwargs: runtime(context),
    )
    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        MagicMock(return_value=object()),
    )

    ingest_benchmark(
        adapter=adapter,
        dataset_path=Path("/fake/dataset"),
        output_root=Path("/fake/output"),
        selection=CaseSelection(),
        ingestion_mode="four-pass",
        provider="openai",
        model="test-model",
        workers=1,
        cache_mode=CacheMode.DEFAULT,
        runtime_options={"api_keys": secrets},
    )

    assert all(
        secret not in captured["representation"]
        for secret in secrets
    )


def test_four_pass_runtime_context_cannot_access_credentials(monkeypatch):
    adapter = FakeAdapter("custom", [make_fake_case("c1")])
    captured = {}

    def runtime(context):
        captured["context"] = context
        return MagicMock()

    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        lambda context, **kwargs: runtime(context),
    )
    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        MagicMock(return_value=object()),
    )

    ingest_benchmark(
        adapter=adapter,
        dataset_path=Path("/fake/dataset"),
        output_root=Path("/fake/output"),
        selection=CaseSelection(),
        ingestion_mode="four-pass",
        provider="openai",
        model="test-model",
        workers=1,
        cache_mode=CacheMode.DEFAULT,
        runtime_options={
            "api_keys": ("SECRET_ALPHA", "SECRET_BETA"),
            "api_key": "SECRET_ALPHA",
            "url": "https://example.test/v1",
            "rendering_mode": "default",
        },
    )

    ctx = captured["context"]
    assert not hasattr(ctx, "api_key")
    assert not hasattr(ctx, "api_keys")
    assert "SECRET_ALPHA" not in repr(ctx)
    assert "SECRET_BETA" not in repr(ctx)


def test_multikey_gemini_is_rejected_before_loading_or_client_creation(
    monkeypatch,
):
    adapter = FakeAdapter("custom", [make_fake_case("c1")])
    runtime = MagicMock()
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        runtime,
    )
    mock_get_llm = MagicMock()
    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        mock_get_llm,
    )

    with pytest.raises(
        ValueError,
        match="Multi-key ingestion is not supported for Gemini",
    ) as raised:
        ingest_benchmark(
            adapter=adapter,
            dataset_path=Path("/fake/dataset"),
            output_root=Path("/fake/output"),
            selection=CaseSelection(),
            ingestion_mode="four-pass",
            provider="gemini",
            model="gemini-test",
            workers=1,
            cache_mode=CacheMode.DEFAULT,
            runtime_options={
                "api_keys": ("SECRET_GEMINI_A", "SECRET_GEMINI_B"),
            },
        )

    assert adapter.load_cases_calls == []
    mock_get_llm.assert_not_called()
    runtime.assert_not_called()
    assert "SECRET_GEMINI_A" not in str(raised.value)
    assert "SECRET_GEMINI_B" not in str(raised.value)


def test_client_creation_failure_does_not_expose_api_key(
    monkeypatch,
    capsys,
):
    import traceback

    adapter = FakeAdapter("custom", [make_fake_case("c1")])
    secrets = ("SECRET_STAGE6_ALPHA_47F2", "SECRET_STAGE6_BETA_91CD")

    def runtime(context):
        return context.create_worker_client(1)

    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        lambda context, **kwargs: runtime(context),
    )

    def leaking_factory(_provider, _model, *, api_key, **_kwargs):
        raise ValueError(f"provider rejected credential {api_key}")

    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        leaking_factory,
    )

    with pytest.raises(LLMClientCreationError) as raised:
        ingest_benchmark(
            adapter=adapter,
            dataset_path=Path("/fake/dataset"),
            output_root=Path("/fake/output"),
            selection=CaseSelection(),
            ingestion_mode="four-pass",
            provider="openai",
            model="test-model",
            workers=1,
            cache_mode=CacheMode.DEFAULT,
            runtime_options={"api_keys": secrets},
        )

    captured = capsys.readouterr()
    serialized_exception = "".join(
        traceback.format_exception(raised.value)
    )
    surfaces = (
        str(raised.value),
        serialized_exception,
        captured.out,
        captured.err,
    )
    assert str(raised.value) == (
        "Failed to create an LLM client for an ingestion worker."
    )
    assert all(
        secret not in surface
        for secret in secrets
        for surface in surfaces
    )


def test_atant_four_pass_dispatch(monkeypatch):
    case1 = make_fake_case("c1")
    adapter = FakeAdapter("atant", [case1])

    fake_llm = MagicMock()
    mock_get_llm = MagicMock(return_value=fake_llm)
    monkeypatch.setattr("src.llm.factory.get_llm", mock_get_llm)

    expected_summary = MagicMock()
    mock_run_ingestion = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        mock_run_ingestion,
    )

    selection = CaseSelection(split="default")
    dataset_path = Path("/fake/dataset")
    output_root = Path("/fake/output")

    res = ingest_benchmark(
        adapter=adapter,
        dataset_path=dataset_path,
        output_root=output_root,
        selection=selection,
        ingestion_mode="four-pass",
        provider="openai",
        model="gpt-4o",
        workers=1,
        cache_mode=CacheMode.DISABLED,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        runtime_options={
            "api_keys": ("KEY_A", "KEY_B"),
            "model_context_limit": 65536,
            "model_output_limit": 32768,
        },
    )

    assert res is expected_summary
    mock_get_llm.assert_not_called()
    mock_run_ingestion.assert_called_once()
    context = mock_run_ingestion.call_args[0][0]
    assert tuple(case.case_id for case in context.cases) == (case1.case_id,)
    assert context.output_root == output_root
    assert context.total_workers == 2
    method = mock_run_ingestion.call_args[1]["method"]
    assert method.settings.cache_mode == CacheMode.DISABLED
    assert method.name == "four-pass"


def test_locomo_four_pass_dispatch(monkeypatch):
    case1 = make_fake_case("c1")
    adapter = FakeAdapter("locomo", [case1])

    fake_llm = MagicMock()
    mock_get_llm = MagicMock(return_value=fake_llm)
    monkeypatch.setattr("src.llm.factory.get_llm", mock_get_llm)

    expected_summary = MagicMock()
    mock_run_ingestion = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.commands.ingest_benchmark.run_normalized_ingestion",
        mock_run_ingestion,
    )

    selection = CaseSelection(split="default")
    dataset_path = Path("/fake/dataset")
    output_root = Path("/fake/output")

    res = ingest_benchmark(
        adapter=adapter,
        dataset_path=dataset_path,
        output_root=output_root,
        selection=selection,
        ingestion_mode="four-pass",
        provider="openai",
        model="gpt-4o",
        workers=4,
        cache_mode=CacheMode.DEFAULT,
        runtime_options={
            "api_keys": ("KEY_A", "KEY_B"),
            "rendering_mode": "speaker_caption",
            "model_context_limit": 65536,
            "model_output_limit": 32768,
        },
    )

    assert res is expected_summary
    mock_get_llm.assert_not_called()
    mock_run_ingestion.assert_called_once()
    context = mock_run_ingestion.call_args[0][0]
    assert tuple(case.case_id for case in context.cases) == (case1.case_id,)
    assert context.total_workers == 8
    method = mock_run_ingestion.call_args[1]["method"]
    assert method.settings.source_identity["rendering_mode"] == "speaker_caption"
    assert method.name == "four-pass"


def test_unsupported_modes_fail_early(monkeypatch):
    mock_get_llm = MagicMock()
    monkeypatch.setattr("src.llm.factory.get_llm", mock_get_llm)

    selection = CaseSelection(split="default")
    dataset_path = Path("/fake/dataset")
    output_root = Path("/fake/output")

    # LongMemEval + legacy
    adapter_lm = FakeAdapter("longmemeval")
    with pytest.raises((ValueError, KeyError)):
        ingest_benchmark(
            adapter=adapter_lm,
            dataset_path=dataset_path,
            output_root=output_root,
            selection=selection,
            ingestion_mode="legacy",
            provider="openai",
            model="gpt-4o",
            workers=1,
            cache_mode=CacheMode.DEFAULT,
        )

    # LoCoMo + legacy
    adapter_locomo = FakeAdapter("locomo")
    with pytest.raises((ValueError, KeyError)):
        ingest_benchmark(
            adapter=adapter_locomo,
            dataset_path=dataset_path,
            output_root=output_root,
            selection=selection,
            ingestion_mode="legacy",
            provider="openai",
            model="gpt-4o",
            workers=1,
            cache_mode=CacheMode.DEFAULT,
        )

    # Unknown benchmark
    adapter_unknown = FakeAdapter("unknown_bm")
    with pytest.raises((ValueError, KeyError)):
        ingest_benchmark(
            adapter=adapter_unknown,
            dataset_path=dataset_path,
            output_root=output_root,
            selection=selection,
            ingestion_mode="four-pass",
            provider="openai",
            model="gpt-4o",
            workers=1,
            cache_mode=CacheMode.DEFAULT,
        )

    # get_llm should never have been called in any of these early failures
    mock_get_llm.assert_not_called()


def test_atant_legacy_dispatch(monkeypatch):
    adapter = FakeAdapter("atant")

    fake_llm = MagicMock()
    mock_get_llm = MagicMock(return_value=fake_llm)
    monkeypatch.setattr("src.llm.factory.get_llm", mock_get_llm)

    selection = CaseSelection(split="test_split", limit=5)
    dataset_path = Path("/fake/dataset")
    output_root = Path("/fake/output")

    with pytest.raises((ValueError, KeyError)):
        ingest_benchmark(
            adapter=adapter,
            dataset_path=dataset_path,
            output_root=output_root,
            selection=selection,
            ingestion_mode="legacy",
            provider="openai",
            model="gpt-4o",
            workers=1,
            cache_mode=CacheMode.DISABLED,
            runtime_options={"api_key": "k", "url": "u", "no_json_mode": True},
        )

    mock_get_llm.assert_not_called()
    assert adapter.load_cases_calls == []


@pytest.mark.parametrize("ingestion_mode", ["LEGACY", " legacy "])
def test_atant_legacy_normalizes_mode_and_synthesizes_single_key(
    monkeypatch,
    ingestion_mode,
):
    adapter = FakeAdapter("atant")
    mock_get_llm = MagicMock()
    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        mock_get_llm,
    )

    with pytest.raises((ValueError, KeyError)):
        ingest_benchmark(
            adapter=adapter,
            dataset_path=Path("/fake/dataset"),
            output_root=Path("/fake/output"),
            selection=CaseSelection(),
            ingestion_mode=ingestion_mode,
            provider="openai",
            model="gpt-4o",
            workers=1,
            cache_mode=CacheMode.DEFAULT,
            runtime_options={"api_keys": ("KEY_A",)},
        )

    mock_get_llm.assert_not_called()
    assert adapter.load_cases_calls == []


def test_direct_legacy_dispatch_rejects_multiple_keys_without_side_effects(
    monkeypatch,
):
    adapter = FakeAdapter("atant")
    mock_get_llm = MagicMock()
    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        mock_get_llm,
    )

    with pytest.raises((ValueError, KeyError)):
        ingest_benchmark(
            adapter=adapter,
            dataset_path=Path("/fake/dataset"),
            output_root=Path("/fake/output"),
            selection=CaseSelection(),
            ingestion_mode=" LEGACY ",
            provider="openai",
            model="gpt-4o",
            workers=1,
            cache_mode=CacheMode.DEFAULT,
            runtime_options={"api_keys": ("SECRET_A", "SECRET_B")},
        )

    mock_get_llm.assert_not_called()
    assert adapter.load_cases_calls == []
