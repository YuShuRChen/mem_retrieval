from pathlib import Path
from unittest.mock import ANY, MagicMock

import pytest

from datetime import date, datetime, timezone

from src.evaluations.benchmarking.adapter import BenchmarkAdapter
from src.evaluations.benchmarking.contracts import BenchmarkCase, BenchmarkInteraction
from src.evaluations.cli_contracts import CacheMode, CaseSelection
from src.evaluations.ingestion.runtime import ingest_benchmark
from src.evaluations.ingestion import spec_registry
from src.evaluations.ingestion.specs import BenchmarkIngestionSpec
from src.evaluations.ingestion.errors import LLMClientCreationError
from src.evaluations.ingestion.deferred_runtime import DeferredRetryConfig


@pytest.fixture(autouse=True)
def isolated_ingestion_specs(monkeypatch):
    monkeypatch.setattr(spec_registry, "_SPECS", {})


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
    monkeypatch.setattr("src.evaluations.ingestion.runtime.get_llm", mock_get_llm)

    expected_summary = MagicMock()
    mock_run_longmemeval = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.evaluations.ingestion.builtin_specs.run_longmemeval_ingestion",
        mock_run_longmemeval,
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
    worker_factory = mock_run_longmemeval.call_args.kwargs[
        "create_llm_for_worker"
    ]
    assert worker_factory(0) is fake_llm
    mock_get_llm.assert_called_once_with(
        "test_provider",
        "test_model",
        api_key="secret",
        base_url="http://localhost:8000",
        json_mode=True,
        request_timeout_seconds=145.0,
    )

    mock_run_longmemeval.assert_called_once_with(
        cases_to_run=(case1,),
        base_out_dir=output_root,
        create_llm_for_worker=worker_factory,
        provider="test_provider",
        model="test_model",
        workers=4,
        no_cache=False,
        refresh_cache=True,
        provider_attempts=4,
        validation_attempts=5,
        case_attempts=6,
        retry_failed_cases_until_complete=True,
        deferred_retry_config=DeferredRetryConfig(),
        output=ANY,
        model_context_limit=65536,
        model_output_limit=32768,
    )


def test_four_pass_without_explicit_key_delegates_default_auth(monkeypatch):
    case = make_fake_case("c1")
    adapter = FakeAdapter("longmemeval", [case])
    fake_llm = MagicMock()
    mock_get_llm = MagicMock(return_value=fake_llm)
    monkeypatch.setattr(
        "src.evaluations.ingestion.runtime.get_llm",
        mock_get_llm,
    )
    expected_summary = MagicMock()
    mock_runtime = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.evaluations.ingestion.builtin_specs.run_longmemeval_ingestion",
        mock_runtime,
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
    worker_factory = mock_runtime.call_args.kwargs["create_llm_for_worker"]
    assert worker_factory(0) is fake_llm
    mock_get_llm.assert_called_once_with(
        "openai",
        "gpt-4o",
        api_key=None,
        base_url=None,
        json_mode=True,
        request_timeout_seconds=145.0,
    )
    assert mock_runtime.call_args.kwargs["workers"] == 8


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
    adapter = FakeAdapter("custom")
    created_clients = []

    def fake_get_llm(provider, model, **kwargs):
        client = object()
        created_clients.append(client)
        return client

    mock_get_llm = MagicMock(side_effect=fake_get_llm)
    monkeypatch.setattr(
        "src.evaluations.ingestion.runtime.get_llm",
        mock_get_llm,
    )
    captured = {}

    def runtime(context):
        captured["context"] = context
        assert mock_get_llm.call_count == 0
        requested_workers = range(len(expected_keys))
        clients = [
            context.create_llm_for_worker(worker_id)
            for worker_id in requested_workers
        ]
        if requested_workers:
            assert context.create_llm_for_worker(0) is clients[0]
        captured["clients"] = clients
        return "runtime-result"

    spec_registry.register_ingestion_spec(
        BenchmarkIngestionSpec(
            benchmark="custom",
            runtimes_by_mode={"four-pass": runtime},
        )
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
    assert context.workers == workers
    assert context.workers_per_key == workers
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
    adapter = FakeAdapter("custom")
    secrets = ("SECRET_STAGE4_ALPHA", "SECRET_STAGE4_BETA")
    captured = {}

    def runtime(context):
        captured["representation"] = repr(context)
        context.create_llm_for_worker(0)
        return MagicMock()

    spec_registry.register_ingestion_spec(
        BenchmarkIngestionSpec(
            benchmark="custom",
            runtimes_by_mode={"four-pass": runtime},
        )
    )
    monkeypatch.setattr(
        "src.evaluations.ingestion.runtime.get_llm",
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
    adapter = FakeAdapter("custom")
    captured = {}

    def runtime(context):
        captured["runtime_options"] = dict(context.runtime_options)
        return MagicMock()

    spec_registry.register_ingestion_spec(
        BenchmarkIngestionSpec(
            benchmark="custom",
            runtimes_by_mode={"four-pass": runtime},
        )
    )
    monkeypatch.setattr(
        "src.evaluations.ingestion.runtime.get_llm",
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

    assert captured["runtime_options"] == {
        "url": "https://example.test/v1",
        "rendering_mode": "default",
    }


def test_multikey_gemini_is_rejected_before_loading_or_client_creation(
    monkeypatch,
):
    adapter = FakeAdapter("custom", [make_fake_case("c1")])
    runtime = MagicMock()
    spec_registry.register_ingestion_spec(
        BenchmarkIngestionSpec(
            benchmark="custom",
            runtimes_by_mode={"four-pass": runtime},
        )
    )
    mock_get_llm = MagicMock()
    monkeypatch.setattr(
        "src.evaluations.ingestion.runtime.get_llm",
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

    adapter = FakeAdapter("custom")
    secrets = ("SECRET_STAGE6_ALPHA_47F2", "SECRET_STAGE6_BETA_91CD")

    def runtime(context):
        return context.create_llm_for_worker(1)

    spec_registry.register_ingestion_spec(
        BenchmarkIngestionSpec(
            benchmark="custom",
            runtimes_by_mode={"four-pass": runtime},
        )
    )

    def leaking_factory(_provider, _model, *, api_key, **_kwargs):
        raise ValueError(f"provider rejected credential {api_key}")

    monkeypatch.setattr(
        "src.evaluations.ingestion.runtime.get_llm",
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
    monkeypatch.setattr("src.evaluations.ingestion.runtime.get_llm", mock_get_llm)

    expected_summary = MagicMock()
    mock_run_atant = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.evaluations.ingestion.builtin_specs.run_atant_four_pass_ingestion",
        mock_run_atant,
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
    worker_factory = mock_run_atant.call_args.kwargs[
        "create_llm_for_worker"
    ]
    mock_run_atant.assert_called_once_with(
        cases_to_run=(case1,),
        base_out_dir=output_root,
        create_llm_for_worker=worker_factory,
        provider="openai",
        model="gpt-4o",
        workers=2,
        no_cache=True,
        refresh_cache=False,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        retry_failed_cases_until_complete=False,
        deferred_retry_config=DeferredRetryConfig(),
        output=ANY,
        model_context_limit=65536,
        model_output_limit=32768,
    )


def test_locomo_four_pass_dispatch(monkeypatch):
    case1 = make_fake_case("c1")
    adapter = FakeAdapter("locomo", [case1])

    fake_llm = MagicMock()
    mock_get_llm = MagicMock(return_value=fake_llm)
    monkeypatch.setattr("src.evaluations.ingestion.runtime.get_llm", mock_get_llm)

    expected_summary = MagicMock()
    mock_run_locomo = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.evaluations.ingestion.builtin_specs.run_locomo_ingestion",
        mock_run_locomo,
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
    worker_factory = mock_run_locomo.call_args.kwargs[
        "create_llm_for_worker"
    ]
    mock_run_locomo.assert_called_once_with(
        cases_to_run=(case1,),
        base_out_dir=output_root,
        create_llm_for_worker=worker_factory,
        provider="openai",
        model="gpt-4o",
        workers=8,
        rendering_mode="speaker_caption",
        no_cache=False,
        refresh_cache=False,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
        retry_failed_cases_until_complete=False,
        deferred_retry_config=DeferredRetryConfig(),
        output=ANY,
        model_context_limit=65536,
        model_output_limit=32768,
    )


def test_unsupported_modes_fail_early(monkeypatch):
    mock_get_llm = MagicMock()
    monkeypatch.setattr("src.evaluations.ingestion.runtime.get_llm", mock_get_llm)

    selection = CaseSelection(split="default")
    dataset_path = Path("/fake/dataset")
    output_root = Path("/fake/output")

    # LongMemEval + legacy
    adapter_lm = FakeAdapter("longmemeval")
    with pytest.raises(ValueError, match="Unsupported ingestion mode.*four-pass"):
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
    with pytest.raises(ValueError, match="Unsupported ingestion mode.*four-pass"):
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
    with pytest.raises(ValueError, match="No ingestion specification"):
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
    monkeypatch.setattr("src.evaluations.ingestion.runtime.get_llm", mock_get_llm)

    expected_summary = MagicMock()
    mock_run_legacy = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.evaluations.ingestion.builtin_specs.run_atant_legacy_ingestion",
        mock_run_legacy,
    )

    selection = CaseSelection(split="test_split", limit=5)
    dataset_path = Path("/fake/dataset")
    output_root = Path("/fake/output")

    res = ingest_benchmark(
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

    assert res is expected_summary
    mock_run_legacy.assert_called_once_with(
        dataset_path=dataset_path,
        base_out_dir=output_root,
        split="test_split",
        limit=5,
        provider="openai",
        model="gpt-4o",
        api_key="k",
        base_url="u",
        no_cache=True,
        no_json_mode=True,
        output=ANY,
    )
    # get_llm is NOT called for ATANT legacy mode (it delegates directly to legacy runtime)
    mock_get_llm.assert_not_called()
    assert adapter.load_cases_calls == []


@pytest.mark.parametrize("ingestion_mode", ["LEGACY", " legacy "])
def test_atant_legacy_normalizes_mode_and_synthesizes_single_key(
    monkeypatch,
    ingestion_mode,
):
    adapter = FakeAdapter("atant")
    expected_summary = MagicMock()
    mock_run_legacy = MagicMock(return_value=expected_summary)
    monkeypatch.setattr(
        "src.evaluations.ingestion.builtin_specs.run_atant_legacy_ingestion",
        mock_run_legacy,
    )
    mock_get_llm = MagicMock()
    monkeypatch.setattr(
        "src.evaluations.ingestion.runtime.get_llm",
        mock_get_llm,
    )

    result = ingest_benchmark(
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

    assert result is expected_summary
    assert mock_run_legacy.call_args.kwargs["api_key"] == "KEY_A"
    mock_get_llm.assert_not_called()
    assert adapter.load_cases_calls == []


def test_direct_legacy_dispatch_rejects_multiple_keys_without_side_effects(
    monkeypatch,
):
    adapter = FakeAdapter("atant")
    mock_run_legacy = MagicMock()
    monkeypatch.setattr(
        "src.evaluations.ingestion.builtin_specs.run_atant_legacy_ingestion",
        mock_run_legacy,
    )
    mock_get_llm = MagicMock()
    monkeypatch.setattr(
        "src.evaluations.ingestion.runtime.get_llm",
        mock_get_llm,
    )

    with pytest.raises(
        ValueError,
        match="Legacy ingestion does not support multiple explicit API keys",
    ) as raised:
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

    assert "SECRET_A" not in str(raised.value)
    assert "SECRET_B" not in str(raised.value)
    mock_run_legacy.assert_not_called()
    mock_get_llm.assert_not_called()
    assert adapter.load_cases_calls == []
