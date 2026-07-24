from pathlib import Path
from unittest.mock import MagicMock

import pytest

from datetime import date, datetime, timezone

from src.evaluations.benchmarking.contracts import BenchmarkCase, BenchmarkInteraction
from src.evaluations.benchmarking.registry import BenchmarkAdapter
from src.evaluations.cli_contracts import CacheMode, CaseSelection
from src.evaluations.ingestion.runtime import ingest_benchmark
from src.evaluations.ingestion import spec_registry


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

    def load_cases(self, dataset_path: Path, split: str = "default"):
        self.load_cases_calls.append((dataset_path, split))
        return list(self.cases)

    def evaluate_case(self, case, retrieved_notes, llm=None):
        pass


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
        runtime_options={"api_key": "secret", "url": "http://localhost:8000", "no_json_mode": False},
    )

    assert res is expected_summary
    assert adapter.load_cases_calls == [(dataset_path, "test_split")]
    mock_get_llm.assert_called_once_with(
        "test_provider",
        "test_model",
        api_key="secret",
        base_url="http://localhost:8000",
        json_mode=True,
    )

    mock_run_longmemeval.assert_called_once_with(
        cases_to_run=(case1,),
        base_out_dir=output_root,
        llm=fake_llm,
        provider="test_provider",
        workers=2,
        no_cache=False,
        refresh_cache=True,
        provider_attempts=4,
        validation_attempts=5,
        case_attempts=6,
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
    )

    assert res is expected_summary
    mock_run_atant.assert_called_once_with(
        cases_to_run=(case1,),
        base_out_dir=output_root,
        llm=fake_llm,
        provider="openai",
        workers=1,
        no_cache=True,
        refresh_cache=False,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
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
        runtime_options={"rendering_mode": "speaker_caption"},
    )

    assert res is expected_summary
    mock_run_locomo.assert_called_once_with(
        cases_to_run=(case1,),
        base_out_dir=output_root,
        llm=fake_llm,
        provider="openai",
        workers=4,
        rendering_mode="speaker_caption",
        no_cache=False,
        refresh_cache=False,
        provider_attempts=3,
        validation_attempts=3,
        case_attempts=3,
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
    )
    # get_llm is NOT called for ATANT legacy mode (it delegates directly to legacy runtime)
    mock_get_llm.assert_not_called()
