from pathlib import Path
from unittest.mock import MagicMock

from src.evaluations.ingestion.cache import CasePromptCache
from src.evaluations.ingestion.pipeline_factory import (
    NullCache,
    RefreshCache,
    create_case_ingestion_pipeline,
)
from src.methods.tag_graph.ingestion.pipeline import FourPassIngestionPipeline
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner


def test_create_case_ingestion_pipeline_defaults(tmp_path: Path):
    fake_llm = MagicMock()
    fake_llm.model_name = "test-model"
    fake_tracker = MagicMock()
    fake_log_fn = MagicMock()
    fake_sleep_fn = MagicMock()

    pipeline = create_case_ingestion_pipeline(
        llm=fake_llm,
        case_dir=tmp_path,
        log_fn=fake_log_fn,
        structural_failure_tracker=fake_tracker,
        model_context_limit=65536,
        model_output_limit=32768,
        provider_attempts=5,
        validation_attempts=2,
        provider="test-provider",
        model="test-model",
        pipeline_version="v1",
        rendering_mode="speaker_caption",
        sleep_fn=fake_sleep_fn,
    )

    # Assert object types
    assert isinstance(pipeline, FourPassIngestionPipeline)
    assert isinstance(pipeline.runner, IngestionStageRunner)

    # Assert stage runner wiring
    runner = pipeline.runner
    assert runner.llm is fake_llm
    assert runner.structural_failure_tracker is fake_tracker
    assert runner.provider_attempts == 5
    assert runner.validation_attempts == 2
    assert runner.log_fn is fake_log_fn
    assert runner.sleep_fn is fake_sleep_fn

    # Default cache mode uses CasePromptCache
    assert isinstance(runner.cache, CasePromptCache)
    assert runner.cache.provider == "test-provider"
    assert runner.cache.model == "test-model"
    assert runner.cache.pipeline_version == "v1"
    assert runner.cache.rendering_mode == "speaker_caption"


def test_create_case_ingestion_pipeline_no_cache(tmp_path: Path):
    fake_llm = MagicMock()
    fake_tracker = MagicMock()

    pipeline = create_case_ingestion_pipeline(
        llm=fake_llm,
        case_dir=tmp_path,
        log_fn=MagicMock(),
        structural_failure_tracker=fake_tracker,
        model_context_limit=65536,
        model_output_limit=32768,
        no_cache=True,
        provider="openai",
        model="gpt-4o",
    )

    assert isinstance(pipeline.runner.cache, NullCache)
    assert pipeline.runner.provider_attempts == 3
    inner_cache = pipeline.runner.cache.cache
    assert isinstance(inner_cache, CasePromptCache)
    assert inner_cache.provider == "openai"
    assert inner_cache.model == "gpt-4o"


def test_create_case_ingestion_pipeline_refresh_cache(tmp_path: Path):
    fake_llm = MagicMock()
    fake_tracker = MagicMock()

    pipeline = create_case_ingestion_pipeline(
        llm=fake_llm,
        case_dir=tmp_path,
        log_fn=MagicMock(),
        structural_failure_tracker=fake_tracker,
        model_context_limit=65536,
        model_output_limit=32768,
        refresh_cache=True,
        provider="openai",
        model="gpt-4o",
    )

    assert isinstance(pipeline.runner.cache, RefreshCache)
    inner_cache = pipeline.runner.cache.cache
    assert isinstance(inner_cache, CasePromptCache)
    assert inner_cache.provider == "openai"
    assert inner_cache.model == "gpt-4o"
