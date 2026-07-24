from pathlib import Path
from typing import Any, Mapping, Optional

from ..benchmarking.registry import BenchmarkAdapter
from ..benchmarking.llm_factory import get_llm
from ..benchmarking.runtime_contracts import CaseRunSummary
from ..cli_contracts import CacheMode, CaseSelection, select_cases


def ingest_benchmark(
    *,
    adapter: BenchmarkAdapter,
    dataset_path: Path,
    output_root: Path,
    selection: CaseSelection,
    ingestion_mode: str,
    provider: str,
    model: str,
    workers: int,
    cache_mode: CacheMode,
    provider_attempts: int = 3,
    validation_attempts: int = 3,
    case_attempts: int = 3,
    runtime_options: Mapping[str, Any] = None,
) -> CaseRunSummary:
    """Dispatches ingestion to the appropriate benchmark runtime runner."""
    name_norm = adapter.name.strip().lower()
    
    if name_norm == "longmemeval":
        if ingestion_mode != "four-pass":
            raise ValueError(f"LongMemEval only supports four-pass ingestion mode, requested {ingestion_mode}")
        
        # Load cases using adapter and apply selection slicing
        cases = adapter.load_cases(dataset_path, split=selection.split)
        cases = select_cases(cases, selection)
            
        llm = get_llm(
            provider,
            model,
            api_key=runtime_options.get("api_key") if runtime_options else None,
            base_url=runtime_options.get("url") if runtime_options else None,
            json_mode=not runtime_options.get("no_json_mode", False) if runtime_options else True
        )
        
        from ..longmemeval_runtime import run_longmemeval_ingestion
        return run_longmemeval_ingestion(
            cases_to_run=cases,
            base_out_dir=output_root,
            llm=llm,
            provider=provider,
            workers=workers,
            no_cache=(cache_mode == CacheMode.DISABLED),
            refresh_cache=(cache_mode == CacheMode.REFRESH),
            provider_attempts=provider_attempts,
            validation_attempts=validation_attempts,
            case_attempts=case_attempts
        )
        
    elif name_norm == "atant":
        if ingestion_mode == "four-pass":
            cases = adapter.load_cases(dataset_path, split=selection.split)
            cases = select_cases(cases, selection)
                
            llm = get_llm(
                provider,
                model,
                api_key=runtime_options.get("api_key") if runtime_options else None,
                base_url=runtime_options.get("url") if runtime_options else None,
                json_mode=not runtime_options.get("no_json_mode", False) if runtime_options else True
            )
            
            from ..atant_runtime import run_atant_four_pass_ingestion
            return run_atant_four_pass_ingestion(
                cases_to_run=cases,
                base_out_dir=output_root,
                llm=llm,
                provider=provider,
                workers=workers,
                no_cache=(cache_mode == CacheMode.DISABLED),
                refresh_cache=(cache_mode == CacheMode.REFRESH),
                provider_attempts=provider_attempts,
                validation_attempts=validation_attempts,
                case_attempts=case_attempts
            )
            
        elif ingestion_mode == "legacy":
            # Delegate to ATANT legacy ingestion script logic
            from ..atant_legacy_runtime import run_atant_legacy_ingestion
            return run_atant_legacy_ingestion(
                dataset_path=dataset_path,
                base_out_dir=output_root,
                split=selection.split,
                limit=selection.limit,
                provider=provider,
                model=model,
                api_key=runtime_options.get("api_key") if runtime_options else None,
                base_url=runtime_options.get("url") if runtime_options else None,
                no_cache=(cache_mode == CacheMode.DISABLED),
                no_json_mode=runtime_options.get("no_json_mode", False) if runtime_options else False
            )
        else:
            raise ValueError(f"Unknown ingestion mode for ATANT: {ingestion_mode}")
            
    elif name_norm == "locomo":
        if ingestion_mode == "four-pass":
            cases = adapter.load_cases(dataset_path, split=selection.split)
            cases = select_cases(cases, selection)
                
            llm = get_llm(
                provider,
                model,
                api_key=runtime_options.get("api_key") if runtime_options else None,
                base_url=runtime_options.get("url") if runtime_options else None,
                json_mode=not runtime_options.get("no_json_mode", False) if runtime_options else True
            )
            
            from ..locomo_runtime import run_locomo_ingestion
            return run_locomo_ingestion(
                cases_to_run=cases,
                base_out_dir=output_root,
                llm=llm,
                provider=provider,
                workers=workers,
                rendering_mode=runtime_options.get("rendering_mode", "speaker_caption") if runtime_options else "speaker_caption",
                no_cache=(cache_mode == CacheMode.DISABLED),
                refresh_cache=(cache_mode == CacheMode.REFRESH),
                provider_attempts=provider_attempts,
                validation_attempts=validation_attempts,
                case_attempts=case_attempts
            )
        else:
            raise ValueError(f"Unknown ingestion mode for LoCoMo: {ingestion_mode}")
    else:
        raise ValueError(f"Unknown benchmark: {adapter.name}")
