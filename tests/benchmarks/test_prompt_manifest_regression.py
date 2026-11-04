import ast
import hashlib
import inspect
from pathlib import Path
from typing import Any

import pytest

from src.methods.tag_graph.ingestion.manifest import (
    IngestionManifest,
    validate_manifest_for_resume,
)
from src.methods.tag_graph.ingestion.identity import (
    FOUR_PASS_PROMPT_HASHES_BEFORE_AMBIGUITY_GUIDANCE,
    FOUR_PASS_PROMPT_HASHES_BEFORE_LIST_PRUNING,
    compatible_extraction_prompt_hashes,
    extraction_prompt_hashes,
    extraction_prompt_hashes as get_four_pass_hashes,
)
from src.methods.tag_graph.ingestion import prompts
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION


def _manifest(prompt_hashes: dict[str, str], pipeline_version: str = FOUR_PASS_PIPELINE_VERSION) -> IngestionManifest:
    return IngestionManifest(
        manifest_version=1,
        benchmark="atant",
        case_id="case-1",
        ingestion_mode="four-pass",
        rendering_mode="default",
        input_modality="text",
        pipeline_version=pipeline_version,
        prompt_hashes=prompt_hashes,
        provider="dummy",
        model="dummy",
        config_fingerprint="fingerprint",
        note_identity_version="compact_v0",
    )


def test_four_pass_prompt_fingerprint_has_all_four_prompts():
    assert set(get_four_pass_hashes()) == {
        "user",
        "assistant",
        "mapping",
        "pruning",
    }


def test_relation_hierarchy_pilot_changes_only_user_and_mapping_prompts(
    monkeypatch,
):
    monkeypatch.delenv(prompts.PROMPT_POLICY_ENVIRONMENT_VARIABLE, raising=False)
    baseline = prompts.selected_prompt_bundle()
    baseline_hashes = extraction_prompt_hashes()
    monkeypatch.setenv(
        prompts.PROMPT_POLICY_ENVIRONMENT_VARIABLE,
        prompts.RELATION_HIERARCHY_PILOT_POLICY,
    )

    pilot = prompts.selected_prompt_bundle()
    pilot_hashes = extraction_prompt_hashes()

    assert pilot["assistant"] == baseline["assistant"]
    assert pilot["pruning"] == baseline["pruning"]
    assert pilot["user"] != baseline["user"]
    assert pilot["mapping"] != baseline["mapping"]
    assert pilot_hashes["assistant"] == baseline_hashes["assistant"]
    assert pilot_hashes["pruning"] == baseline_hashes["pruning"]
    assert pilot_hashes["user"] != baseline_hashes["user"]
    assert pilot_hashes["mapping"] != baseline_hashes["mapping"]
    assert "Participant-Relation Retrieval Check" in pilot["user"]
    assert "Reusable Relation Hierarchy Pilot" in pilot["mapping"]
    assert compatible_extraction_prompt_hashes() == ()


def test_assistant_prompt_change_invalidates_resume(monkeypatch):
    original_hashes = get_four_pass_hashes()
    existing = _manifest(original_hashes)
    monkeypatch.setattr(
        prompts,
        "ASSISTANT_CONCEPT_PROMPT",
        prompts.ASSISTANT_CONCEPT_PROMPT + "\nchanged",
    )
    changed_hashes = get_four_pass_hashes()

    assert changed_hashes["assistant"] != original_hashes["assistant"]
    with pytest.raises(ValueError, match="mismatching prompt hashes"):
        validate_manifest_for_resume(
            existing,
            expected_benchmark="atant",
            expected_mode="four-pass",
            expected_pipeline_version=FOUR_PASS_PIPELINE_VERSION,
            expected_hashes=changed_hashes,
        )


def test_known_prompt_contract_migration_can_resume():
    legacy_hashes = {
        "user": "legacy-user",
        "assistant": "legacy-assistant",
        "mapping": "legacy-mapping",
        "pruning": "legacy-pruning",
    }
    current_hashes = {
        **legacy_hashes,
        "mapping": "current-mapping",
        "pruning": "current-pruning",
    }
    existing = _manifest(legacy_hashes, pipeline_version="four_pass_hierarchical_v1")

    validate_manifest_for_resume(
        existing,
        expected_benchmark="atant",
        expected_mode="four-pass",
        expected_pipeline_version="four_pass_hierarchical_v1",
        expected_hashes=current_hashes,
        expected_config_fingerprint="new-fingerprint",
        compatible_prompt_hashes=(legacy_hashes,),
    )


def test_pre_ambiguity_guidance_run_is_rejected_on_resume():
    """Prove obsolete pre-ambiguity guidance hashes are rejected because they are not on allowlist."""
    existing = _manifest(
        FOUR_PASS_PROMPT_HASHES_BEFORE_AMBIGUITY_GUIDANCE,
        pipeline_version="four_pass_hierarchical_v1",
    )
    with pytest.raises(ValueError, match="mismatching prompt hashes"):
        validate_manifest_for_resume(
            existing,
            expected_benchmark="atant",
            expected_mode="four-pass",
            expected_pipeline_version="four_pass_hierarchical_v1",
            expected_hashes=get_four_pass_hashes(),
            expected_config_fingerprint="new-fingerprint",
            compatible_prompt_hashes=compatible_extraction_prompt_hashes(),
        )


def test_pre_list_pruning_run_can_resume_current_pipeline():
    """Prove historical v1 manifest with pre-list-pruning hashes can resume under expected v1 version."""
    existing = _manifest(
        FOUR_PASS_PROMPT_HASHES_BEFORE_LIST_PRUNING,
        pipeline_version="four_pass_hierarchical_v1",
    )

    validate_manifest_for_resume(
        existing,
        expected_benchmark="atant",
        expected_mode="four-pass",
        expected_pipeline_version="four_pass_hierarchical_v1",
        expected_hashes=get_four_pass_hashes(),
        expected_config_fingerprint="new-fingerprint",
        compatible_prompt_hashes=compatible_extraction_prompt_hashes(),
    )


def test_v1_manifest_cannot_resume_under_v2_even_with_compatible_hashes():
    """Prove v1 manifest is rejected under v2 expected version even when prompt hashes match compatible_prompt_hashes."""
    legacy_hashes = FOUR_PASS_PROMPT_HASHES_BEFORE_LIST_PRUNING
    v1_manifest = _manifest(legacy_hashes, pipeline_version="four_pass_hierarchical_v1")

    with pytest.raises(ValueError, match=r"pipeline version"):
        validate_manifest_for_resume(
            v1_manifest,
            expected_benchmark="atant",
            expected_mode="four-pass",
            expected_pipeline_version=FOUR_PASS_PIPELINE_VERSION,
            expected_hashes=get_four_pass_hashes(),
            compatible_prompt_hashes=compatible_extraction_prompt_hashes(),
        )


def test_unknown_prompt_contract_still_rejects_migration():
    known_legacy_hashes = {
        "user": "known-user",
        "assistant": "known-assistant",
        "mapping": "known-mapping",
        "pruning": "known-pruning",
    }
    existing = _manifest(
        {
            **known_legacy_hashes,
            "mapping": "unknown-mapping",
        },
        pipeline_version="four_pass_hierarchical_v1",
    )

    with pytest.raises(ValueError, match="mismatching prompt hashes"):
        validate_manifest_for_resume(
            existing,
            expected_benchmark="atant",
            expected_mode="four-pass",
            expected_pipeline_version="four_pass_hierarchical_v1",
            expected_hashes={
                **known_legacy_hashes,
                "mapping": "current-mapping",
            },
            compatible_prompt_hashes=(known_legacy_hashes,),
        )


def test_phase7a_single_pipeline_version_owner_and_import_boundary():
    """Prove four-pass owners use the canonical pipeline version constant.

    The generic manifest contract must require its caller to provide a pipeline
    version; it must not import or default to the four-pass version.
    """
    assert FOUR_PASS_PIPELINE_VERSION == "four_pass_hierarchical_v6"

    src_root = Path(__file__).resolve().parents[2] / "src"
    contracts_file = src_root / "methods" / "tag_graph" / "ingestion" / "contracts.py"
    assert contracts_file.is_file(), f"contracts.py file missing at {contracts_file}"

    contracts_tree = ast.parse(contracts_file.read_text(encoding="utf-8"))
    forbidden_modules = {"pipeline", "prompts", "validation", "mapping", "pruning", "group_resolution", "evaluations"}

    for node in ast.walk(contracts_tree):
        imported_names: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.append(node.module)

        for imp in imported_names:
            segments = set(imp.split("."))
            forbidden_matches = segments.intersection(forbidden_modules)
            assert not forbidden_matches, f"Forbidden import segment(s) {forbidden_matches} in contracts.py line from '{imp}'"

    owner_files = [
        src_root / "methods" / "tag_graph" / "ingestion" / "pipeline_factory.py",
        src_root / "methods" / "tag_graph" / "ingestion" / "decision_audit.py",
        src_root / "methods" / "tag_graph" / "ingestion" / "method.py",
    ]

    valid_contracts_modules = {
        "src.methods.tag_graph.ingestion.contracts",
        "methods.tag_graph.ingestion.contracts",
        "tag_graph.ingestion.contracts",
        "ingestion.contracts",
        ".contracts",
    }

    for owner_file in owner_files:
        assert owner_file.is_file(), f"Owner file missing: {owner_file}"
        tree = ast.parse(owner_file.read_text(encoding="utf-8"))

        has_v2_import = False
        has_v2_reference = False

        class VersionASTVisitor(ast.NodeVisitor):
            def __init__(self):
                self.current_func = None

            def visit_FunctionDef(self, node):
                prev_func = self.current_func
                self.current_func = node.name
                self.generic_visit(node)
                self.current_func = prev_func

            def visit_AsyncFunctionDef(self, node):
                prev_func = self.current_func
                self.current_func = node.name
                self.generic_visit(node)
                self.current_func = prev_func

            def visit_ImportFrom(self, node):
                nonlocal has_v2_import
                if node.module in valid_contracts_modules:
                    for alias in node.names:
                        if alias.name == "FOUR_PASS_PIPELINE_VERSION" and (alias.asname is None or alias.asname == "FOUR_PASS_PIPELINE_VERSION"):
                            has_v2_import = True
                self.generic_visit(node)

            def visit_Constant(self, node):
                if isinstance(node.value, str):
                    if node.value in ("four_pass_hierarchical_v1", "four_pass_hierarchical_v2", "four_pass_hierarchical_v3", "four_pass_hierarchical_v4", "four_pass_hierarchical_v5", "four_pass_hierarchical_v6"):
                        pytest.fail(
                            f"Active owner {owner_file.name} in function '{self.current_func}' "
                            f"hardcodes version string literal '{node.value}' (must import FOUR_PASS_PIPELINE_VERSION)"
                        )
                self.generic_visit(node)

            def visit_Name(self, node):
                nonlocal has_v2_reference
                if node.id == "FOUR_PASS_PIPELINE_VERSION" and isinstance(node.ctx, ast.Load):
                    has_v2_reference = True
                self.generic_visit(node)

        visitor = VersionASTVisitor()
        visitor.visit(tree)

        assert has_v2_import, f"Active owner {owner_file.name} must import FOUR_PASS_PIPELINE_VERSION from contracts.py"
        assert has_v2_reference, f"Active owner {owner_file.name} must reference FOUR_PASS_PIPELINE_VERSION"

    from src.methods.tag_graph.ingestion import decision_audit
    from src.methods.tag_graph.ingestion import manifest
    from src.ingestion import manifest as neutral_manifest
    from src.methods.tag_graph.ingestion.pipeline_factory import create_case_ingestion_pipeline

    assert getattr(decision_audit, "FOUR_PASS_PIPELINE_VERSION", None) == FOUR_PASS_PIPELINE_VERSION
    assert not hasattr(neutral_manifest, "FOUR_PASS_PIPELINE_VERSION")
    assert inspect.signature(manifest.validate_manifest_for_resume).parameters[
        "expected_pipeline_version"
    ].default is inspect.Parameter.empty
    assert inspect.signature(create_case_ingestion_pipeline).parameters["pipeline_version"].default == FOUR_PASS_PIPELINE_VERSION


def test_phase7a_prompt_manifest_exact_shape_and_sources():
    """Prove extraction_prompt_hashes returns user, assistant, mapping, pruning using 16-char sha256 prefixes.

    Independently calculates hashes from USER_CONCEPT_PROMPT, ASSISTANT_CONCEPT_PROMPT, CONCEPT_MAPPING_PROMPT, and GROUP_RESOLUTION_PROMPT.
    """
    def _expected_hash(prompt_text: str) -> str:
        return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]

    expected_user = _expected_hash(prompts.USER_CONCEPT_PROMPT)
    expected_assistant = _expected_hash(prompts.ASSISTANT_CONCEPT_PROMPT)
    expected_mapping = _expected_hash(prompts.CONCEPT_MAPPING_PROMPT)
    expected_pruning = _expected_hash(prompts.GROUP_RESOLUTION_PROMPT)

    hashes = extraction_prompt_hashes()
    assert tuple(hashes.keys()) == ("user", "assistant", "mapping", "pruning"), (
        f"Expected exact keys ('user', 'assistant', 'mapping', 'pruning'), got {tuple(hashes.keys())!r}"
    )
    assert hashes["user"] == expected_user, f"User prompt hash mismatch: {hashes['user']} vs {expected_user}"
    assert hashes["assistant"] == expected_assistant, f"Assistant prompt hash mismatch: {hashes['assistant']} vs {expected_assistant}"
    assert hashes["mapping"] == expected_mapping, f"Mapping prompt hash mismatch: {hashes['mapping']} vs {expected_mapping}"
    assert hashes["pruning"] == expected_pruning, f"Pruning prompt hash mismatch: {hashes['pruning']} vs {expected_pruning}"
    assert "collision" not in hashes
    assert len(hashes) == 4


@pytest.mark.parametrize(
    "case_id, pipeline_version, hash_mutator, expected_pass, err_pattern",
    [
        ("identical_v2_exact_four_hashes_succeeds", FOUR_PASS_PIPELINE_VERSION, lambda h: h, True, None),
        ("v1_manifest_under_v2_fails", "four_pass_hierarchical_v1", lambda h: h, False, r"pipeline version"),
        ("missing_user_hash_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {k: v for k, v in h.items() if k != "user"}, False, r"prompt hashes"),
        ("missing_assistant_hash_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {k: v for k, v in h.items() if k != "assistant"}, False, r"prompt hashes"),
        ("missing_mapping_hash_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {k: v for k, v in h.items() if k != "mapping"}, False, r"prompt hashes"),
        ("missing_pruning_hash_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {k: v for k, v in h.items() if k != "pruning"}, False, r"prompt hashes"),
        ("arbitrary_extra_key_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {**h, "extra_key": "val"}, False, r"prompt hashes"),
        ("obsolete_collision_key_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {**h, "collision": "old_val"}, False, r"prompt hashes"),
        ("user_hash_changed_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {**h, "user": "changed_user_1234"}, False, r"prompt hashes"),
        ("assistant_hash_changed_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {**h, "assistant": "changed_asst_1234"}, False, r"prompt hashes"),
        ("mapping_hash_changed_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {**h, "mapping": "changed_map_12345"}, False, r"prompt hashes"),
        ("pruning_hash_changed_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {**h, "pruning": "changed_prun_1234"}, False, r"prompt hashes"),
        ("r3_five_key_fixture_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {**h, "collision": "col_123456789012"}, False, r"prompt hashes"),
        ("malformed_key_shape_fails", FOUR_PASS_PIPELINE_VERSION, lambda h: {**h, "malformed": 123}, False, r"prompt hashes"),
    ],
    ids=[
        "identical_v2_exact_four_hashes_succeeds",
        "v1_manifest_under_v2_fails",
        "missing_user_hash_fails",
        "missing_assistant_hash_fails",
        "missing_mapping_hash_fails",
        "missing_pruning_hash_fails",
        "arbitrary_extra_key_fails",
        "obsolete_collision_key_fails",
        "user_hash_changed_fails",
        "assistant_hash_changed_fails",
        "mapping_hash_changed_fails",
        "pruning_hash_changed_fails",
        "r3_five_key_fixture_fails",
        "malformed_key_shape_fails",
    ],
)
def test_phase7a_manifest_version_and_hash_rejection_matrix(
    case_id: str,
    pipeline_version: str,
    hash_mutator: Any,
    expected_pass: bool,
    err_pattern: str | None,
):
    """Prove exact v2 version and 4-prompt hash validation matrix with exact ValueError boundary."""
    valid_hashes = extraction_prompt_hashes()
    manifest_hashes = hash_mutator(valid_hashes)

    existing = IngestionManifest(
        manifest_version=2,
        benchmark="atant",
        case_id="case-1",
        ingestion_mode="four-pass",
        rendering_mode="default",
        input_modality="text",
        pipeline_version=pipeline_version,
        prompt_hashes=manifest_hashes,
        provider="dummy",
        model="dummy",
        config_fingerprint="fingerprint",
    )

    if expected_pass:
        validate_manifest_for_resume(
            existing,
            expected_benchmark="atant",
            expected_mode="four-pass",
            expected_case_id="case-1",
            expected_provider="dummy",
            expected_model="dummy",
            expected_pipeline_version=FOUR_PASS_PIPELINE_VERSION,
            expected_hashes=valid_hashes,
            expected_config_fingerprint="fingerprint",
        )
    else:
        with pytest.raises(ValueError, match=err_pattern):
            validate_manifest_for_resume(
                existing,
                expected_benchmark="atant",
                expected_mode="four-pass",
                expected_case_id="case-1",
                expected_provider="dummy",
                expected_model="dummy",
                expected_pipeline_version=FOUR_PASS_PIPELINE_VERSION,
                expected_hashes=valid_hashes,
                expected_config_fingerprint="fingerprint",
            )


def test_phase7a_v2_bundle_absent_from_historical_compatibility_allowlist():
    """Prove exact v2 prompt bundle is absent from historical compatible_extraction_prompt_hashes().

    Verifies that passing compatible_extraction_prompt_hashes() cannot bypass a mismatching v2 manifest.
    """
    v2_hashes = extraction_prompt_hashes()
    allowlist = compatible_extraction_prompt_hashes()

    assert v2_hashes not in allowlist, "v2 prompt bundle must NOT be added to historical compatibility allowlist"

    existing_v2_manifest = IngestionManifest(
        manifest_version=2,
        benchmark="atant",
        case_id="case-1",
        ingestion_mode="four-pass",
        rendering_mode="default",
        input_modality="text",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes=v2_hashes,
        provider="dummy",
        model="dummy",
        config_fingerprint="fingerprint",
    )

    different_expected_hashes = {**v2_hashes, "mapping": "different_hash_12"}

    with pytest.raises(ValueError, match="mismatching prompt hashes"):
        validate_manifest_for_resume(
            existing_v2_manifest,
            expected_benchmark="atant",
            expected_mode="four-pass",
            expected_case_id="case-1",
            expected_provider="dummy",
            expected_model="dummy",
            expected_pipeline_version=FOUR_PASS_PIPELINE_VERSION,
            expected_hashes=different_expected_hashes,
            expected_config_fingerprint="fingerprint",
            compatible_prompt_hashes=allowlist,
        )


def test_phase7a1_runtime_factory_pipeline_version_propagation(
    tmp_path: Path,
):
    """Prove FourPassIngestionMethod pipeline factory closure passes FOUR_PASS_PIPELINE_VERSION down without runtime NameError."""
    from unittest.mock import MagicMock, patch
    from src.ingestion.contracts import (
        CacheMode,
        CaseIngestionContext,
        IngestionCaseInput,
        IngestionRunConfig,
    )
    from src.ingestion.deferred_runtime import DeferredRetryConfig
    from src.ingestion.output import NullIngestionOutput
    from src.methods.tag_graph.ingestion.method import FourPassIngestionMethod
    from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings

    settings = FourPassIngestionSettings(
        provider="openai",
        model="gpt-4o",
        cache_mode=CacheMode.DEFAULT,
        provider_attempts=1,
        validation_attempts=1,
        model_context_limit=65536,
        model_output_limit=32768,
    )
    method = FourPassIngestionMethod(settings=settings)
    dummy_llm = MagicMock()
    dummy_llm.model_name = "gpt-4o"
    case_dir = tmp_path / "case_test"
    case_dir.mkdir(parents=True, exist_ok=True)

    with patch("src.methods.tag_graph.ingestion.method.create_case_ingestion_pipeline") as mock_create:
        ctx = CaseIngestionContext(
            client=dummy_llm,
            case_dir=case_dir,
            log_fn=print,
        )
        config = IngestionRunConfig(
            source="test",
            cases=(),
            output_root=tmp_path,
            workers_per_slot=1,
            total_workers=1,
            authentication_slot_count=1,
            case_attempts=1,
            create_worker_client=lambda _worker_id: dummy_llm,
            output=NullIngestionOutput(),
            retry_failed_cases_until_complete=False,
            deferred_retry_config=DeferredRetryConfig(),
        )
        method_run = method.start_run(config)
        method_run.ingest_case(
            IngestionCaseInput(
                source="test",
                case_id="case_test",
                artifact_name="case_test",
                turns=(),
            ),
            ctx,
        )

        mock_create.assert_called_once()
        _, kwargs = mock_create.call_args
        assert kwargs.get("pipeline_version") == FOUR_PASS_PIPELINE_VERSION, (
            f"Expected pipeline_version={FOUR_PASS_PIPELINE_VERSION!r}, got {kwargs.get('pipeline_version')!r}"
        )
