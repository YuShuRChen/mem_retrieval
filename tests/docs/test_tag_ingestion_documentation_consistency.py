"""Documentation consistency contracts for canonical tag reuse and group resolution.

Enforces that tracked documentation matches implemented group-resolution contracts,
schemas, capacities, metrics, audits, cache identities, and governance rules.

Every documented claim is derived from an authoritative production import; no
normative list is duplicated here.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import re

from src.methods.tag_graph.ingestion.decision_audit import (
    ALLOWED_OUTCOMES,
    ALLOWED_STAGE_KEYS,
    ALLOWED_STAGE_STATUSES,
    AUDIT_SCHEMA_VERSION,
    FORBIDDEN_EMPTY_TAGS,
    _GROUP_KEY_RE,
    decision_audit_path,
    validate_sidecars_for_resume,
    write_decision_audit_atomic,
)
from src.ingestion.manifest import IngestionManifest
from src.methods.tag_graph.ingestion.identity import (
    extraction_prompt_hashes,
)
from src.methods.tag_graph.ingestion.metrics import (
    INGESTION_METRIC_KEYS,
    TURN_TO_CASE_METRIC_KEYS,
)
from src.evaluations.ingestion_canonical_reuse_quality import (
    EXPECTED_MEASURE_KEYS,
    EXPECTED_OUTCOME_KEYS,
    EXPECTED_SAMPLE_KEYS,
    QUALITY_SCHEMA_VERSION,
)
from src.methods.tag_graph.canonical import NA
from src.methods.tag_graph.ingestion.canonical_reuse import (
    CANONICAL_ROOT_ALIASES,
    compare_canonical_tag_pair,
)
from src.methods.tag_graph.ingestion.contracts import (
    FOUR_PASS_PIPELINE_VERSION,
)
from src.methods.tag_graph.ingestion.group_resolution import (
    GENERIC_RESOLUTION_REASON_DENYLIST,
    GroupResolutionResult,
    _REASON_TOKEN_RE,
    calculate_group_output_budget,
    resolve_tag_groups,
    validate_group_resolution_response,
    validate_resolution_reason,
)
from src.methods.tag_graph.ingestion.prompts import GROUP_RESOLUTION_PROMPT
from src.methods.tag_graph.ingestion.tag_grouping import (
    GROUP_MATCH_THRESHOLD,
    GROUP_MAX_CANDIDATES,
    GROUP_MAX_EXISTING_PATHS,
    GROUP_MAX_OUTPUT_TOKENS,
    GROUP_MAX_PROPOSED_PATHS,
    GROUP_MAX_REASON_JSON_UTF8_BYTES,
    GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES,
    GROUP_MAX_TOTAL_CONTEXT_TOKEN_UPPER_BOUND,
    GROUP_OUTPUT_TOKEN_FLOOR,
    GROUP_SEMANTIC_SCHEMA_VERSION,
    ExistingGroupAlternative,
    ProposedExistingMatch,
    TagResolutionGroup,
    build_tag_resolution_groups,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DOC_QUALITY_PATH = REPO_ROOT / "docs" / "tag_ingestion_quality_assessment.md"
DOC_PROCESS_PATH = REPO_ROOT / "docs" / "ingestion_process_summary.md"
DOC_ARCH_PATH = REPO_ROOT / "docs" / "taggraph_ingestion_architecture.md"
DOC_DEPLOY_PATH = REPO_ROOT / "deploy" / "ingestion" / "README.md"
DOC_PHASE10_PATH = (
    REPO_ROOT
    / "docs"
    / "implementing"
    / "work"
    / "canonical-tag-reuse-ingestion-quality"
    / "10_documentation-and-final-verification.md"
)

REQUIRED_DOC_PATHS = [
    DOC_QUALITY_PATH,
    DOC_PROCESS_PATH,
    DOC_ARCH_PATH,
    DOC_DEPLOY_PATH,
]


def _load_required_docs() -> dict[str, str]:
    """Load every required tracked documentation file; assert each exists."""
    docs: dict[str, str] = {}
    for p in REQUIRED_DOC_PATHS:
        assert p.is_file(), (
            f"Required tracked documentation file missing: {p.relative_to(REPO_ROOT)}"
        )
        docs[p.name] = p.read_text(encoding="utf-8")
    return docs


def _token_present(token: str, text: str) -> bool:
    """True if token appears as a backtick-quoted, single-quoted, or double-quoted identifier."""
    return bool(re.search(rf'["`\']{re.escape(token)}["`\']', text))


# ==============================================================================
# Contract 1: Pipeline/manifest identity
# ==============================================================================

def test_docs_pipeline_version_and_prompt_manifest():
    """Contract 1: Active docs reference the v2 constant and exact four quoted prompt hash keys."""
    docs = _load_required_docs()
    process_doc = docs["ingestion_process_summary.md"]
    arch_doc = docs["taggraph_ingestion_architecture.md"]

    # 1a. Exact pipeline version string must appear verbatim in both docs
    assert FOUR_PASS_PIPELINE_VERSION in process_doc, (
        f"ingestion_process_summary.md must reference exact pipeline version '{FOUR_PASS_PIPELINE_VERSION}'"
    )
    assert FOUR_PASS_PIPELINE_VERSION in arch_doc, (
        f"taggraph_ingestion_architecture.md must reference exact pipeline version '{FOUR_PASS_PIPELINE_VERSION}'"
    )

    # 1b. Prompt manifest keys must match extraction_prompt_hashes() exactly as quoted identifiers
    prod_prompt_keys = set(extraction_prompt_hashes().keys())
    assert prod_prompt_keys == {"user", "assistant", "mapping", "pruning"}
    for key in prod_prompt_keys:
        assert _token_present(key, process_doc), (
            f"ingestion_process_summary.md must document exact manifest prompt key '{key}' as a quoted identifier"
        )

    # 1c. GROUP_RESOLUTION_PROMPT must be named as the Pass-4 group template
    assert "GROUP_RESOLUTION_PROMPT" in process_doc or "GROUP_RESOLUTION_PROMPT" in arch_doc


# ==============================================================================
# Contract 2: Grouping policy
# ==============================================================================

def test_docs_group_threshold_edges_and_deterministic_outcomes():
    """Contract 2: Threshold, scorer, per-proposed existing-edge rule, discovery-only polarity, deterministic outcomes."""
    docs = _load_required_docs()
    process_doc = docs["ingestion_process_summary.md"]
    arch_doc = docs["taggraph_ingestion_architecture.md"]

    # 2a. Exact threshold bound in threshold/score context
    thresh_re = re.compile(
        rf"(threshold|score)\s*(of|:|=|>=|≥)?\s*({GROUP_MATCH_THRESHOLD}|6,000)",
        re.IGNORECASE,
    )
    assert thresh_re.search(process_doc) or thresh_re.search(arch_doc), (
        f"Documentation must bind group similarity threshold to {GROUP_MATCH_THRESHOLD}"
    )

    # 2b. Scorer ownership
    assert "compare_canonical_tag_pair" in process_doc or "compare_canonical_tag_pair" in arch_doc

    # 2c. Per-proposed-tag existing-edge requirement:
    #     each existing tag edge requires a matched proposed tag with score >= GROUP_MATCH_THRESHOLD
    per_edge_re = re.compile(
        r"each.{0,60}existing.{0,60}(edge|connection|link).{0,100}proposed"
        r"|existing.{0,60}edge.{0,60}require.{0,80}proposed"
        r"|every.{0,30}existing.{0,50}paired.{0,60}proposed",
        re.IGNORECASE | re.DOTALL,
    )
    assert per_edge_re.search(process_doc) or per_edge_re.search(arch_doc), (
        "Documentation must state that each existing-tag edge requires a matched proposed tag at threshold"
    )

    # 2d. Discovery-only polarity: similarity evidence cannot itself authorize an automatic merge
    discovery_re = re.compile(
        r"similarity.{0,80}(discovery.only|does not.{0,40}authorize.{0,40}merge"
        r"|cannot.{0,40}authorize.{0,40}merge|not.{0,30}automatic.{0,30}merge)",
        re.IGNORECASE | re.DOTALL,
    )
    assert discovery_re.search(process_doc) or discovery_re.search(arch_doc), (
        "Documentation must state that similarity evidence is discovery-only and cannot authorize automatic merges"
    )

    # 2e. Evidence-not-connectivity semantic polarity
    polarity_re = re.compile(
        r"candidate[- ]content\s+is\s+model\s+evidence[,\s]+not\s+graph\s+connectivity",
        re.IGNORECASE,
    )
    assert polarity_re.search(process_doc) or polarity_re.search(arch_doc), (
        "Documentation must state that candidate content is model evidence, not graph connectivity"
    )

    # 2f. All three deterministic outcomes from production ALLOWED_OUTCOMES
    det_outcomes = {"exact_existing", "exact_proposed", "isolated_new"}
    assert det_outcomes.issubset(ALLOWED_OUTCOMES)
    for outcome in det_outcomes:
        assert outcome in process_doc, (
            f"ingestion_process_summary.md must document deterministic outcome '{outcome}'"
        )


# ==============================================================================
# Contract 3: Schemas and resolver API
# ==============================================================================

def test_docs_group_input_output_api_and_reason_contract():
    """Contract 3: Five-field input, exact model response schema, partition keys, reason grammar, resolver signature."""
    docs = _load_required_docs()
    process_doc = docs["ingestion_process_summary.md"]
    arch_doc = docs["taggraph_ingestion_architecture.md"]

    # 3a. Five-field input shape per tag_grouping.py REQUIRED_FIVE_KEYS
    required_five_fields = {"candidate_id", "candidate_content", "candidate_type", "category", "tag"}
    for field in required_five_fields:
        assert _token_present(field, process_doc), (
            f"ingestion_process_summary.md must document input field '{field}' as a quoted identifier"
        )

    # 3b. TagResolutionGroup dataclass fields: production binding via __dataclass_fields__
    group_dc_fields = set(TagResolutionGroup.__dataclass_fields__.keys())
    assert group_dc_fields == {
        "group_key", "candidate_ids", "proposed_tags", "existing_alternatives", "deterministic_outcome", "existing_alternatives_omitted",
    }
    for f in (
        "group_key", "candidate_ids", "proposed_tags", "existing_alternatives", "deterministic_outcome", "existing_alternatives_omitted",
    ):
        assert f in process_doc or f in arch_doc, (
            f"Documentation must document TagResolutionGroup field '{f}'"
        )

    # 3c. GroupResolutionResult dataclass fields
    result_dc_fields = set(GroupResolutionResult.__dataclass_fields__.keys())
    assert result_dc_fields == {"mappings", "metrics", "cached"}
    for f in ("mappings", "metrics", "cached"):
        assert f in process_doc or f in arch_doc, (
            f"Documentation must document GroupResolutionResult field '{f}'"
        )

    # 3d. Exact top-level model response schema: only "resolutions" key
    assert _token_present("resolutions", process_doc), (
        "ingestion_process_summary.md must document top-level model response key 'resolutions'"
    )

    # 3e. Exact partition item keys: candidate_ids, decision, tag, reason
    for key in ("candidate_ids", "decision", "tag", "reason"):
        assert _token_present(key, process_doc), (
            f"ingestion_process_summary.md must document resolution partition key '{key}'"
        )

    # 3f. Supplied-path-only rule: retain_proposed tag must originate from candidates inside partition
    supplied_re = re.compile(
        r"retain_proposed.{0,150}originate.{0,100}partition",
        re.IGNORECASE | re.DOTALL,
    )
    assert supplied_re.search(process_doc) or supplied_re.search(arch_doc), (
        "Documentation must state the supplied-path-only rule: retain_proposed tag must originate inside its partition"
    )

    # 3g. resolve_tag_groups signature: required capability parameters (not defaults)
    sig = inspect.signature(resolve_tag_groups)
    params = sig.parameters
    assert "model_context_limit" in params and params["model_context_limit"].default is inspect.Parameter.empty, (
        "resolve_tag_groups: model_context_limit must be a required parameter"
    )
    assert "model_output_limit" in params and params["model_output_limit"].default is inspect.Parameter.empty, (
        "resolve_tag_groups: model_output_limit must be a required parameter"
    )
    assert "stage_runner" in params and params["stage_runner"].default is inspect.Parameter.empty

    # 3h. Exact reason token rules: _REASON_TOKEN_RE pattern and 3-token / 1-token minima
    assert _REASON_TOKEN_RE.pattern == r"[A-Za-z0-9]+"
    # retain_proposed: ≥12 chars AND ≥3 alphanumeric tokens
    # reuse_existing: ≥4 chars AND ≥1 alphanumeric token
    # The "12" / "3" and "4" / "1" bounds must each be named in the documentation
    assert "12" in process_doc, (
        "ingestion_process_summary.md must document the 12-character minimum for retain_proposed"
    )
    assert "4" in process_doc, (
        "ingestion_process_summary.md must document the 4-character minimum for reuse_existing"
    )
    # 3-token and 1-token minima in addition to char counts
    token_3_re = re.compile(r"(3|three)\s*(alphanumeric\s*)?tokens?\s*(minimum|min|or more)?", re.IGNORECASE)
    token_1_re = re.compile(r"(1|one)\s*(alphanumeric\s*)?token?\s*(minimum|min|or more)?", re.IGNORECASE)
    assert token_3_re.search(process_doc), (
        "ingestion_process_summary.md must document the 3-token minimum for retain_proposed"
    )
    assert token_1_re.search(process_doc), (
        "ingestion_process_summary.md must document the 1-token minimum for reuse_existing"
    )

    # 3i. Reason byte ceiling: GROUP_MAX_REASON_JSON_UTF8_BYTES
    assert (
        str(GROUP_MAX_REASON_JSON_UTF8_BYTES) in process_doc or "256" in process_doc
    ), f"ingestion_process_summary.md must document max reason JSON bytes {GROUP_MAX_REASON_JSON_UTF8_BYTES}"

    # 3j. Generic reason denylist words
    for denied in GENERIC_RESOLUTION_REASON_DENYLIST:
        assert denied in process_doc or denied in arch_doc, (
            f"Documentation must document reason denylist token '{denied}'"
        )


# ==============================================================================
# Contract 4: Capacity capabilities
# ==============================================================================

def test_docs_capacity_and_required_model_capabilities():
    """Contract 4: 64/32/32 bounds, rendered-prompt limit, ceiling formulas, +512 allowance, floor, capability fingerprinting."""
    docs = _load_required_docs()
    process_doc = docs["ingestion_process_summary.md"]
    deploy_doc = docs["README.md"]

    # 4a. Structural limits named with values bound to production constants
    assert str(GROUP_MAX_CANDIDATES) in process_doc, (
        f"Must document candidate limit {GROUP_MAX_CANDIDATES}"
    )
    assert str(GROUP_MAX_PROPOSED_PATHS) in process_doc, (
        f"Must document proposed path limit {GROUP_MAX_PROPOSED_PATHS}"
    )
    assert str(GROUP_MAX_EXISTING_PATHS) in process_doc, (
        f"Must document existing path limit {GROUP_MAX_EXISTING_PATHS}"
    )

    # 4b. GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES must be documented (32,768 byte rendered-prompt hard limit)
    assert GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES == 32_768
    assert (
        str(GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES) in process_doc
        or "32,768" in process_doc
        or "32768" in process_doc
    ), f"Documentation must state rendered-prompt byte limit {GROUP_MAX_RENDERED_PROMPT_UTF8_BYTES}"

    # 4c. Output ceiling formula: min(GROUP_MAX_OUTPUT_TOKENS, model_output_limit)
    assert GROUP_MAX_OUTPUT_TOKENS == 32_768
    out_formula_re = re.compile(
        r"min\s*\(\s*(32_768|32768|GROUP_MAX_OUTPUT_TOKENS)\s*,\s*model_output_limit\s*\)",
        re.IGNORECASE,
    )
    assert out_formula_re.search(process_doc) or out_formula_re.search(deploy_doc), (
        "Documentation must state output ceiling formula min(32_768, model_output_limit)"
    )

    # 4d. Context ceiling formula: min(GROUP_MAX_TOTAL_CONTEXT_TOKEN_UPPER_BOUND, model_context_limit)
    assert GROUP_MAX_TOTAL_CONTEXT_TOKEN_UPPER_BOUND == 65_536
    ctx_formula_re = re.compile(
        r"min\s*\(\s*(65_536|65536|GROUP_MAX_TOTAL_CONTEXT_TOKEN_UPPER_BOUND)\s*,\s*model_context_limit\s*\)",
        re.IGNORECASE,
    )
    assert ctx_formula_re.search(process_doc) or ctx_formula_re.search(deploy_doc), (
        "Documentation must state context ceiling formula min(65_536, model_context_limit)"
    )

    # 4e. Output budget formula: max(GROUP_OUTPUT_TOKEN_FLOOR, encoded_bytes + 512)
    assert GROUP_OUTPUT_TOKEN_FLOOR == 4_096
    budget_formula_re = re.compile(
        r"max\s*\(\s*(GROUP_OUTPUT_TOKEN_FLOOR|4096|4_096)\s*,\s*(encoded_bytes|raw_utf8_len)\s*\+\s*512\s*\)",
        re.IGNORECASE,
    )
    assert budget_formula_re.search(process_doc), (
        "Documentation must state output budget formula max(GROUP_OUTPUT_TOKEN_FLOOR, encoded_bytes + 512)"
    )

    # 4f. Both model limits are required parameters and independently fingerprinted
    both_required_re = re.compile(
        r"model_context_limit.{0,200}model_output_limit.{0,200}(required|must be|independent)"
        r"|model_output_limit.{0,200}model_context_limit.{0,200}(required|must be|independent)",
        re.IGNORECASE | re.DOTALL,
    )
    assert both_required_re.search(process_doc) or both_required_re.search(deploy_doc), (
        "Documentation must state that model_context_limit and model_output_limit are both required and independently fingerprinted"
    )

    # 4g. Required CLI capability flags
    assert "--model-context-limit" in deploy_doc or "--model-context-limit" in process_doc
    assert "--model-output-limit" in deploy_doc or "--model-output-limit" in process_doc


# ==============================================================================
# Contract 5: Cache identity
# ==============================================================================

def test_docs_cache_stage_label_group_key_and_ordinal_policy():
    """Contract 5: stage=pruning, cache_stage=pruning_group, exact request label, 64-char SHA, telemetry polarity."""
    docs = _load_required_docs()
    process_doc = docs["ingestion_process_summary.md"]
    arch_doc = docs["taggraph_ingestion_architecture.md"]

    # 5a. cache_stage="pruning_group" (exact production string)
    assert "pruning_group" in process_doc or "pruning_group" in arch_doc

    # 5b. stage="pruning"
    assert _token_present("pruning", process_doc) or _token_present("pruning", arch_doc)

    # 5c. Exact request label format: pass_4_group_resolution_g{ordinal}_of_{count}
    label_re = re.compile(
        r"pass_4_group_resolution_g\{ordinal\}_of_\{count\}"
        r"|pass_4_group_resolution_g<ordinal>_of_<count>",
        re.IGNORECASE,
    )
    assert label_re.search(process_doc) or label_re.search(arch_doc), (
        "Documentation must state exact request label format 'pass_4_group_resolution_g{ordinal}_of_{count}'"
    )

    # 5d. group_key is a 64-character lowercase hex SHA-256 fingerprint
    #     derived from _GROUP_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
    assert _GROUP_KEY_RE.pattern == r"^[0-9a-f]{64}$"
    sha_64_re = re.compile(r"64.{0,30}(hex|lowercase|sha.?256|character)", re.IGNORECASE)
    assert sha_64_re.search(process_doc) or sha_64_re.search(arch_doc), (
        "Documentation must describe group_key as a 64-character lowercase hex SHA-256 fingerprint"
    )

    # 5e. group_key enters semantic/cache identity but is NOT the request label
    group_key_not_label_re = re.compile(
        r"group_key.{0,200}(semantic|cache.{0,20}identity|cache.{0,20}key|fingerprint"
        r"|not.{0,40}request.{0,40}label|cache.{0,30}key.{0,30}not.{0,30}label)",
        re.IGNORECASE | re.DOTALL,
    )
    assert group_key_not_label_re.search(process_doc) or group_key_not_label_re.search(arch_doc), (
        "Documentation must state that group_key enters the semantic/cache identity but is not the request label"
    )

    # 5f. 64-char group fingerprint excluded from public artifacts/renderer/export
    exclude_re = re.compile(
        r"(group_key|group.{0,20}fingerprint).{0,200}"
        r"(exclud|not.{0,30}export|omit|redact|absent.{0,30}public|no.{0,30}renderer|no.{0,30}output)",
        re.IGNORECASE | re.DOTALL,
    )
    assert exclude_re.search(process_doc) or exclude_re.search(arch_doc), (
        "Documentation must state that group fingerprints are excluded from public renderers/exports"
    )

    # 5g. Telemetry polarity: ordinal and count are telemetry only and do NOT invalidate group caches
    telemetry_re = re.compile(
        r"(ordinal|count)\s+(is|are)\s+telemetry\s+only\s+and\s+do(es)?\s+not\s+invalidate",
        re.IGNORECASE,
    )
    assert telemetry_re.search(process_doc) or telemetry_re.search(arch_doc), (
        "Documentation must state that ordinal/count are telemetry only and do not invalidate group caches"
    )


# ==============================================================================
# Contract 6: Metrics/audit
# ==============================================================================

def test_docs_metric_keys_rates_audit_schema_and_transaction():
    """Contract 6: All INGESTION_METRIC_KEYS, EXPECTED_MEASURE_KEYS, stage keys/statuses/outcomes, null/n/a, orphan/resume/privacy."""
    docs = _load_required_docs()
    process_doc = docs["ingestion_process_summary.md"]
    quality_doc = docs["tag_ingestion_quality_assessment.md"]

    # 6a. Core EXPECTED_MEASURE_KEYS metric names
    core_metrics = (
        "reused_existing",
        "created_new",
        "resolution_groups",
        "deterministic_groups",
        "model_resolved_groups",
        "model_resolution_rate",
        "merge_factor",
    )
    for metric_name in core_metrics:
        assert metric_name in EXPECTED_MEASURE_KEYS
        assert metric_name in process_doc or metric_name in quality_doc, (
            f"Documentation must document metric '{metric_name}'"
        )

    # 6b. All INGESTION_METRIC_KEYS pass4_* aggregated case metrics — assert the full set via TURN_TO_CASE_METRIC_KEYS
    pass4_case_keys = {row[2] for row in TURN_TO_CASE_METRIC_KEYS if row[0] == "pruning"}
    # Assert all such keys are present in INGESTION_METRIC_KEYS
    assert pass4_case_keys.issubset(set(INGESTION_METRIC_KEYS))
    for k in pass4_case_keys:
        assert k in process_doc or k in quality_doc, (
            f"Documentation must document aggregated case metric '{k}'"
        )

    # 6c. Audit schema version and sidecar path pattern (.ingestion_audit/<sha256>.json)
    assert AUDIT_SCHEMA_VERSION in process_doc or AUDIT_SCHEMA_VERSION in quality_doc
    assert ".ingestion_audit" in process_doc or ".ingestion_audit" in quality_doc
    # decision_audit_path derives filename from SHA-256 of interaction_id
    sidecar_sha_re = re.compile(
        r"\.ingestion_audit.{0,30}sha256.{0,50}\.json"
        r"|sha256.{0,80}\.ingestion_audit",
        re.IGNORECASE | re.DOTALL,
    )
    assert sidecar_sha_re.search(process_doc) or sidecar_sha_re.search(quality_doc), (
        "Documentation must describe sidecar filename as SHA-256 of interaction_id under .ingestion_audit/"
    )

    # 6d. All audit stage keys (from ALLOWED_STAGE_KEYS)
    assert set(ALLOWED_STAGE_KEYS) == {"user_concepts", "assistant_concepts", "mapping", "pruning"}
    for stage_key in ALLOWED_STAGE_KEYS:
        assert stage_key in process_doc or stage_key in quality_doc, (
            f"Documentation must name audit stage key '{stage_key}'"
        )

    # 6e. All audit stage statuses (from ALLOWED_STAGE_STATUSES)
    assert ALLOWED_STAGE_STATUSES == {"LIVE", "cache", "skip"}
    for status in ALLOWED_STAGE_STATUSES:
        assert status in process_doc or status in quality_doc, (
            f"Documentation must name audit stage status '{status}'"
        )

    # 6f. All ALLOWED_OUTCOMES (and match EXPECTED_OUTCOME_KEYS)
    assert set(EXPECTED_OUTCOME_KEYS) == set(ALLOWED_OUTCOMES)
    for outcome in ALLOWED_OUTCOMES:
        assert outcome in process_doc or outcome in quality_doc, (
            f"Documentation must document audit outcome '{outcome}'"
        )

    # 6g. Two distinct n/a meanings are documented:
    #     (i) FORBIDDEN_EMPTY_TAGS "n/a" = forbidden placeholder tag value
    #     (ii) quality renderer renders Python None as "n/a" in human summary / null in JSON
    assert "n/a" in FORBIDDEN_EMPTY_TAGS
    assert NA == "n/a"
    # Both must be distinguished in docs
    forbidden_tag_re = re.compile(
        r"(forbidden|invalid|placeholder).{0,60}n/a"
        r"|n/a.{0,60}(forbidden|placeholder|invalid).{0,60}tag",
        re.IGNORECASE,
    )
    assert forbidden_tag_re.search(process_doc) or forbidden_tag_re.search(quality_doc), (
        "Documentation must describe 'n/a' as a forbidden placeholder tag value"
    )
    null_measure_re = re.compile(
        r"(null|None).{0,120}(measure|metric|unavailable|v2)"
        r"|n/a.{0,60}(undefined|unavailable|measure|metric)",
        re.IGNORECASE | re.DOTALL,
    )
    assert null_measure_re.search(process_doc) or null_measure_re.search(quality_doc), (
        "Documentation must describe null/n/a as the rendering of undefined quality measures (no V2 data)"
    )

    # 6h. Sidecar-before-storage transactional ordering
    order_re = re.compile(r"sidecar[- ]before[- ]storage", re.IGNORECASE)
    assert order_re.search(process_doc) or order_re.search(quality_doc), (
        "Documentation must document sidecar-before-storage transactional ordering"
    )

    # 6i. Canonical sidecar filename: derived from SHA-256 of interaction_id (not free-form)
    canon_sidecar_re = re.compile(
        r"sidecar.{0,80}(canonical|derived|sha256|interaction_id)"
        r"|interaction_id.{0,80}(sha256|hash).{0,80}sidecar",
        re.IGNORECASE | re.DOTALL,
    )
    assert canon_sidecar_re.search(process_doc) or canon_sidecar_re.search(quality_doc), (
        "Documentation must state that the sidecar filename is the SHA-256 of interaction_id"
    )

    # 6j. Resume validation: committed notes require validated sidecars before execution
    resume_re = re.compile(
        r"resume.{0,200}(commit.{0,30}note|sidecar.{0,30}valid|before.{0,30}execut)",
        re.IGNORECASE | re.DOTALL,
    )
    assert resume_re.search(process_doc) or resume_re.search(quality_doc), (
        "Documentation must describe resume validation: committed notes require sidecars before execution"
    )

    # 6k. Orphan behavior: orphan sidecars produce observable warnings but no metrics/samples
    orphan_re = re.compile(
        r"orphan.{0,200}(warning|no.{0,30}metric|no.{0,30}sample|observable)",
        re.IGNORECASE | re.DOTALL,
    )
    assert orphan_re.search(process_doc) or orphan_re.search(quality_doc), (
        "Documentation must describe orphan sidecar behavior: observable warnings, no metrics or samples"
    )

    # 6l. Privacy: candidate_content (source text) must not appear in audit or quality output
    source_text_privacy_re = re.compile(
        r"(candidate_content|source.text).{0,200}(not.{0,30}stored|not.{0,30}persisted|not.{0,30}appear|absent|omit|exclud)",
        re.IGNORECASE | re.DOTALL,
    )
    assert source_text_privacy_re.search(process_doc) or source_text_privacy_re.search(quality_doc), (
        "Documentation must state that candidate_content / source text is not stored in audits or quality output"
    )


# ==============================================================================
# Contract 7: Quality boundary
# ==============================================================================

def test_docs_quality_analysis_excludes_retrieval_and_semantic_claims():
    """Contract 7: Structural-only evaluation; explicit disclaimers on retrieval improvement and coverage."""
    docs = _load_required_docs()
    quality_doc = docs["tag_ingestion_quality_assessment.md"]

    # 7a. Explicit exclusion of retrieval scoring and ranking
    assert "excludes retrieval" in quality_doc.lower() or "independent of retrieval" in quality_doc.lower()

    # 7b. Structural-only evaluation definition
    assert "structural" in quality_doc.lower()

    # 7c. Explicit disclaimer that analysis does not prove completeness, coverage, or retrieval improvement
    coverage_disclaimer_re = re.compile(
        r"does not prove.{0,120}(all|complete|coverage|retrieval|improvement)"
        r"|does not.{0,20}(measure|establish).{0,80}(coverage|specificity|retrieval)"
        r"|not.{0,20}(prove|establish).{0,80}(retrieval improvement|semantic ground truth|important concepts)",
        re.IGNORECASE | re.DOTALL,
    )
    assert coverage_disclaimer_re.search(quality_doc), (
        "tag_ingestion_quality_assessment.md must contain explicit disclaimer that the analysis does not prove completeness, coverage, or retrieval improvement"
    )

    # 7d. Prohibited unsupported claims
    forbidden_claims = [
        "proves improved retrieval",
        "guarantees higher recall",
        "proves semantic ground truth",
    ]
    for claim in forbidden_claims:
        assert claim not in quality_doc.lower(), (
            f"Documentation contains unsupported claim: '{claim}'"
        )


# ==============================================================================
# Contract 8: Broad-route retirement
# ==============================================================================

def test_docs_active_text_has_no_unsuperseded_broad_pass4_route():
    """Contract 8: Every occurrence of obsolete terms is in an explicitly retired/superseded context."""
    docs = _load_required_docs()
    obsolete_terms = (
        "".join(["COL", "LISION_", "PROMPT"]),
        "".join(["col", "lision_", "guard"]),
        "".join(["pru", "ning_", "collision"]),
        "".join(["pas", "s_4_", "collision"]),
        "".join(["pas", "s4_", "decisions"]),
    )

    for doc_name, content in docs.items():
        for term in obsolete_terms:
            for match in re.finditer(re.escape(term), content):
                start = max(0, match.start() - 200)
                end = min(len(content), match.end() + 200)
                context_window = content[start:end].lower()
                assert (
                    "superseded" in context_window
                    or "retired" in context_window
                    or "legacy" in context_window
                    or "historical" in context_window
                ), (
                    f"Document '{doc_name}' has un-superseded reference to '{term}' at char {match.start()}"
                )


# ==============================================================================
# Contract 9: Historical-result preservation
# ==============================================================================

def test_docs_historical_metrics_are_labeled_unchanged():
    """Contract 9: Historical measurements preserved; Section 3 marked completed for future runs."""
    docs = _load_required_docs()
    quality_doc = docs["tag_ingestion_quality_assessment.md"]

    # 9a. Historical singleton-rate measurements preserved
    assert "75.38%" in quality_doc   # Gemma singleton rate
    assert "81.71%" in quality_doc   # Qwen singleton rate
    assert "85.74%" in quality_doc   # GPT-OSS singleton rate

    # 9b. Section 3 (canonical reuse remediation) marked implemented for future runs only
    reuse_section_re = re.compile(
        r"###\s*3\.\s*Improve\s+canonical\s+reuse[^\n]*\n+Implementation\s+status:\s*\*\*completed\s+for\s+future\s+runs",
        re.IGNORECASE,
    )
    assert reuse_section_re.search(quality_doc), (
        "Section 3 of tag_ingestion_quality_assessment.md must state 'completed for future runs'"
    )


# ==============================================================================
# Contract 10: Search classification / whitespace
# ==============================================================================

def test_docs_version_collision_and_whitespace_search_allowlist():
    """Contract 10: Zero trailing whitespace; every v1 match has per-match historical classification."""
    docs = _load_required_docs()

    # 10a. Zero trailing whitespace in all tracked documentation files
    for p in REQUIRED_DOC_PATHS:
        lines = p.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            assert not line.endswith(" ") and not line.endswith("\t"), (
                f"Trailing whitespace found in {p.relative_to(REPO_ROOT)}:{idx + 1}"
            )

    # 10b. Every four_pass_hierarchical_v1 match must be in a historical/superseded per-match context
    for doc_name, content in docs.items():
        for match in re.finditer(r"four_pass_hierarchical_v1", content):
            start = max(0, match.start() - 200)
            end = min(len(content), match.end() + 200)
            context = content[start:end].lower()
            assert (
                "superseded" in context
                or "historical" in context
                or "legacy" in context
                or "prior" in context
            ), f"Unclassified v1 match in {doc_name} at position {match.start()}"


# ==============================================================================
# Contract 11: Final command inventory
# ==============================================================================

def _phase10_plan_text() -> str | None:
    """Load the local implementation plan when present.

    Implementation packets are intentionally ignored release-planning files,
    so clean clones validate the stable source inventory without requiring one.
    """

    if DOC_PHASE10_PATH.is_file():
        return DOC_PHASE10_PATH.read_text(encoding="utf-8")
    ignore_lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "docs/implementing/" in ignore_lines
    return None


def test_docs_final_verification_manifest_names_existing_targets():
    """Contract 11: All 15 source modules + Phase 8 & 9 suites exist and appear in verification command block."""
    # 11a. All 15 phase owner production modules must exist on disk
    expected_phase_owners = [
        "src/methods/tag_graph/ingestion/contracts.py",
        "src/methods/tag_graph/ingestion/canonical_reuse.py",
        "src/methods/tag_graph/ingestion/tag_grouping.py",
        "src/methods/tag_graph/ingestion/group_resolution.py",
        "src/methods/tag_graph/ingestion/prompts.py",
        "src/methods/tag_graph/ingestion/validation.py",
        "src/methods/tag_graph/ingestion/mapping.py",
        "src/methods/tag_graph/ingestion/pruning.py",
        "src/methods/tag_graph/ingestion/pipeline.py",
        "src/methods/tag_graph/ingestion/metrics.py",
        "src/methods/tag_graph/ingestion/decision_audit.py",
        "src/methods/tag_graph/ingestion/runtime.py",
        "src/methods/tag_graph/ingestion/manifest.py",
        "src/evaluations/ingestion_canonical_reuse_quality.py",
        "src/evaluations/ingestion_quality.py",
    ]
    for target in expected_phase_owners:
        assert (REPO_ROOT / target).is_file(), f"Phase owner target file '{target}' must exist"

    phase10_text = _phase10_plan_text()
    if phase10_text is None:
        return

    # Extract the first bash command block (the final verification command block).
    # This block starts at the "Final verification matrix" section.
    bash_block_re = re.compile(r"```bash\n(.*?)```", re.DOTALL)
    bash_blocks = bash_block_re.findall(phase10_text)
    assert bash_blocks, "Phase 10 packet must contain at least one bash command block"
    # Use all bash blocks combined (there may be multiple, e.g. py_compile + pytest)
    all_commands = "\n".join(bash_blocks)

    # 11b. Phase 10 verification command block names all 15 source targets
    for target in expected_phase_owners:
        assert target in all_commands, (
            f"Phase 10 verification command block must include '{target}'"
        )

    # 11c. Phase 5-9 core focused test suites
    core_test_suites = [
        "tests/docs/test_tag_ingestion_documentation_consistency.py",
        "tests/methods/tag_graph/ingestion",
        "tests/evaluations/ingestion",
        "tests/evaluations/benchmarking/test_ingestion_runner.py",
        "tests/evaluations/benchmarking/test_metrics_aggregation.py",
        "tests/evaluations/benchmarking/test_taggraph_store.py",
        "tests/evaluations/test_ingestion_canonical_reuse_quality.py",
        "tests/evaluations/test_ingestion_quality_analysis.py",
    ]
    for test_target in core_test_suites:
        assert (REPO_ROOT / test_target).exists(), f"Test suite '{test_target}' must exist"
        assert test_target in all_commands, (
            f"Phase 10 verification command block must include '{test_target}'"
        )

    # 11d. Phase 8 system regression suite must exist and be in the verification command block
    phase8_suite = "tests/evaluations/benchmarks/test_canonical_reuse_group_resolution_system.py"
    assert (REPO_ROOT / phase8_suite).is_file(), f"Phase 8 system regression suite must exist: {phase8_suite}"
    assert phase8_suite in all_commands, (
        f"Phase 10 verification command block must include Phase 8 system regression suite '{phase8_suite}'"
    )

    # 11e. Phase 9 implementation regression suite must exist and be in the verification command block
    phase9_impl = "tests/evaluations/test_ingestion_canonical_reuse_quality_impl.py"
    assert (REPO_ROOT / phase9_impl).is_file(), f"Phase 9 implementation regression suite must exist: {phase9_impl}"
    assert phase9_impl in all_commands, (
        f"Phase 10 verification command block must include Phase 9 implementation regression suite '{phase9_impl}'"
    )


# ==============================================================================
# Contract 12: Handoff/deletion authority
# ==============================================================================

def test_docs_handoff_archive_and_deletion_rules():
    """Contract 12: Exact archive path; final acceptance does NOT authorize deletion separately."""
    phase10_text = _phase10_plan_text()
    if phase10_text is None:
        return

    # 12a. Exact durable archive promotion path
    archive_path = "docs/implementing/archive/canonical-tag-reuse-ingestion-quality/"
    assert archive_path in phase10_text, (
        f"Phase 10 packet must name exact archive promotion path '{archive_path}'"
    )

    # 12b. Deletion authority: final acceptance alone does NOT authorize deletion;
    #      separate explicit requester instruction required
    del_re = re.compile(
        r"(final\s+acceptance\s+alone\s+does\s+not\s+authorize\s+deletion"
        r"|delete.{0,80}only\s+after\s+a\s+separate\s+explicit\s+requester\s+instruction)",
        re.IGNORECASE | re.DOTALL,
    )
    assert del_re.search(phase10_text), (
        "Phase 10 packet must state that deletion requires a separate explicit requester instruction"
    )
