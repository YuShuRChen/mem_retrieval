import json
import pytest
from pathlib import Path

from src.evaluations.evaluation.provenance import (
    resolve_corpus_provenance,
    CorpusProvenance,
)


def test_provenance_resolution(tmp_path):
    case1 = tmp_path / "case1"
    case2 = tmp_path / "case2"
    case1.mkdir()
    case2.mkdir()

    # 1. No manifests, default fallback
    prov = resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="longmemeval")
    assert prov.source == "longmemeval"
    assert prov.method == "unknown"
    assert prov.provenance_source == "unknown"

    prov_atant = resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="atant")
    assert prov_atant.method == "legacy"
    assert prov_atant.provenance_source == "legacy_fallback"

    # 2. Manifest exists
    manifest1 = {
        "benchmark": "longmemeval",
        "case_id": "case1",
        "ingestion_mode": "four-pass",
        "provider": "gemini",
        "model": "gemini-flash",
        "pipeline_version": "v1",
        "prompt_hashes": {"user": "123"},
    }
    manifest2 = dict(manifest1, case_id="case2")
    (case1 / "ingestion_manifest.json").write_text(json.dumps(manifest1))
    (case2 / "ingestion_manifest.json").write_text(json.dumps(manifest2))

    prov = resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="longmemeval")
    assert prov.method == "four-pass"
    assert prov.provider == "gemini"
    assert prov.model == "gemini-flash"
    assert prov.method_identity["pipeline_version"] == "v1"
    assert prov.method_identity["prompt_hashes"] == {"user": "123"}
    assert prov.provenance_source == "manifest"

    # 3. Explicit override matches manifest
    prov = resolve_corpus_provenance(
        case_dirs=[case1, case2],
        benchmark="longmemeval",
        explicit_ingestion_mode="four-pass"
    )
    assert prov.method == "four-pass"

    # 4. Explicit override conflicts with manifest
    with pytest.raises(ValueError, match="conflicts with manifest mode"):
        resolve_corpus_provenance(
            case_dirs=[case1, case2],
            benchmark="longmemeval",
            explicit_ingestion_mode="legacy"
        )

    # 5. Mixed benchmarks in manifests
    manifest_mixed = {
        "benchmark": "atant",
        "case_id": "case2",
        "ingestion_mode": "four-pass",
    }
    (case2 / "ingestion_manifest.json").write_text(json.dumps(manifest_mixed))
    with pytest.raises(ValueError, match="does not match selected benchmark"):
        resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="longmemeval")


def _write_v3_manifest(
    path: Path,
    *,
    source_identity=None,
    method_identity=None,
    continuation_history=None,
    case_id="c1",
) -> None:
    path.write_text(
        json.dumps(
            {
                "manifest_version": 3,
                "source": "locomo",
                "case_id": case_id,
                "method": "four-pass",
                "provider": "openai",
                "model": "some-model",
                "source_identity": source_identity if source_identity is not None else {},
                "method_identity": method_identity if method_identity is not None else {},
                "continuation_history": continuation_history if continuation_history is not None else [],
            }
        ),
        encoding="utf-8",
    )


def test_continuation_history_is_reported_but_not_compatibility_identity(tmp_path):
    case1 = tmp_path / "case1"
    case2 = tmp_path / "case2"
    case1.mkdir()
    case2.mkdir()
    identity = {
        "pipeline_version": "four_pass_hierarchical_v2",
        "policy_versions": {"evidence_matcher": "v4"},
    }
    _write_v3_manifest(
        case1 / "ingestion_manifest.json", method_identity=identity, case_id="case1"
    )
    _write_v3_manifest(
        case2 / "ingestion_manifest.json",
        method_identity=identity,
        continuation_history=[{"policy_versions": {"evidence_matcher": "v3"}}],
        case_id="case2",
    )

    provenance = resolve_corpus_provenance(
        case_dirs=[case1, case2], benchmark="locomo"
    )

    assert provenance.method_identity == identity
    assert provenance.continuation_history == {
        "case2": ({"policy_versions": {"evidence_matcher": "v3"}},),
    }


def test_unknown_identity_keys_survive_uniform_reconciliation(tmp_path):
    case1 = tmp_path / "case1"
    case2 = tmp_path / "case2"
    case1.mkdir()
    case2.mkdir()
    identity = {"rendering_mode": "raw_text", "custom": 1}
    _write_v3_manifest(case1 / "ingestion_manifest.json", source_identity=identity, case_id="case1")
    _write_v3_manifest(case2 / "ingestion_manifest.json", source_identity=identity, case_id="case2")

    prov = resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="locomo")

    assert prov.source_identity["custom"] == 1
    assert prov.source_identity["rendering_mode"] == "raw_text"


def test_empty_and_non_empty_identity_are_not_compatible(tmp_path):
    case1 = tmp_path / "case1"
    case2 = tmp_path / "case2"
    case1.mkdir()
    case2.mkdir()
    _write_v3_manifest(case1 / "ingestion_manifest.json", source_identity={}, case_id="case1")
    _write_v3_manifest(case2 / "ingestion_manifest.json", source_identity={"custom": 1}, case_id="case2")

    with pytest.raises(ValueError, match="Mixed source identities detected"):
        resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="locomo")


def test_divergent_identity_resolves_empty_when_policy_allows_mixing(tmp_path):
    from src.evaluations.evaluation.provenance import CorpusCompatibilityPolicy

    case1 = tmp_path / "case1"
    case2 = tmp_path / "case2"
    case1.mkdir()
    case2.mkdir()
    _write_v3_manifest(
        case1 / "ingestion_manifest.json",
        method_identity={"config_version": "a"},
        case_id="case1",
    )
    _write_v3_manifest(
        case2 / "ingestion_manifest.json",
        method_identity={"config_version": "b"},
        case_id="case2",
    )

    prov = resolve_corpus_provenance(
        case_dirs=[case1, case2],
        benchmark="locomo",
        policy=CorpusCompatibilityPolicy(require_same_method_identity=False),
    )

    # Divergent + allowed: an honest empty mapping, not one arbitrary manifest's.
    assert prov.method_identity == {}


def test_divergent_source_identity_reports_mixed_not_a_synthesized_default(tmp_path):
    """A genuinely mixed corpus must not look like it has one definite mode.

    Regression guard: _reconcile_identity's "policy allows mixing" path must
    stay distinguishable from "no manifests at all" -- both used to collapse
    to {}, which let the rendering_mode/input_modality fallback synthesize a
    confident-looking benchmark default for a corpus that actually disagrees.
    """
    from src.evaluations.evaluation.provenance import CorpusCompatibilityPolicy

    case1 = tmp_path / "case1"
    case2 = tmp_path / "case2"
    case1.mkdir()
    case2.mkdir()
    _write_v3_manifest(
        case1 / "ingestion_manifest.json",
        source_identity={"rendering_mode": "raw_text"},
        case_id="case1",
    )
    _write_v3_manifest(
        case2 / "ingestion_manifest.json",
        source_identity={"rendering_mode": "speaker_text"},
        case_id="case2",
    )

    prov = resolve_corpus_provenance(
        case_dirs=[case1, case2],
        benchmark="locomo",
        policy=CorpusCompatibilityPolicy(require_same_source_identity=False),
    )

    assert prov.source_identity["rendering_mode"] == "mixed"
    assert prov.source_identity["input_modality"] == "mixed"


def test_missing_source_identity_still_gets_benchmark_default(tmp_path):
    """No manifests at all is "missing", not "mixed" -- the benchmark default
    fallback should still apply, unlike the genuinely-divergent case above."""
    case_dir = tmp_path / "case_empty"
    case_dir.mkdir()

    prov = resolve_corpus_provenance(case_dirs=[case_dir], benchmark="locomo")

    assert prov.source_identity["rendering_mode"] == "speaker_caption"
    assert prov.source_identity["input_modality"] == "caption-augmented-text"


def test_default_policy_rejects_method_identity_mismatch(tmp_path):
    """Lock-in (post-reorg decision, recorded here on purpose): one evaluation
    corpus must have one complete method_identity. A v2-baseline case and a
    v3-variant case (e.g. differing only in pipeline_version) must never be
    silently mixed into one evaluation run under the DEFAULT policy -- they
    belong in separate pre-extracted roots, evaluated separately. This is a
    deliberate strictness decision, not an accidental side effect of the
    method_identity/source_identity redesign."""
    case1 = tmp_path / "case1"
    case2 = tmp_path / "case2"
    case1.mkdir()
    case2.mkdir()
    _write_v3_manifest(
        case1 / "ingestion_manifest.json",
        method_identity={"pipeline_version": "four_pass_hierarchical_v2"},
        case_id="case1",
    )
    _write_v3_manifest(
        case2 / "ingestion_manifest.json",
        method_identity={"pipeline_version": "four_pass_hierarchical_v3"},
        case_id="case2",
    )

    with pytest.raises(ValueError, match="Mixed ingestion method identities"):
        resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="locomo")


@pytest.mark.parametrize(
    "identity1,identity2",
    [
        pytest.param(
            {"pipeline_version": "four_pass_hierarchical_v2"},
            {"pipeline_version": "four_pass_hierarchical_v3"},
            id="pipeline_version_only",
        ),
        pytest.param(
            {"pipeline_version": "four_pass_hierarchical_v3", "prompt_hashes": {"user": "AAA"}},
            {"pipeline_version": "four_pass_hierarchical_v3", "prompt_hashes": {"user": "BBB"}},
            id="prompt_hashes_only",
        ),
        pytest.param(
            {"pipeline_version": "four_pass_hierarchical_v3", "config_fingerprint": "cfg1"},
            {"pipeline_version": "four_pass_hierarchical_v3", "config_fingerprint": "cfg2"},
            id="config_fingerprint_only",
        ),
        pytest.param(
            {
                "pipeline_version": "four_pass_hierarchical_v2",
                "prompt_hashes": {"user": "AAA"},
                "config_fingerprint": "cfg1",
            },
            {
                "pipeline_version": "four_pass_hierarchical_v3",
                "prompt_hashes": {"user": "BBB"},
                "config_fingerprint": "cfg2",
            },
            id="multiple_keys_diverge_at_once",
        ),
    ],
)
def test_opt_out_produces_empty_method_identity_across_divergence_flavors(
    tmp_path, identity1, identity2
):
    """require_same_method_identity=False must mean "allow all differences",
    not "allow only the one flavor of difference someone happened to test."
    Whatever key(s) diverge, the reconciled method_identity must come back
    empty -- an honest "no single identity asserted" -- never one arbitrary
    manifest's value construed as authoritative for the whole corpus."""
    from src.evaluations.evaluation.provenance import CorpusCompatibilityPolicy

    case1 = tmp_path / "case1"
    case2 = tmp_path / "case2"
    case1.mkdir()
    case2.mkdir()
    _write_v3_manifest(
        case1 / "ingestion_manifest.json",
        method_identity=identity1,
        case_id="case1",
    )
    _write_v3_manifest(
        case2 / "ingestion_manifest.json",
        method_identity=identity2,
        case_id="case2",
    )

    prov = resolve_corpus_provenance(
        case_dirs=[case1, case2],
        benchmark="locomo",
        policy=CorpusCompatibilityPolicy(require_same_method_identity=False),
    )

    assert prov.method_identity == {}
