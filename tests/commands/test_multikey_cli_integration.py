import threading
from dataclasses import dataclass
from pathlib import Path

from src.benchmarks.contracts import BenchmarkCase
from src.ingestion.contracts import IngestionCaseResult
from src.commands.ingest_benchmark import main


@dataclass(frozen=True)
class FakeClient:
    marker: int
    model_name: str = "test-model"


class FakeLongMemEvalAdapter:
    name = "longmemeval"

    def __init__(self, cases):
        self.cases = cases
        self.load_calls = []

    def load_cases(self, dataset_path, split="default"):
        self.load_calls.append((Path(dataset_path), split))
        return list(self.cases)

    def output_case_name(self, case):
        return case.case_id


def test_canonical_cli_multikey_run_and_resume(
    monkeypatch,
    tmp_path,
    capsys,
):
    secrets = ("SECRET_STAGE7_ALPHA", "SECRET_STAGE7_BETA")
    cases = tuple(
        BenchmarkCase(
            benchmark="longmemeval",
            case_id=f"case-{index}",
            display_name=f"Case {index}",
        )
        for index in range(8)
    )
    adapter = FakeLongMemEvalAdapter(cases)
    created_keys = []
    clients = []
    key_by_client_identity = {}
    observations = []
    observation_lock = threading.Lock()
    first_workers_started = threading.Barrier(4)

    def fake_get_llm(_provider, _model, *, api_key, **_kwargs):
        created_keys.append(api_key)
        client = FakeClient(marker=len(clients))
        clients.append(client)
        key_by_client_identity[id(client)] = api_key
        return client

    def fake_pipeline_factory(*, llm, **_kwargs):
        return llm

    def fake_ingest_case(runner, case, *, output_dir):
        client = runner.pipeline_factory(
            case_dir=output_dir,
            log_fn=lambda _message: None,
        )
        worker_id = runner.progress_reporter.worker_id
        with observation_lock:
            observations.append((case.case_id, worker_id, id(client)))
            observation_number = len(observations)
        if observation_number <= 4:
            first_workers_started.wait(timeout=2)

        note_path = output_dir / "2026-07-24-001-note.md"
        note_path.write_text("tags: []\n", encoding="utf-8")
        return IngestionCaseResult(
            source=case.source,
            case_id=case.case_id,
            output_dir=output_dir,
            processed_count=1,
            metrics={},
        )

    monkeypatch.setattr(
        "src.commands.ingest_benchmark.get_builtin_adapter",
        lambda _name: adapter,
    )
    monkeypatch.setattr(
        "src.llm.factory.get_llm",
        fake_get_llm,
    )
    monkeypatch.setattr(
        "src.methods.tag_graph.ingestion.method.create_case_ingestion_pipeline",
        fake_pipeline_factory,
    )
    monkeypatch.setattr(
        "src.methods.tag_graph.ingestion.runtime.FourPassCaseRunner.ingest_case",
        fake_ingest_case,
    )
    # This test replaces the case runner with a worker/key observation stub.
    # The stub intentionally creates neither benchmark interactions nor
    # canonical decision audits, so resume-integrity validation is outside the
    # behavior under test here.
    monkeypatch.setattr(
        "src.methods.tag_graph.ingestion.method.validate_sidecars_for_resume",
        lambda **_kwargs: None,
    )

    dataset = tmp_path / "dataset.json"
    dataset.write_text("[]", encoding="utf-8")
    output_root = tmp_path / "output"
    common_args = [
        "--benchmark", "longmemeval",
        "--dataset", str(dataset),
        "--output-root", str(output_root),
        "--provider", "openai",
        "--model", "test-model",
        "--workers", "2",
        "--model-context-limit", "65536",
        "--model-output-limit", "32768",
    ]
    main([
        *common_args,
        "--api-key", secrets[0],
        "--api-key", secrets[1],
    ])

    first_run = list(observations)
    assert len(first_run) == len(cases)
    assert {case_id for case_id, _, _ in first_run} == {
        case.case_id for case in cases
    }
    assert {worker_id for _, worker_id, _ in first_run} == {0, 1, 2, 3}
    assert created_keys.count(secrets[0]) == 2
    assert created_keys.count(secrets[1]) == 2
    identities_by_worker = {}
    for _case_id, worker_id, client_identity in first_run:
        identities_by_worker.setdefault(worker_id, set()).add(client_identity)
        expected_key = secrets[worker_id // 2]
        assert key_by_client_identity[client_identity] == expected_key
    assert all(
        len(identities) == 1
        for identities in identities_by_worker.values()
    )

    # A different key count retains compatible manifests and completes resume.
    main([*common_args, "--api-key", secrets[0]])
    assert len(observations) == len(cases) * 2

    generated_files = [
        path
        for path in output_root.rglob("*")
        if path.is_file()
    ]
    assert len(list(output_root.rglob("*-note.md"))) == len(cases)
    captured = capsys.readouterr()
    public_surfaces = [
        captured.out,
        captured.err,
        repr(first_run),
        *(str(path) for path in generated_files),
    ]
    assert all(
        secret not in surface
        for secret in secrets
        for surface in public_surfaces
    )
    assert all(
        secret.encode("utf-8") not in path.read_bytes()
        for secret in secrets
        for path in generated_files
    )
