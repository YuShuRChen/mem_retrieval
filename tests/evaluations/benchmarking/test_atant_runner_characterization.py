from tests.ingestion_helpers import normalize_benchmark_case
import unittest
from pathlib import Path
from datetime import date, datetime

from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
)
from src.ingestion.contracts import (
    IngestionCaseResult,
    InteractionIngestionResult,
)
from src.methods.tag_graph.ingestion.contracts import StageStatus, TurnIngestionResult
from src.methods.tag_graph.ingestion.runtime import (
    FourPassCaseRunner,
    FourPassIngestionConfig,
)
from src.ingestion.contracts import IngestionProgressSink as IngestionProgressReporter
from src.benchmarks.atant import AtantAdapter

class FakePipeline:
    def __init__(self):
        self.processed = []
        
    def process_turn(self, turn, current_tags, context_log, status_callback):
        self.processed.append(turn)
        return TurnIngestionResult(
            user_concepts=[],
            assistant_concepts=[],
            candidates=[],
            mappings=[],
            proposed_mappings=[],
            tags={"who": [], "what": [], "when": [], "where": [], "why": [], "extra": []},
            stage_status=StageStatus("LIVE", "LIVE", "LIVE", "LIVE"),
            metrics={"mapping": {}, "pruning": {}},
            has_memory_worthy_content=True
        )

class FakeStore:
    def __init__(self):
        self.turns = []

    def remember_turn(self, *, conversation_text, response_json, note_date, note_ordinal=None):
        self.turns.append((conversation_text, response_json, note_date, note_ordinal))
        return Path("dummy.md")

    def current_tags(self):
        return []

class TestAtantRunnerCharacterization(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/atant/minimal.jsonl"
        self.adapter = AtantAdapter()

    def test_atant_runner_ingestion_characterization(self):
        # 38. Characterize runner mapping behavior for ATANT
        cases = self.adapter.load_cases(self.fixture_path, split="core")
        self.assertEqual(len(cases), 1)
        case = cases[0]

        pipeline = FakePipeline()
        store = FakeStore()

        runner = FourPassCaseRunner(
            pipeline_factory=lambda case_dir, log_fn: pipeline,
            store_factory=lambda case_dir: store,
            config=FourPassIngestionConfig(
                resume=True,
                candidate_free_tag="system/no_memory_worthy_content"
            )
        )

        result = runner.ingest_case(normalize_benchmark_case(case), output_dir=Path("/tmp/atant_runner_test"))

        # Verify correct number of interactions (filtered empty user turns)
        self.assertEqual(len(result.interactions), 6)
        
        # Verify first interaction: conversation text and date
        self.assertEqual(store.turns[0][0], "### User\nI started my new hobby of playing chess.")
        self.assertEqual(store.turns[0][2], date(2026, 1, 5))
        self.assertEqual(store.turns[0][3], 1) # ordinal 1

        # Verify second interaction: conversation text and date
        self.assertEqual(store.turns[1][0], "### User\nI played chess with Bob.")
        self.assertEqual(store.turns[1][2], date(2026, 1, 13))
        self.assertEqual(store.turns[1][3], 1) # ordinal 1
        
        # 39. Verification assertion note
        # Phase 7 verifies input and storage identity parity.
        # It does not assert extraction-output parity because the legacy ATANT
        # extractor and four-pass pipeline are different algorithms.
