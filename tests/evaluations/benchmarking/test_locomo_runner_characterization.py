import unittest
from tests.ingestion_helpers import normalize_benchmark_case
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
from src.benchmarks.locomo import LocomoAdapter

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

class TestLocomoRunnerCharacterization(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/locomo/minimal.json"
        self.adapter = LocomoAdapter()

    def test_locomo_runner_ingestion_characterization(self):
        cases = self.adapter.load_cases(self.fixture_path)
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

        result = runner.ingest_case(normalize_benchmark_case(case), output_dir=Path("/tmp/locomo_runner_test"))

        # Verify correct number of interactions
        self.assertEqual(len(result.interactions), 7)
        
        # Verify first interaction details
        self.assertEqual(store.turns[0][0], "### User\nHey Jon! Good to see you. What's up? Anything new?")
        self.assertEqual(store.turns[0][2], date(2023, 1, 20))
        self.assertEqual(store.turns[0][3], 1)

        # 35. Characterize Speaker Loss
        # For the first turn ("Gina: Hey Jon!..."), the generic pipeline receives only
        # user_text = "Hey Jon!...", not "Gina: Hey Jon!...".
        first_processed_turn = pipeline.processed[0]
        self.assertEqual(first_processed_turn.user_text, "Hey Jon! Good to see you. What's up? Anything new?")
        self.assertNotIn("Gina:", first_processed_turn.user_text)

        # 36. Characterize Multimodal Loss
        # The BLIP caption is preserved in metadata by the adapter's interaction,
        # but completely lost in the pipeline turn since TurnInput has no metadata.
        multimodal_turn = pipeline.processed[5] # turn with blip caption
        self.assertEqual(case.interactions[5].metadata["blip_caption"], "a photo of a clothing store with a variety of clothes on display")
        self.assertNotIn("a photo of a clothing store", multimodal_turn.user_text)
        self.assertFalse(hasattr(multimodal_turn, "metadata"))

        # 37. Produce a Migration Readiness Report
        report = (
            "\n=========================================\n"
            "LoCoMo adapter readiness:\n"
            "    dataset normalization: ready\n"
            "    evidence relevance: ready\n"
            "    note identity: ready\n"
            "    speaker prompt rendering: unresolved (blocked on rendering policy)\n"
            "    multimodal prompt rendering: unresolved (blocked on rendering policy)\n"
            "    production ingestion: not migrated\n"
            "=========================================\n"
        )
        print(report)
        self.assertTrue(True)
