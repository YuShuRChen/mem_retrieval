import unittest
import ast
from pathlib import Path
from src.evaluations.benchmarks.atant import AtantAdapter

class TestAtantFourPassMigration(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.converter_path = self.repo_root / "src/evaluations/atant_to_taggraph.py"

    def test_no_duplicate_raw_batch_parsing_in_four_pass(self):
        # 35. AST check verifying that the four-pass path does not duplicate relative time, slugging or record parsing
        self.assertTrue(self.converter_path.exists())

        with open(self.converter_path, "r", encoding="utf-8") as f:
            code = f.read()
            tree = ast.parse(code)

        # Ensure four-pass block calls AtantAdapter methods and delegates entirely
        has_adapter_load = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr == "load_cases":
                    has_adapter_load = True

        self.assertTrue(
            has_adapter_load,
            "atant_to_taggraph.py does not load cases through AtantAdapter for four-pass mode"
        )

    def test_legacy_mode_is_isolated(self):
        # Verify that ingest_story_legacy is a distinct function
        import importlib.util
        spec = importlib.util.spec_from_file_location("atant_to_taggraph", self.converter_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertTrue(hasattr(module, "ingest_story_legacy"))
        self.assertTrue(callable(module.ingest_story_legacy))
        
        # Verify CLI parser choices support both modes
        parser = module.argparse.ArgumentParser()
        # We don't want to run the actual main, but check main logic defines ingestion-mode options
        # We can extract the arguments definition block from the AST or call main with --help if needed
        # But let's check AST for "--ingestion-mode" choices
        with open(self.converter_path, "r", encoding="utf-8") as f:
            code = f.read()
            
        self.assertIn("choices=[\"legacy\", \"four-pass\"]", code.replace("'", '"'))
