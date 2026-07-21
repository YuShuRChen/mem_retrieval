import unittest
import sys

class TestIngestionErrors(unittest.TestCase):
    def test_error_inheritance_and_alias(self):
        from src.methods.tag_graph.ingestion.errors import IngestionResponseError, StructuralResponseError
        from src.llm.errors import LLMResponseParseError
        
        self.assertTrue(issubclass(IngestionResponseError, ValueError))
        self.assertTrue(issubclass(StructuralResponseError, ValueError))
        self.assertIs(StructuralResponseError, IngestionResponseError)
        self.assertFalse(issubclass(IngestionResponseError, LLMResponseParseError))

    def test_imports_isolation(self):
        # Remove evaluations from sys.modules
        orig_modules = sys.modules.copy()
        try:
            keys_to_remove = [k for k in sys.modules if k.startswith("src.evaluations")]
            for k in keys_to_remove:
                sys.modules.pop(k, None)
                
            from src.methods.tag_graph.ingestion.errors import IngestionResponseError
            
            loaded_modules = list(sys.modules.keys())
            for mod in loaded_modules:
                self.assertFalse(mod.startswith("src.evaluations"), f"Module {mod} was imported unexpectedly")
        finally:
            sys.modules.clear()
            sys.modules.update(orig_modules)
