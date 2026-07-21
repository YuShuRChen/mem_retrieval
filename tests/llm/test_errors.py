import unittest
import sys

class TestLLMErrors(unittest.TestCase):
    def test_error_inheritance(self):
        from src.llm.errors import LLMError, LLMResponseError, LLMResponseParseError
        
        # Test class inheritance hierarchy
        self.assertTrue(issubclass(LLMResponseParseError, LLMResponseError))
        self.assertTrue(issubclass(LLMResponseError, LLMError))
        self.assertTrue(issubclass(LLMError, RuntimeError))
        
        # Verify it does not inherit from TagGraph-specific StructuralResponseError
        from src.evaluations.longmemeval_to_taggraph import StructuralResponseError
        self.assertFalse(issubclass(LLMError, StructuralResponseError))
        self.assertFalse(issubclass(LLMResponseParseError, StructuralResponseError))

    def test_imports_isolation(self):
        # Clear modules from cache to test import isolation
        orig_modules = sys.modules.copy()
        try:
            keys_to_remove = [k for k in sys.modules if k.startswith("src.methods") or k.startswith("src.evaluations")]
            for k in keys_to_remove:
                sys.modules.pop(k, None)
                
            # Perform import of errors
            from src.llm.errors import LLMError
            
            # Assert that tag_graph or evaluations modules are not loaded
            loaded_modules = list(sys.modules.keys())
            for mod in loaded_modules:
                self.assertFalse(mod.startswith("src.methods.tag_graph"), f"Module {mod} was imported unexpectedly")
                self.assertFalse(mod.startswith("src.evaluations"), f"Module {mod} was imported unexpectedly")
        finally:
            sys.modules.clear()
            sys.modules.update(orig_modules)
