import ast
from pathlib import Path


def test_wrappers_are_thin():
    repo_root = Path(__file__).resolve().parent.parent.parent
    wrappers = [
        repo_root / "src/evaluations/longmemeval_to_taggraph.py",
        repo_root / "src/evaluations/atant_to_taggraph.py",
        repo_root / "src/evaluations/offline_eval.py",
    ]
    for w in wrappers:
        assert w.exists()
        code = w.read_text(encoding="utf-8")
        tree = ast.parse(code)
        
        # Verify no For/While loops in module level execution
        for node in tree.body:
            assert not isinstance(node, (ast.For, ast.While)), f"Wrapper {w.name} has module-level loop!"
            
            # If it's main function, check it doesn't contain complex nested loops for ingestion/evaluation
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                for child in ast.walk(node):
                    if isinstance(child, ast.Call):
                        if isinstance(child.func, ast.Name):
                            assert child.func.id not in (
                                "ingest_story_legacy",
                                "process_one_case_with_retries",
                                "evaluate_case",
                                "evaluate_selected_cases"
                            ), f"Wrapper {w.name} still invokes ingestion/eval loop logic directly in main!"
