import unittest
import json
import tempfile
import io
import shutil
import hashlib
from pathlib import Path
from src.evaluations.benchmarks.atant import parse_atant_offset, _BASE
from src.evaluations.atant_legacy_runtime import load_stories
# self-contained runner defined below
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient

# Let's put the story processing function right in the test to keep it self-contained
from datetime import timedelta
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.prompts import format_extraction_prompt, extract_json
from src.evaluations.ingestion.cache import CasePromptCache

def get_cache_path(prompt: str, cache_dir: Path) -> Path:
    return CasePromptCache(cache_dir).path_for(prompt)

def run_atant_story(story, base_out_dir, llm):
    case_dir = base_out_dir / f"story_{story['story_id']}"
    case_dir.mkdir(parents=True, exist_ok=True)
    
    tg = TagGraph(storage_dir=case_dir, llm=llm)
    
    batches = story.get("batches", [])
    day_counters = {}
    last_off = 0
    
    for b_idx, b in enumerate(batches):
        batch_time = b.get("time", "Unknown Time")
        user_text = (b.get("user_input") or "").strip()
        if not user_text:
            continue
            
        off = parse_atant_offset(batch_time)
        if off is None:
            off = last_off
        off = max(off, last_off)
        last_off = off
        file_date = _BASE + timedelta(days=off)
        date_str = file_date.isoformat()
        
        day_counters[date_str] = day_counters.get(date_str, 0) + 1
        turn_num = day_counters[date_str]
        
        current_tags = tg.engine.ontology.get_all_tags()
        prompt = format_extraction_prompt(user_text, "", tags=current_tags)
        
        # Ingestion (uncached)
        response = llm.generate(prompt)
        resp_dict = extract_json(response.text)
        if not resp_dict.get("what"):
            resp_dict["what"] = ["topic/interaction"]
            
        # Write to cache
        cache_p = get_cache_path(prompt, case_dir)
        cache_data = {
            "text": response.text,
            "date": response.date,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
        }
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(cache_data, indent=2, ensure_ascii=False), encoding="utf-8")
        
        # tg.remember
        tg.remember({
            "prompt": f"User: {user_text}\nAssistant: ",
            "response": json.dumps(resp_dict),
            "file_date": file_date
        })

class TestAtantLegacySystem(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.base_out_dir = self.temp_dir / "out"
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/atant/minimal.jsonl"
        self.golden_dir = self.repo_root / "tests/fixtures/benchmarks/atant/expected_ingestion"

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_atant_legacy_system_golden(self):
        # Load expected calls
        with open(self.golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses_s1 = [c["response"] for c in expected_calls if c["story"] == 1]
        responses_s2 = [c["response"] for c in expected_calls if c["story"] == 2]

        stories = load_stories(self.fixture_path, split=None)

        # 1. Run Story 1 Ingestion
        client1 = ScriptedLLMClient(responses_s1)
        run_atant_story(stories[0], self.base_out_dir, client1)

        # 2. Run Story 2 Ingestion
        client2 = ScriptedLLMClient(responses_s2)
        run_atant_story(stories[1], self.base_out_dir, client2)

        # 3. Compare LLM Call Sequence & Prompt Hashes
        self.assertEqual(len(client1.calls), len(responses_s1))
        for call_idx, (call, orig_call) in enumerate(zip(client1.calls, [c for c in expected_calls if c["story"] == 1])):
            self.assertEqual(call["prompt"], orig_call["prompt"])
            h = hashlib.sha1(call["prompt"].encode("utf-8")).hexdigest()
            self.assertEqual(h, orig_call["hash"])

        self.assertEqual(len(client2.calls), len(responses_s2))
        for call_idx, (call, orig_call) in enumerate(zip(client2.calls, [c for c in expected_calls if c["story"] == 2])):
            self.assertEqual(call["prompt"], orig_call["prompt"])
            h = hashlib.sha1(call["prompt"].encode("utf-8")).hexdigest()
            self.assertEqual(h, orig_call["hash"])

        # 4. Compare All Generated Files (notes, ontology.md, cache jsons) to the Golden Directory
        for story_id in ["story_1", "story_2"]:
            story_out_dir = self.base_out_dir / story_id
            story_golden_dir = self.golden_dir / story_id
            
            golden_files = list(story_golden_dir.glob("**/*"))
            self.assertGreater(len(golden_files), 0)

            for g_file in golden_files:
                if g_file.is_dir():
                    continue
                rel_path = g_file.relative_to(story_golden_dir)
                out_file = story_out_dir / rel_path
                self.assertTrue(out_file.exists(), f"File {rel_path} not found in output directory")
                
                g_content = g_file.read_text(encoding="utf-8")
                out_content = out_file.read_text(encoding="utf-8")
                
                if g_file.suffix == ".json":
                    def deep_parsed(v):
                        if isinstance(v, str):
                            try:
                                return deep_parsed(json.loads(v))
                            except Exception:
                                return v
                        elif isinstance(v, dict):
                            return {k: deep_parsed(val) for k, val in v.items()}
                        elif isinstance(v, list):
                            return [deep_parsed(x) for x in v]
                        return v
                    self.assertEqual(deep_parsed(json.loads(g_content)), deep_parsed(json.loads(out_content)))
                else:
                    self.assertEqual(g_content, out_content)
