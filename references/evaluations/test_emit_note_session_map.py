import sys, unittest
from pathlib import Path
from datetime import date

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent.parent), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from emit_note_session_map import build_mapping


class _FakeSession:
    def __init__(self, sid, dt):
        self.session_id = sid
        self._dt = dt
    def as_datetime(self):
        from datetime import datetime
        return datetime(2023, 5, 24, self._dt)
    def as_date(self):
        return date(2023, 5, 24)
    @property
    def turns(self):
        return ["u", "a"]  # one user/assistant pair -> turn 001


class _FakeCase:
    def __init__(self, qid, sessions):
        self.question_id = qid
        self.sessions = sessions


class BuildMappingTest(unittest.TestCase):
    def test_maps_note_prefix_to_session(self):
        tmp = Path(self._mkcase())
        case = _FakeCase("q1", [_FakeSession("sess-A", 10)])
        mapping = build_mapping([case], tmp)
        # the single note file 2023-05-24-001-*.md must map to sess-A
        self.assertEqual(mapping["q1"]["2023-05-24-001-foo.md"], "sess-A")
        self.assertNotIn("ontology.md", mapping["q1"])

    def _mkcase(self):
        import tempfile
        root = Path(tempfile.mkdtemp())
        cdir = root / "q1"
        cdir.mkdir(parents=True)
        (cdir / "2023-05-24-001-foo.md").write_text("# note", encoding="utf-8")
        (cdir / "ontology.md").write_text("", encoding="utf-8")
        return str(root)


if __name__ == "__main__":
    unittest.main()
