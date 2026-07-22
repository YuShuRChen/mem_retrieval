from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from src.evaluations.benchmarking.evaluation_protocols import RawRetrievedItem


class OpenClawRetriever:
    def __init__(
        self,
        *,
        case_dir: Path,
        method_options: Optional[Mapping[str, Any]] = None,
    ):
        self.case_dir = case_dir
        self.method_options = method_options or {}
        from src.methods.openclaw.graph import OpenClaw
        self.tg = OpenClaw(storage_dir=self.case_dir, llm=None)

    def search(
        self,
        query: str,
        *,
        depth: int,
    ) -> Sequence[RawRetrievedItem]:
        # This will raise NotImplementedError as defined in OpenClaw stub.
        self.tg.query(query)
        return []
