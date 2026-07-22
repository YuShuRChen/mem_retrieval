from pathlib import Path

from src.evaluations.cli_contracts import CaseSelection, select_cases
from src.evaluations.benchmarking.contracts import BenchmarkCase


def test_select_cases_basic():
    cases = [
        BenchmarkCase(benchmark="atant", case_id="1", display_name="A", interactions=()),
        BenchmarkCase(benchmark="atant", case_id="2", display_name="B", interactions=()),
        BenchmarkCase(benchmark="atant", case_id="3", display_name="C", interactions=()),
    ]
    
    # No slicing
    selection = CaseSelection()
    assert select_cases(cases, selection) == tuple(cases)

    # limit only
    selection = CaseSelection(limit=2)
    assert select_cases(cases, selection) == (cases[0], cases[1])

    # start_index only
    selection = CaseSelection(start_index=1)
    assert select_cases(cases, selection) == (cases[1], cases[2])

    # start and end index
    selection = CaseSelection(start_index=1, end_index=2)
    assert select_cases(cases, selection) == (cases[1],)

    # start, end and limit
    selection = CaseSelection(start_index=0, end_index=3, limit=1)
    assert select_cases(cases, selection) == (cases[0],)
