import json

import pytest

from src.evaluations.evaluation.daily_token_budget import (
    DailyTokenBudgetExceeded,
    DailyTokenLedger,
    complimentary_pool,
)


def test_model_pool_classification():
    assert complimentary_pool("gpt-4.1-mini") == "small"
    assert complimentary_pool("gpt-4.1-nano") == "small"
    assert complimentary_pool("gpt-4o-2024-08-06") == "large"


def test_ledger_records_usage_once_and_blocks_over_budget(tmp_path):
    path = tmp_path / "usage.json"
    ledger = DailyTokenLedger(path, limits={"small": 100, "large": 50})
    ledger.record_usage(
        record_id="reader-1",
        model="gpt-4.1-mini",
        namespace="reader",
        prompt_tokens=20,
        completion_tokens=5,
        source="pilot",
    )
    ledger.record_usage(
        record_id="reader-1",
        model="gpt-4.1-mini",
        namespace="reader",
        prompt_tokens=20,
        completion_tokens=5,
        source="pilot",
    )

    state = json.loads(path.read_text())
    today = ledger.utc_day()
    assert state["days"][today]["small"]["used_tokens"] == 25

    run_id, report = ledger.reserve(
        {"small": 75, "large": 50}, source="allowed"
    )
    assert report["remaining_after_estimate"] == {"small": 0, "large": 0}
    ledger.release(run_id)

    with pytest.raises(DailyTokenBudgetExceeded, match="small"):
        ledger.reserve({"small": 76}, source="blocked")


def test_active_reservation_prevents_parallel_oversubscription(tmp_path):
    ledger = DailyTokenLedger(
        tmp_path / "usage.json", limits={"small": 100, "large": 100}
    )
    run_id, _ = ledger.reserve({"small": 60}, source="first")
    try:
        with pytest.raises(DailyTokenBudgetExceeded):
            ledger.reserve({"small": 50}, source="second")
    finally:
        ledger.release(run_id)
