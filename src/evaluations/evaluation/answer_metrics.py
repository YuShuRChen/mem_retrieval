"""Answer normalization and scoring for benchmark evaluation."""

import re
import string
from collections import Counter
from typing import Mapping

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(_PUNCT_TABLE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def exact_match(pred: str, gold: str) -> float:
    return float(_normalize_answer(pred) == _normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    pred_toks = _normalize_answer(pred).split()
    gold_toks = _normalize_answer(gold).split()
    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)
    common = Counter(pred_toks) & Counter(gold_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    p = overlap / len(pred_toks)
    r = overlap / len(gold_toks)
    return 2 * p * r / (p + r)


class DefaultAnswerScorer:
    """Calculates SQuAD-style F1 and exact match answer scores."""
    def score(
        self,
        *,
        predicted: str,
        gold: str,
    ) -> Mapping[str, float | None]:
        return {
            "answer_f1": token_f1(predicted, gold),
            "answer_exact_match": exact_match(predicted, gold)
        }
