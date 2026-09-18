import pytest

from src.evaluations.evaluate_benchmark import parse_evaluation_args


def _args(*extra):
    return [
        "--benchmark",
        "locomo",
        "--dataset",
        "dataset.json",
        "--preextracted-dir",
        "data",
        "--output",
        "results.csv",
        "--method",
        "tag_graph",
        *extra,
    ]


@pytest.mark.parametrize(
    "method", ["tag_graph", "tag_graph_tfidf", "adaptive_graph"]
)
def test_current_retrieval_method_choices(method):
    args = _args()
    args[args.index("tag_graph")] = method
    assert parse_evaluation_args(args).method == method


@pytest.mark.parametrize(
    "mode",
    [
        "baseline",
        "no_recency",
        "no_siblings",
        "token_idf_match",
        "complete_tag_idf",
        "max_per_branch",
        "full_specificity",
    ],
)
def test_current_retrieval_mode_choices(mode):
    parsed = parse_evaluation_args(_args("--retrieval-mode", mode))
    assert parsed.retrieval_mode == mode


def test_current_retrieval_cli_defaults():
    parsed = parse_evaluation_args(_args())

    assert parsed.retrieval_mode == "baseline"
    assert parsed.debug_diagnostics is False


def test_debug_diagnostics_flag_enables_current_option():
    assert parse_evaluation_args(_args("--debug-diagnostics")).debug_diagnostics is True


def test_invalid_retrieval_mode_is_rejected():
    with pytest.raises(SystemExit):
        parse_evaluation_args(_args("--retrieval-mode", "future_mode"))


def test_invalid_retrieval_method_is_rejected():
    args = _args()
    args[args.index("tag_graph")] = "future_method"
    with pytest.raises(SystemExit):
        parse_evaluation_args(args)
