from src.evaluations.tag_graph.retrieval.experiments.filter_rank_interaction import BASELINE_CONDITION, FILTERS, PACKERS, RANKERS, build_pipeline_names, select_condition

def test_pipeline_grid_is_complete_and_unique():
    names=build_pipeline_names(); assert len(names)==len(FILTERS)*len(RANKERS)*len(PACKERS)==200; assert len(names)==len(set(names)); assert BASELINE_CONDITION in names

def test_selection_prioritizes_context_coverage():
    rows=[{"benchmark":b,"condition":c,"filter":"f","ranker":"r","packer":"p","evaluation_split":"development","hit_tokens_2048":h,"recall_tokens_2048":rec,"all_gold_tokens_2048":rec,"hit_tokens_4096":h,"note_mrr_at_20":mrr,"candidate_notes":5,"total_seconds":.1} for b in ("atant","locomo") for c,h,rec,mrr in (("high_mrr",.90,.90,.99),("high_coverage",.91,.80,.50))]
    selected,_=select_condition(rows); assert selected=="high_coverage"
