"""Experiment 7: filtering, ranking, and context-packing interaction."""
from __future__ import annotations

import argparse, csv, gzip, json, statistics, time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.evaluations.tag_graph.retrieval.experiments.baselines import ATANT_SPLITS, BENCHMARKS, FixedDate, _catalog, _load_condition
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import _git_head, _gold_units, _manifest_identity, _sha256
from src.evaluations.tag_graph.retrieval.experiments.ranking import DEFAULT_CORPUS_VERSION, DEFAULT_TOKEN_BUDGETS, DETERMINISTIC_WEIGHTS, _cached_model_revision, _gold_notes, _load_note_case, _note_provenance, _ranking_metrics, _session_metrics
from src.evaluations.tag_graph.retrieval.experiments.ranking_features import _split
from src.evaluations.tag_graph.retrieval.experiments.ranking_methods_session import GRAPH_METHODS, _graph_score_map
from src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion import _pipe
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.retrieval.context_packing import order_for_context, pack_context
from src.methods.tag_graph.retrieval.features import build_session_features
from src.methods.tag_graph.retrieval.filtering import CandidateFusionResult, SessionFilter, expand_candidates_by_facet, facet_candidate_ids, fuse_candidate_channels, infer_query_facets, merge_candidate_expansion
from src.methods.tag_graph.retrieval.hierarchy_expansion import HierarchyExpansionConfig, expand_tag_hierarchy
from src.methods.tag_graph.retrieval.method_ranking import positive_candidates, rank_score_map, weighted_score_fusion
from src.methods.tag_graph.retrieval.neural_ranking import DEFAULT_EMBEDDING_MODELS, DEFAULT_MODEL_CACHE, MultiFieldEmbeddingRanker, minmax_normalize
from src.methods.tag_graph.retrieval.note_ranking import add_session_prior
from src.methods.tag_graph.retrieval.ranking_signals import RankingSignalExtractor, normalize_signals, weighted_scores
from src.methods.tag_graph.retrieval.tag_candidates import build_tag_nodes, candidate_sessions
from src.methods.tag_graph.retrieval.tag_matching import TAG_MATCHING_CONFIGS, rank_tag_matches

ROOT = Path(__file__).resolve().parents[5]
DEFAULT_OUTPUT_DIR = ROOT / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/filter_rank_interaction"

@dataclass(frozen=True)
class FilterCondition:
    name: str
    family: str

@dataclass(frozen=True)
class RankerCondition:
    name: str
    family: str

@dataclass(frozen=True)
class PackingCondition:
    name: str
    order: str = "flat"
    session_penalty: float = 0.0
    max_notes_per_session: int | None = None

FILTERS = (
    FilterCondition("all_notes", "ceiling"), FilterCondition("tags_only", "channel"),
    FilterCondition("body_only", "channel"), FilterCondition("tag_body_union", "channel_fusion"),
    FilterCondition("frozen_facet_if_empty", "selected_filter"), FilterCondition("frozen_plus_siblings", "hierarchy"),
    FilterCondition("frozen_plus_parent_cap3", "hierarchy"), FilterCondition("adaptive_native", "native_graph"),
)
RANKERS = (
    RankerCondition("bm25", "lexical"), RankerCondition("semantic", "neural"),
    RankerCondition("experiment5", "semantic_hybrid"), RankerCondition("experiment6", "localized_graph_fusion"),
    RankerCondition("adaptive05", "adaptive_graph_fusion"),
)
PACKERS = (
    PackingCondition("flat"), PackingCondition("session_round_robin", "session_round_robin"),
    PackingCondition("soft_session_10", "soft_session_diversity", .10),
    PackingCondition("session_cap1", max_notes_per_session=1), PackingCondition("session_cap2", max_notes_per_session=2),
)
BASELINE_CONDITION = "frozen_facet_if_empty__experiment5__flat"
GRAPH_REFERENCE_CONDITION = "frozen_facet_if_empty__experiment6__flat"

def pipeline_name(f, r, p): return f"{f.name}__{r.name}__{p.name}"
def build_pipeline_names(): return tuple(pipeline_name(f, r, p) for f in FILTERS for r in RANKERS for p in PACKERS)
def _mean(values):
    clean = [float(v) for v in values if v is not None and v != ""]
    return statistics.fmean(clean) if clean else None

def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: path.write_text("", encoding="utf-8"); return
    with path.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

class SummaryAccumulator:
    def __init__(self, dimensions, measures):
        self.dimensions, self.measures, self.groups = tuple(dimensions), tuple(measures), {}
    def add(self, row):
        for split in (str(row["evaluation_split"]), "all"):
            key = tuple(split if d == "evaluation_split" else str(row[d]) for d in self.dimensions)
            state = self.groups.setdefault(key, {"rows": 0, "sums": defaultdict(float), "counts": defaultdict(int)})
            state["rows"] += 1
            for m in self.measures:
                v = row.get(m)
                if v is not None and v != "": state["sums"][m] += float(v); state["counts"][m] += 1
    def rows(self):
        out = []
        for key, s in sorted(self.groups.items()):
            row = dict(zip(self.dimensions, key)); row["queries"] = s["rows"]
            row.update({m: s["sums"].get(m, 0.0) / s["counts"][m] if s["counts"].get(m) else None for m in self.measures}); out.append(row)
        return out

def _empty_result(): return fuse_candidate_channels((), (), strategy="two_tier")

def _candidate_filters(question, *, features, nodes, body_filter, adaptive_note_scores, note_sessions):
    started = time.perf_counter(); ranked_tags = rank_tag_matches(question, nodes, config=TAG_MATCHING_CONFIGS["wordnet_specificity"], limit=max(1, len(nodes))); tag_ids = candidate_sessions(ranked_tags); tag_s = time.perf_counter() - started
    started = time.perf_counter(); body_ids = body_filter.filter(question, mode="lexical", min_overlap=1); body_s = time.perf_counter() - started
    union = fuse_candidate_channels(tag_ids, body_ids, strategy="two_tier")
    started = time.perf_counter(); frozen = expand_candidates_by_facet(union, facet_candidate_ids(features, infer_query_facets(question)), max_base_candidates=0); facet_s = time.perf_counter() - started
    seeds = frozenset(c.node.node_id for c in ranked_tags if c.node.exact_session_ids)
    started = time.perf_counter(); siblings = expand_tag_hierarchy(nodes, seeds, config=HierarchyExpansionConfig("siblings", hops=1)); sibling = merge_candidate_expansion(frozen, siblings.candidate_ids); sibling_s = time.perf_counter() - started
    started = time.perf_counter(); capped = expand_tag_hierarchy(nodes, seeds, config=HierarchyExpansionConfig("parent_subtree", hops=1, max_relation_units=3)); cap = merge_candidate_expansion(frozen, capped.candidate_ids); cap_s = time.perf_counter() - started
    all_result = merge_candidate_expansion(_empty_result(), (f.session_id for f in features))
    adaptive_result = merge_candidate_expansion(_empty_result(), (note_sessions[n] for n in positive_candidates(adaptive_note_scores)))
    results = {"all_notes": all_result, "tags_only": fuse_candidate_channels(tag_ids, (), strategy="tags"), "body_only": fuse_candidate_channels((), body_ids, strategy="body"), "tag_body_union": union, "frozen_facet_if_empty": frozen, "frozen_plus_siblings": sibling, "frozen_plus_parent_cap3": cap, "adaptive_native": adaptive_result}
    times = {"all_notes": 0.0, "tags_only": tag_s, "body_only": body_s, "tag_body_union": tag_s+body_s, "frozen_facet_if_empty": tag_s+body_s+facet_s, "frozen_plus_siblings": tag_s+body_s+facet_s+sibling_s, "frozen_plus_parent_cap3": tag_s+body_s+facet_s+cap_s, "adaptive_native": 0.0}
    return results, times

def _ranker_scores(candidate_ids, *, raw_signals, deterministic_all, embedding_all, localized_all, adaptive_all, note_sessions):
    ids = tuple(candidate_ids)
    bm25 = minmax_normalize({n: raw_signals[n].bm25 for n in ids}); semantic = minmax_normalize({n: embedding_all[n] for n in ids}); deterministic = minmax_normalize({n: deterministic_all[n] for n in ids})
    base = {n: .5 * deterministic[n] + .5 * semantic[n] for n in ids}; exp5 = add_session_prior(base, note_sessions, weight=.5, mode="max")
    localized = {n: localized_all.get(n, 0.0) for n in ids}; adaptive = {n: adaptive_all.get(n, 0.0) for n in ids}
    return {"bm25": bm25, "semantic": semantic, "experiment5": exp5, "experiment6": weighted_score_fusion(exp5, localized, secondary_weight=.05), "adaptive05": weighted_score_fusion(exp5, adaptive, secondary_weight=.05)}

def _packed_metrics(order, *, gold, token_counts, sessions, budgets, cap):
    out = {}
    for b in budgets:
        packed = pack_context(order, token_counts, sessions, b, max_notes_per_session=cap); chosen = frozenset(packed); distinct = {sessions[n] for n in packed}
        out.update({f"hit_tokens_{b}": bool(chosen & gold), f"all_gold_tokens_{b}": gold <= chosen, f"recall_tokens_{b}": len(chosen & gold)/len(gold) if gold else None, f"notes_tokens_{b}": len(packed), f"sessions_tokens_{b}": len(distinct), f"used_tokens_{b}": sum(token_counts[n] for n in packed), f"repeated_session_fraction_tokens_{b}": (len(packed)-len(distinct))/len(packed) if packed else 0.0, f"packed_note_ids_{b}": _pipe(packed)})
    return out

def _blank_metrics(budgets):
    out = {"first_gold_note_rank": None, "note_mrr_at_20": None, "first_gold_session_rank": None, "session_mrr_at_5": None, "session_hit_at_5": None}
    for k in (1,3,5,10,20): out[f"note_hit_at_{k}"] = out[f"note_recall_at_{k}"] = None
    for b in budgets:
        for p in ("hit","all_gold","recall","notes","sessions","used","repeated_session_fraction"): out[f"{p}_tokens_{b}"] = None
        out[f"packed_note_ids_{b}"] = ""
    return out

SUMMARY_MEASURES = ("evaluable","candidate_any_gold_note","candidate_all_gold_notes","candidate_gold_recall","candidate_notes","candidate_sessions","note_mrr_at_20","note_mrr_at_20_given_any","session_mrr_at_5", *(f"note_hit_at_{k}" for k in (1,3,5,10,20)), *(f"note_recall_at_{k}" for k in (1,3,5,10,20)), *(f"note_hit_at_{k}_given_any" for k in (1,3,5,10,20)), *(f"{p}_tokens_{b}" for b in DEFAULT_TOKEN_BUDGETS for p in ("hit","all_gold","recall","notes","sessions","used","repeated_session_fraction")), "filter_seconds","feature_seconds","embedding_seconds","graph_seconds","ranking_packing_seconds","total_seconds")
FILTER_MEASURES = ("evaluable","candidate_any_gold_note","candidate_all_gold_notes","candidate_gold_recall","candidate_notes","candidate_sessions","filter_seconds")

def run_benchmark(*, benchmark, split, paths, ranker, budgets, case_limit, query_limit, summary, filter_summary, working_writer):
    loaded = _load_condition(benchmark=benchmark, split=split, paths=paths, case_limit=case_limit, query_limit=query_limit)
    methods = {m.name: m for m in GRAPH_METHODS}
    for case in loaded.cases:
        note_case = _load_note_case(condition=loaded, case=case); docs = {d.unit_id: d for d in note_case.documents}; note_ids = tuple(sorted(docs)); ranker.index(note_case.documents)
        token_counts = {n: ranker.token_count(f"Tags: {' | '.join(sorted(d.tag_paths))}\nNote: {d.body_text}") for n, d in docs.items()}
        features = build_session_features(note_case.session_units.units); nodes = build_tag_nodes(features); body_filter = SessionFilter(features, normalization="morphological"); extractor = RankingSignalExtractor(note_case.documents)
        graph = TagGraph(storage_dir=loaded.case_dirs[case.case_id], llm=None); graph._refresh_engine(); unit_files = {n.filename: (n.path,) for n in note_case.notes}
        if case.interactions:
            FixedDate.current = max(i.note_date for i in case.interactions)
            import src.methods.tag_graph.retrieval as retrieval_package
            retrieval_package.date = FixedDate
        for query in loaded.queries_by_case.get(case.case_id, ()):
            esplit = _split(benchmark, split or "all", case.case_id, query.query_id)
            gold, status, details = _gold_notes(benchmark=benchmark, query=query, case=note_case, adapter=loaded.adapter)
            gold_sessions, sstatus, sdetails = _gold_units(benchmark=benchmark, query=query, loaded=note_case.session_units, adapter=loaded.adapter)
            evaluable, session_evaluable = status == "evaluable", sstatus == "evaluable"
            started = time.perf_counter(); localized, _ = _graph_score_map(graph=graph, query=query.question, method=methods["localized_no_siblings"], unit_files=unit_files, file_count=len(note_ids)); localized_s = time.perf_counter()-started
            started = time.perf_counter(); adaptive, _ = _graph_score_map(graph=graph, query=query.question, method=methods["adaptive_diffusion"], unit_files=unit_files, file_count=len(note_ids)); adaptive_s = time.perf_counter()-started
            filters, filter_times = _candidate_filters(query.question, features=features, nodes=nodes, body_filter=body_filter, adaptive_note_scores=adaptive, note_sessions=note_case.note_sessions)
            started = time.perf_counter(); embedding_all = ranker.score_fields(query.question, note_ids).scores["combined"]; embedding_s = time.perf_counter()-started
            started = time.perf_counter(); raw = extractor.score_query(query.question, {}); deterministic_all = weighted_scores(normalize_signals(raw), DETERMINISTIC_WEIGHTS); feature_s = time.perf_counter()-started
            for fcond in FILTERS:
                fused = filters[fcond.name]; candidate_ids = tuple(sorted(n for sid in fused.candidate_ids for n in note_case.notes_by_session.get(sid, ()))); cset = frozenset(candidate_ids)
                any_gold = bool(cset & gold) if evaluable else None; all_gold = gold <= cset if evaluable else None; gold_recall = len(cset & gold)/len(gold) if evaluable and gold else None
                filter_s = filter_times[fcond.name] + (adaptive_s if fcond.name == "adaptive_native" else 0.0)
                frow = {"benchmark": benchmark, "filter": fcond.name, "filter_family": fcond.family, "evaluation_split": esplit, "evaluable": evaluable, "candidate_any_gold_note": any_gold, "candidate_all_gold_notes": all_gold, "candidate_gold_recall": gold_recall, "candidate_notes": len(candidate_ids), "candidate_sessions": len(fused.candidate_ids), "filter_seconds": filter_s}; filter_summary.add(frow)
                score_maps = _ranker_scores(candidate_ids, raw_signals=raw, deterministic_all=deterministic_all, embedding_all=embedding_all, localized_all=localized, adaptive_all=adaptive, note_sessions=note_case.note_sessions)
                for rcond in RANKERS:
                    scores = score_maps[rcond.name]; ranked = rank_score_map(scores, candidate_ids)
                    rank_metrics = _ranking_metrics(ranked, gold) if evaluable else _blank_metrics(budgets)
                    session_metrics = _session_metrics(ranked, note_case.note_sessions, gold_sessions) if session_evaluable else {"first_gold_session_rank": None, "session_mrr_at_5": None, "session_hit_at_5": None}
                    graph_s = localized_s if rcond.name == "experiment6" else adaptive_s if rcond.name == "adaptive05" else 0.0
                    for pcond in PACKERS:
                        started = time.perf_counter(); order = order_for_context(ranked, scores, note_case.note_sessions, strategy=pcond.order, session_penalty=pcond.session_penalty)
                        packed = _packed_metrics(order, gold=gold, token_counts=token_counts, sessions=note_case.note_sessions, budgets=budgets, cap=pcond.max_notes_per_session) if evaluable else _blank_metrics(budgets); packing_s = time.perf_counter()-started
                        row = {"benchmark": benchmark, "benchmark_split": split or "all", "evaluation_split": esplit, "condition": pipeline_name(fcond, rcond, pcond), "filter": fcond.name, "filter_family": fcond.family, "ranker": rcond.name, "ranker_family": rcond.family, "packer": pcond.name, "case_id": case.case_id, "query_id": query.query_id, "question_type": query.question_type, "question": query.question, "annotation_status": status, "annotation_details": _pipe((*details,*sdetails)), "evaluable": evaluable, "candidate_notes": len(candidate_ids), "candidate_sessions": len(fused.candidate_ids), "candidate_any_gold_note": any_gold, "candidate_all_gold_notes": all_gold, "candidate_gold_recall": gold_recall, "gold_notes": len(gold) if evaluable else None, "gold_note_ids": _pipe(gold), "gold_session_ids": _pipe(gold_sessions), "top_20_note_ids": _pipe(ranked[:20]), **rank_metrics, **session_metrics, **packed, "note_mrr_at_20_given_any": rank_metrics["note_mrr_at_20"] if any_gold else None, **{f"note_hit_at_{k}_given_any": rank_metrics[f"note_hit_at_{k}"] if any_gold else None for k in (1,3,5,10,20)}, "filter_seconds": filter_s, "feature_seconds": feature_s, "embedding_seconds": embedding_s, "graph_seconds": graph_s, "ranking_packing_seconds": packing_s, "total_seconds": filter_s+feature_s+embedding_s+graph_s+packing_s}
                        summary.add(row); working_writer.writerow(row)
        print(f"completed filter-rank packing {benchmark}:{split or 'all'} case={case.case_id}", flush=True)
    return loaded

def select_condition(summaries):
    development = [r for r in summaries if r["evaluation_split"] == "development"] or [r for r in summaries if r["evaluation_split"] == "all"]
    grouped = defaultdict(list)
    for row in development: grouped[str(row["condition"])].append(row)
    macro = []
    for condition, group in sorted(grouped.items()):
        first = group[0]; macro.append({"condition": condition, "filter": first["filter"], "ranker": first["ranker"], "packer": first["packer"], "benchmarks": len(group), "macro_hit_tokens_2048": _mean(r["hit_tokens_2048"] for r in group), "macro_recall_tokens_2048": _mean(r["recall_tokens_2048"] for r in group), "macro_all_gold_tokens_2048": _mean(r["all_gold_tokens_2048"] for r in group), "macro_hit_tokens_4096": _mean(r["hit_tokens_4096"] for r in group), "macro_note_mrr_at_20": _mean(r["note_mrr_at_20"] for r in group), "macro_candidate_notes": _mean(r["candidate_notes"] for r in group), "macro_total_seconds": _mean(r["total_seconds"] for r in group)})
    if not macro: raise ValueError("development split produced no pipeline summaries")
    selected = max(macro, key=lambda r: (r["macro_hit_tokens_2048"] or 0, r["macro_recall_tokens_2048"] or 0, r["macro_all_gold_tokens_2048"] or 0, r["macro_hit_tokens_4096"] or 0, r["macro_note_mrr_at_20"] or 0, -(r["macro_total_seconds"] or float("inf")), r["condition"]))
    return str(selected["condition"]), macro

def _compact(path, selected):
    keep = {BASELINE_CONDITION, GRAPH_REFERENCE_CONDITION, selected}; out = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as h:
        for row in csv.DictReader(h):
            if row["condition"] in keep: out.append(row)
    return out

def _paired(rows, selected):
    lookup = {(r["benchmark"],r["benchmark_split"],r["case_id"],r["query_id"],r["condition"]):r for r in rows if r["evaluation_split"] == "evaluation" and r["evaluable"] == "True"}; out=[]
    for benchmark in sorted({k[0] for k in lookup}):
        keys = {k[:4] for k in lookup if k[0] == benchmark and k[4] == BASELINE_CONDITION}
        for metric in ("note_hit_at_5","hit_tokens_512","hit_tokens_1024","hit_tokens_2048","hit_tokens_4096"):
            gain=loss=0
            for key in keys:
                a,b=lookup.get((*key,BASELINE_CONDITION)),lookup.get((*key,selected))
                if a is None or b is None: continue
                before,after=a[metric]=="True",b[metric]=="True"; gain+=int(after and not before); loss+=int(before and not after)
            out.append({"benchmark":benchmark,"metric":metric,"gained":gain,"lost":loss,"net":gain-loss})
    return out

def _pareto(summaries):
    out=[]
    for benchmark in sorted({str(r["benchmark"]) for r in summaries}):
        rows=[r for r in summaries if r["benchmark"]==benchmark and r["evaluation_split"]=="evaluation"]
        for row in rows:
            dominated=any(float(o["hit_tokens_2048"] or 0)>=float(row["hit_tokens_2048"] or 0) and float(o["candidate_notes"] or 0)<=float(row["candidate_notes"] or 0) and float(o["total_seconds"] or 0)<=float(row["total_seconds"] or 0) and (float(o["hit_tokens_2048"] or 0)>float(row["hit_tokens_2048"] or 0) or float(o["candidate_notes"] or 0)<float(row["candidate_notes"] or 0) or float(o["total_seconds"] or 0)<float(row["total_seconds"] or 0)) for o in rows)
            if not dominated: out.append(dict(row))
    return out

def _write_report(path, summaries, filters, development, selected):
    lines=["# Experiment 7: filtering, ranking, and context packing","",f"Development-selected pipeline: `{selected}`.","","## Development selection","","| Pipeline | Hit@2048 | Recall@2048 | Every gold@2048 | Hit@4096 | MRR@20 |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in sorted(development,key=lambda x:(-float(x["macro_hit_tokens_2048"] or 0),-float(x["macro_recall_tokens_2048"] or 0)))[:10]: lines.append(f"| {r['condition']} | {float(r['macro_hit_tokens_2048'] or 0):.4f} | {float(r['macro_recall_tokens_2048'] or 0):.4f} | {float(r['macro_all_gold_tokens_2048'] or 0):.4f} | {float(r['macro_hit_tokens_4096'] or 0):.4f} | {float(r['macro_note_mrr_at_20'] or 0):.4f} |")
    lines += ["","## Held-out comparison","","| Benchmark | Pipeline | Candidates | MRR@20 | Hit@5 | Hit@2048 | Recall@2048 | Hit@4096 |","| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    keep={BASELINE_CONDITION,GRAPH_REFERENCE_CONDITION,selected}
    for r in summaries:
        if r["evaluation_split"]=="evaluation" and r["condition"] in keep: lines.append(f"| {r['benchmark']} | {r['condition']} | {float(r['candidate_notes'] or 0):.2f} | {float(r['note_mrr_at_20'] or 0):.4f} | {float(r['note_hit_at_5'] or 0):.4f} | {float(r['hit_tokens_2048'] or 0):.4f} | {float(r['recall_tokens_2048'] or 0):.4f} | {float(r['hit_tokens_4096'] or 0):.4f} |")
    lines += ["","## Filter ceilings on held-out queries","","| Benchmark | Filter | Any gold | Every gold | Gold recall | Candidate notes |","| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in filters:
        if r["evaluation_split"]=="evaluation": lines.append(f"| {r['benchmark']} | {r['filter']} | {float(r['candidate_any_gold_note'] or 0):.4f} | {float(r['candidate_all_gold_notes'] or 0):.4f} | {float(r['candidate_gold_recall'] or 0):.4f} | {float(r['candidate_notes'] or 0):.2f} |")
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--benchmark",action="append",choices=BENCHMARKS); p.add_argument("--corpus-version",default=DEFAULT_CORPUS_VERSION); p.add_argument("--corpus-root",type=Path); p.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT_DIR); p.add_argument("--model",default=DEFAULT_EMBEDDING_MODELS[0]); p.add_argument("--model-cache",type=Path,default=DEFAULT_MODEL_CACHE); p.add_argument("--device",default="cpu"); p.add_argument("--allow-download",action="store_true"); p.add_argument("--limit",type=int); p.add_argument("--query-limit",type=int); p.add_argument("--smoke",action="store_true"); return p.parse_args(argv)

def main(argv=None):
    args=parse_args(argv); budgets=DEFAULT_TOKEN_BUDGETS; benchmarks=tuple(args.benchmark or BENCHMARKS); case_limit=1 if args.smoke else args.limit; query_limit=3 if args.smoke else args.query_limit; args.output_dir.mkdir(parents=True,exist_ok=True); working=args.output_dir/".working_per_query.csv.gz"; catalog=_catalog(args.corpus_version,args.corpus_root)
    ranker=MultiFieldEmbeddingRanker(args.model,fields=("combined",),device=args.device,cache_dir=args.model_cache,local_files_only=not args.allow_download)
    summary=SummaryAccumulator(("benchmark","condition","filter","ranker","packer","evaluation_split"),SUMMARY_MEASURES); fsummary=SummaryAccumulator(("benchmark","filter","filter_family","evaluation_split"),FILTER_MEASURES); identities={}; datasets={}
    try:
        with gzip.open(working,"wt",encoding="utf-8",newline="") as handle:
            writer=None
            class LazyWriter:
                def writerow(self,row):
                    nonlocal writer
                    if writer is None: writer=csv.DictWriter(handle,fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row)
            lazy=LazyWriter()
            for benchmark in benchmarks:
                datasets[benchmark]=_sha256(catalog[benchmark].dataset); case_dirs=[]
                for split in ATANT_SPLITS if benchmark=="atant" else (None,):
                    loaded=run_benchmark(benchmark=benchmark,split=split,paths=catalog[benchmark],ranker=ranker,budgets=budgets,case_limit=case_limit,query_limit=query_limit,summary=summary,filter_summary=fsummary,working_writer=lazy); case_dirs.extend(loaded.case_dirs.values())
                identities[benchmark]=_manifest_identity(case_dirs)
        summaries,filters=summary.rows(),fsummary.rows(); selected,development=select_condition(summaries); compact=_compact(working,selected)
        _write_csv(args.output_dir/"summary.csv",summaries); _write_csv(args.output_dir/"filter_summary.csv",filters); _write_csv(args.output_dir/"development_selection.csv",development); _write_csv(args.output_dir/"per_query.csv",compact); _write_csv(args.output_dir/"paired_changes.csv",_paired(compact,selected)); _write_csv(args.output_dir/"pareto.csv",_pareto(summaries)); _write_report(args.output_dir/"summary.md",summaries,filters,development,selected)
        parts=selected.split("__"); (args.output_dir/"selected.json").write_text(json.dumps({"condition":selected,"filter":parts[0],"ranker":parts[1],"packer":parts[2],"selection_rule":["macro_hit_tokens_2048","macro_recall_tokens_2048","macro_all_gold_tokens_2048","macro_hit_tokens_4096","macro_note_mrr_at_20","lower_macro_total_seconds"]},indent=2,sort_keys=True)+"\n",encoding="utf-8")
        (args.output_dir/"run.json").write_text(json.dumps({"experiment":"filter_rank_interaction","created_at":datetime.now(timezone.utc).isoformat(),"git_head":_git_head(),"corpus_version":args.corpus_version,"benchmarks":benchmarks,"dataset_sha256":datasets,"manifest_identity":identities,"model":args.model,"model_parameter_count":ranker.parameter_count,"model_revision":_cached_model_revision(args.model,args.model_cache),"model_cache":str(args.model_cache.resolve()),"device":args.device,"local_files_only":not args.allow_download,"max_sequence_length":ranker.max_sequence_length,"token_budgets":budgets,"filters":[c.__dict__ for c in FILTERS],"rankers":[c.__dict__ for c in RANKERS],"packers":[c.__dict__ for c in PACKERS],"pipeline_count":len(build_pipeline_names()),"selected_condition":selected,"case_limit":case_limit,"query_limit":query_limit},indent=2,sort_keys=True)+"\n",encoding="utf-8"); print(f"selected {selected}"); print(f"wrote {args.output_dir}")
    finally: working.unlink(missing_ok=True)

if __name__ == "__main__": main()
