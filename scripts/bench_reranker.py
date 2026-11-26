# 리랭킹 적용 전후 비교 (hit@5 / MRR / 평균 지연시간)
import asyncio
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

import evaluate_retrieval as ev
from app.core.types import ItemType
from app.services.vector_store import vector_store


async def retrieve_no_rerank(query: str, item_type: str):
    t0 = time.perf_counter()
    results = await vector_store.query(query, n_results=ev.TOP_K, item_type=item_type)
    elapsed = time.perf_counter() - t0
    ids = results["ids"][0] if results.get("ids") else []
    return ids[: ev.TOP_K], elapsed


async def retrieve_with_rerank(query: str, item_type: str):
    t0 = time.perf_counter()
    ids = await ev.retrieve_top_ids(query, item_type)
    elapsed = time.perf_counter() - t0
    return ids, elapsed


async def run_mode(use_rerank: bool):
    eval_set = ev.load_json(ev.EVAL_SET_PATH)
    model_rules = ev.load_json(ev.MODEL_RULES_PATH)
    all_model_docs = ev.get_all_docs(ItemType.MODEL)
    ground_truth_cache = {
        qid: ev.resolve_model_ground_truth(rule, all_model_docs) for qid, rule in model_rules.items()
    }

    hits, rrs, latencies = [], [], []
    for item in eval_set:
        qid = item["id"]
        if qid in ev.RETRIEVAL_EXCLUDE_IDS:
            continue
        category = item["category"][0] if isinstance(item["category"], list) else item["category"]
        query = item["query"]

        if category == "AGENT":
            gt = {}
            for rel_id in (item.get("relevant") or []):
                gt[rel_id] = ev.RELEVANT_WEIGHT
            for par_id in (item.get("partial") or []):
                gt.setdefault(par_id, ev.PARTIAL_WEIGHT)
            item_type = ItemType.AGENT
        elif category == "MODEL":
            gt = ground_truth_cache.get(str(qid), {})
            item_type = ItemType.MODEL
        else:
            continue

        if not gt:
            continue

        if use_rerank:
            ranked_ids, elapsed = await retrieve_with_rerank(query, item_type)
        else:
            ranked_ids, elapsed = await retrieve_no_rerank(query, item_type)

        hit, rr = ev.hit_and_rr(ranked_ids, gt)
        hits.append(hit)
        rrs.append(rr)
        latencies.append(elapsed)

    return {
        "hit_at_5": sum(hits) / len(hits),
        "mrr": sum(rrs) / len(rrs),
        "avg_latency_ms": sum(latencies) / len(latencies) * 1000,
        "n": len(hits),
    }


async def main():
    print(f"OFFLINE_MODE 고정 코퍼스 기준, N={ev.TOP_K}")

    print("\n[리랭커 ON (현재 운영 방식)]")
    with_rerank = await run_mode(True)
    print(with_rerank)

    print("\n[리랭커 OFF (벡터 검색 순위 그대로 사용)]")
    without_rerank = await run_mode(False)
    print(without_rerank)

    print("\n[차이]")
    print(f"  hit@5: {without_rerank['hit_at_5']:.3f} -> {with_rerank['hit_at_5']:.3f}")
    print(f"  MRR:   {without_rerank['mrr']:.3f} -> {with_rerank['mrr']:.3f}")
    print(f"  지연시간: {without_rerank['avg_latency_ms']:.1f}ms -> {with_rerank['avg_latency_ms']:.1f}ms")


if __name__ == "__main__":
    asyncio.run(main())
