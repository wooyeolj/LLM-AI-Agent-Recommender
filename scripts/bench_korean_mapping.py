# 한국어 동의어 매핑(PIPELINE_KO) 적용 전후 비교, 리랭커 제외 
import asyncio
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

import evaluate_retrieval as ev
from app.core.types import ItemType
from app.services.vector_store import vector_store
from app.services.embedder import embedder
from crawler.data_processor import PIPELINE_KO


def build_text(meta: dict, use_ko_mapping: bool) -> str:
    name = meta.get("name", "")
    desc = meta.get("description", "")
    tags = meta.get("tags", "")
    pipeline_tag = meta.get("pipeline_tag", "")
    cost = meta.get("cost", "")
    task_str = PIPELINE_KO.get(pipeline_tag, pipeline_tag) if use_ko_mapping else pipeline_tag
    return f"모델명: {name}\n태스크: {task_str}\n설명: {desc}\n가격: {cost}\n태그: {tags}"


async def build_corpus_embeddings(use_ko_mapping: bool):
    data = vector_store.model_collection.get(include=["metadatas"])
    ids = data["ids"]
    metadatas = data["metadatas"]
    texts = [build_text(m, use_ko_mapping) for m in metadatas]
    embeddings = await asyncio.to_thread(embedder.model.encode, texts)
    return ids, np.array(embeddings, dtype=np.float32)


def cosine_topk(query_emb: np.ndarray, corpus_embs: np.ndarray, ids: list[str], k: int) -> list[str]:
    q = query_emb / (np.linalg.norm(query_emb) + 1e-10)
    norms = np.linalg.norm(corpus_embs, axis=1, keepdims=True) + 1e-10
    normed = corpus_embs / norms
    sims = normed @ q
    top_idx = np.argsort(-sims)[:k]
    return [ids[i] for i in top_idx]


async def run_mode(use_ko_mapping: bool):
    ids, corpus_embs = await build_corpus_embeddings(use_ko_mapping)

    eval_set = ev.load_json(ev.EVAL_SET_PATH)
    model_rules = ev.load_json(ev.MODEL_RULES_PATH)
    all_model_docs = ev.get_all_docs(ItemType.MODEL)
    ground_truth_cache = {
        qid: ev.resolve_model_ground_truth(rule, all_model_docs) for qid, rule in model_rules.items()
    }

    hits, rrs = [], []
    for item in eval_set:
        qid = item["id"]
        if qid in ev.RETRIEVAL_EXCLUDE_IDS:
            continue
        category = item["category"][0] if isinstance(item["category"], list) else item["category"]
        if category != "MODEL":
            continue
        gt = ground_truth_cache.get(str(qid), {})
        if not gt:
            continue

        query_emb = np.array(await asyncio.to_thread(embedder.get_embedding, item["query"]), dtype=np.float32)
        ranked_ids = cosine_topk(query_emb, corpus_embs, ids, ev.TOP_K)
        hit, rr = ev.hit_and_rr(ranked_ids, gt)
        hits.append(hit)
        rrs.append(rr)

    return {"hit_at_5": sum(hits) / len(hits), "mrr": sum(rrs) / len(rrs), "n": len(hits)}


async def main():
    print("[한국어 동의어 매핑 ON (현재 운영 방식: PIPELINE_KO)]")
    with_ko = await run_mode(True)
    print(with_ko)

    print("\n[한국어 동의어 매핑 OFF (pipeline_tag 영어 원문 그대로 사용)]")
    without_ko = await run_mode(False)
    print(without_ko)

    print("\n[차이]")
    print(f"  hit@5: {without_ko['hit_at_5']:.3f} -> {with_ko['hit_at_5']:.3f}")
    print(f"  MRR:   {without_ko['mrr']:.3f} -> {with_ko['mrr']:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
