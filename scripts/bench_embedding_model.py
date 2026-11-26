# 임베딩 모델 비교 bge-m3-ko vs Qwen3-Embedding-0.6B
import asyncio
import os
import sys
import time

import numpy as np
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

import evaluate_retrieval as ev
from app.core.types import ItemType
from app.core.config import settings
from app.services.vector_store import vector_store
from crawler.data_processor import PIPELINE_KO

MODELS = {
    "bge-m3-ko": "dragonkue/BGE-m3-ko",
    "qwen3-embedding-0.6b": "Qwen/Qwen3-Embedding-0.6B",
}


def build_text(meta: dict) -> str:
    name = meta.get("name", "")
    desc = meta.get("description", "")
    tags = meta.get("tags", "")
    pipeline_tag = meta.get("pipeline_tag", "")
    cost = meta.get("cost", "")
    task_str = PIPELINE_KO.get(pipeline_tag, pipeline_tag)
    return f"모델명: {name}\n태스크: {task_str}\n설명: {desc}\n가격: {cost}\n태그: {tags}"


def cosine_topk(query_emb: np.ndarray, corpus_embs: np.ndarray, ids: list[str], k: int) -> list[str]:
    q = query_emb / (np.linalg.norm(query_emb) + 1e-10)
    norms = np.linalg.norm(corpus_embs, axis=1, keepdims=True) + 1e-10
    normed = corpus_embs / norms
    sims = normed @ q
    top_idx = np.argsort(-sims)[:k]
    return [ids[i] for i in top_idx]


async def run_model(model_name: str):
    model = SentenceTransformer(model_name, device=settings.MODEL_DEVICE, local_files_only=True)

    data = vector_store.model_collection.get(include=["metadatas"])
    ids = data["ids"]
    texts = [build_text(m) for m in data["metadatas"]]
    corpus_embs = np.array(await asyncio.to_thread(model.encode, texts), dtype=np.float32)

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
        if category != "MODEL":
            continue
        gt = ground_truth_cache.get(str(qid), {})
        if not gt:
            continue

        t0 = time.perf_counter()
        query_emb = np.array(await asyncio.to_thread(model.encode, item["query"]), dtype=np.float32)
        latencies.append(time.perf_counter() - t0)

        ranked_ids = cosine_topk(query_emb, corpus_embs, ids, ev.TOP_K)
        hit, rr = ev.hit_and_rr(ranked_ids, gt)
        hits.append(hit)
        rrs.append(rr)

    return {
        "hit_at_5": sum(hits) / len(hits),
        "mrr": sum(rrs) / len(rrs),
        "avg_query_encode_ms": sum(latencies) / len(latencies) * 1000,
        "n": len(hits),
    }


async def main():
    results = {}
    for label, model_name in MODELS.items():
        print(f"\n[{label} ({model_name})]")
        results[label] = await run_model(model_name)
        print(results[label])

    print("\n[차이]")
    a, b = results["bge-m3-ko"], results["qwen3-embedding-0.6b"]
    print(f"  hit@5: bge-m3-ko {a['hit_at_5']:.3f} vs qwen3-emb {b['hit_at_5']:.3f}")
    print(f"  MRR:   bge-m3-ko {a['mrr']:.3f} vs qwen3-emb {b['mrr']:.3f}")
    print(f"  쿼리 인코딩 시간: bge-m3-ko {a['avg_query_encode_ms']:.1f}ms vs qwen3-emb {b['avg_query_encode_ms']:.1f}ms")


if __name__ == "__main__":
    asyncio.run(main())
