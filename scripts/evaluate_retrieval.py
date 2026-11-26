# eval_100.json + model_rules.json 기반 분류 정확도 / hit@5 / MRR 평가
import asyncio
import importlib.metadata
import json
import os
import platform
import random
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import settings
from app.core.types import ItemType
from app.services.query_classifier import query_classifier
from app.services.vector_store import vector_store
from app.services.reranker import reranker

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_SET_PATH = os.path.join(SCRIPT_DIR, "eval_100.json")
MODEL_RULES_PATH = os.path.join(SCRIPT_DIR, "model_rules.json")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

# 복수 정답(MODEL+AGENT) 쿼리는 리트리벌 지표에서는 제외 / 분류 정확도 계산에서는 포함
RETRIEVAL_EXCLUDE_IDS = {1, 92, 93, 94, 95, 96, 97, 98, 99, 100}

PARTIAL_WEIGHT = 0.5
RELEVANT_WEIGHT = 1.0
TOP_K = 5
REPEAT_N = 5


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _text_blob(meta: dict) -> str:
    return " ".join(str(meta.get(k, "")) for k in ("name", "description", "tags")).lower()


def _parse_price_in(cost_str: str) -> float | None:
    m = re.search(r"입력\s*\$([0-9.]+)", cost_str or "")
    return float(m.group(1)) if m else None


def _match_condition(meta: dict, cond: dict) -> bool:
    if "pipeline_tag" in cond and meta.get("pipeline_tag") not in cond["pipeline_tag"]:
        return False
    if "text_any" in cond:
        blob = _text_blob(meta)
        if not any(kw.lower() in blob for kw in cond["text_any"]):
            return False
    if "name_regex" in cond and not re.search(cond["name_regex"], meta.get("name", ""), re.IGNORECASE):
        return False
    if "source" in cond and meta.get("source") != cond["source"]:
        return False
    if "max_params_b" in cond:
        p = meta.get("max_params_b")
        if p is None or p < 0 or p > cond["max_params_b"]:
            return False
    if "cost_free" in cond:
        is_open_source = "오픈소스" in str(meta.get("cost", ""))
        if is_open_source != cond["cost_free"]:
            return False
    if "max_price_in" in cond:
        price = _parse_price_in(meta.get("cost", ""))
        if price is None or price > cond["max_price_in"]:
            return False
    return True


def resolve_model_ground_truth(rule: dict, all_docs: list[tuple[str, dict]]) -> dict[str, float]:
    #must/must_any 를 만족하면 partial, boost도 만족하면 relevant
    weights: dict[str, float] = {}
    for doc_id, meta in all_docs:
        base_ok = True
        if "must" in rule and not _match_condition(meta, rule["must"]):
            base_ok = False
        if base_ok and "must_any" in rule and not any(
            _match_condition(meta, c) for c in rule["must_any"]
        ):
            base_ok = False
        if not base_ok:
            continue
        if "boost" in rule and _match_condition(meta, rule["boost"]):
            weights[doc_id] = RELEVANT_WEIGHT
        elif "boost" in rule:
            weights[doc_id] = PARTIAL_WEIGHT
        else:
            weights[doc_id] = RELEVANT_WEIGHT
    return weights


def get_all_docs(item_type: str) -> list[tuple[str, dict]]:
    collection = vector_store._get_collection(item_type)
    data = collection.get(include=["metadatas"])
    return list(zip(data["ids"], data["metadatas"]))


# 검색 + 리랭킹  

def rerank_with_ids(query: str, ids: list[str], documents: list[str], metadatas: list[dict], top_n: int = TOP_K):
    if not documents:
        return []
    pairs = [[query, doc] for doc in documents]
    scores = reranker.model.predict(pairs)
    if isinstance(scores, float):
        scores = [scores]
    combined = list(zip(ids, documents, metadatas, (float(s) for s in scores)))
    combined.sort(key=lambda x: x[3], reverse=True)
    return combined[:top_n]


async def retrieve_top_ids(query: str, item_type: str) -> list[str]:
    results = await vector_store.query(query, n_results=20, item_type=item_type)
    ids = results["ids"][0] if results.get("ids") else []
    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    if not documents:
        return []
    ranked = rerank_with_ids(query, ids, documents, metadatas, top_n=TOP_K)
    return [r[0] for r in ranked]


# 지표 계산

def hit_and_rr(ranked_ids: list[str], gt_weights: dict[str, float]) -> tuple[float, float]:
    """weighted hit@5 (최상위 일치 가중치), reciprocal rank (최초 일치 기준)"""
    best_hit = 0.0
    rr = 0.0
    for rank, doc_id in enumerate(ranked_ids[:TOP_K], start=1):
        w = gt_weights.get(doc_id, 0.0)
        if w > best_hit:
            best_hit = w
        if w > 0 and rr == 0.0:
            rr = w / rank
    return best_hit, rr


# 환경 정보

def collect_env_info() -> dict:
    info = {
        "timestamp": datetime.now().isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "offline_mode": settings.OFFLINE_MODE,
        "embedding_model": settings.EMBEDDING_MODEL,
        "reranker_model": settings.RERANKER_MODEL,
        "model_device": settings.MODEL_DEVICE,
    }
    for pkg in ("sentence-transformers", "chromadb", "torch"):
        try:
            info[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            info[pkg] = "N/A"
    try:
        import psutil
        info["ram_total_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except ImportError:
        info["ram_total_gb"] = "N/A (psutil not installed)"
    return info


async def main():
    eval_set = load_json(EVAL_SET_PATH)
    model_rules = load_json(MODEL_RULES_PATH)
    all_model_docs = get_all_docs(ItemType.MODEL)

    ground_truth_cache: dict[str, dict[str, float]] = {}
    zero_match_rule_ids: list[str] = []
    for qid, rule in model_rules.items():
        weights = resolve_model_ground_truth(rule, all_model_docs)
        ground_truth_cache[qid] = weights
        if not weights:
            zero_match_rule_ids.append(qid)

    raw_runs = []
    classification_correct_total = 0
    classification_total = 0

    for repeat in range(1, REPEAT_N + 1):
        order = eval_set[:]
        random.shuffle(order)

        for item in order:
            qid = item["id"]
            query = item["query"]
            expected_categories = item["category"] if isinstance(item["category"], list) else [item["category"]]

            predicted = await query_classifier.classify(query)
            classification_total += 1
            is_correct = predicted.value in expected_categories
            if is_correct:
                classification_correct_total += 1

            record = {
                "repeat": repeat,
                "id": qid,
                "query": query,
                "expected_categories": expected_categories,
                "predicted": predicted.value,
                "classification_correct": is_correct,
                "retrieval_scored": False,
            }

            if qid in RETRIEVAL_EXCLUDE_IDS:
                raw_runs.append(record)
                continue

            if predicted == ItemType.GENERAL:
                raw_runs.append(record)
                continue

            if predicted == ItemType.AGENT:
                gt = {}
                for rel_id in (item.get("relevant") or []):
                    gt[rel_id] = RELEVANT_WEIGHT
                for par_id in (item.get("partial") or []):
                    gt.setdefault(par_id, PARTIAL_WEIGHT)
                if not gt:
                    raw_runs.append(record)
                    continue
                ranked_ids = await retrieve_top_ids(query, ItemType.AGENT)
            else:  # MODEL
                gt = ground_truth_cache.get(str(qid), {})
                if not gt:
                    raw_runs.append(record)
                    continue
                ranked_ids = await retrieve_top_ids(query, ItemType.MODEL)

            hit, rr = hit_and_rr(ranked_ids, gt)
            record.update({
                "retrieval_scored": True,
                "ranked_ids": ranked_ids,
                "hit_weight": hit,
                "reciprocal_rank": rr,
            })
            raw_runs.append(record)

    scored = [r for r in raw_runs if r["retrieval_scored"]]
    avg_hit = sum(r["hit_weight"] for r in scored) / len(scored) if scored else None
    avg_mrr = sum(r["reciprocal_rank"] for r in scored) / len(scored) if scored else None
    classification_accuracy = (
        classification_correct_total / classification_total if classification_total else None
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"eval_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "env": collect_env_info(),
            "repeat_n": REPEAT_N,
            "retrieval_excluded_ids": sorted(RETRIEVAL_EXCLUDE_IDS),
            "zero_match_rule_ids": zero_match_rule_ids,
            "summary": {
                "classification_accuracy": classification_accuracy,
                "classification_n": classification_total,
                "hit_at_5": avg_hit,
                "mrr": avg_mrr,
                "retrieval_n": len(scored),
            },
            "raw_runs": raw_runs,
        }, f, ensure_ascii=False, indent=2)

    print(f"분류 정확도: {classification_accuracy:.3f} (n={classification_total})")
    print(f"hit@5: {avg_hit:.3f}, MRR: {avg_mrr:.3f} (n={len(scored)})")
    if zero_match_rule_ids:
        print(f"매칭 0건 규칙 (결과 미신뢰): {zero_match_rule_ids}")
    print(f"결과 저장: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
