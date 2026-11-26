# LLM 모델 비교: qwen3:4b vs llama3.2:3b (TTFT / tokens-per-sec / 총 응답시간)
import asyncio
import json
import os
import sys
import time

import httpx

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from app.core.config import settings
from app.core.types import ItemType
from app.services.vector_store import vector_store
from app.services.reranker import reranker
from app.services.ollama_client import SYSTEM_PROMPT, build_user_message

MODELS = ["qwen3:4b", "llama3.2:3b"]
REPEAT_N = 5
TEST_QUERIES_PATH = os.path.join(SCRIPT_DIR, "test_queries.json")


async def get_context(query: str, category) -> str:
    cat = category[0] if isinstance(category, list) else category
    if cat == "GENERAL":
        return ""
    item_type = ItemType.AGENT if cat == "AGENT" else ItemType.MODEL

    results = await vector_store.query(query, n_results=20, item_type=item_type)
    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results["metadatas"] else []
    if not documents:
        return ""
    reranked = await asyncio.to_thread(reranker.rerank, query, documents, metadatas, 5)
    return "\n\n".join(r["text"] for r in reranked)


async def generate_timed(model: str, query: str, context: str) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(query, context)},
        ],
        "stream": True,
    }
    t_start = time.perf_counter()
    ttft = None
    answer_chars = 0
    eval_count = eval_duration = None

    async with httpx.AsyncClient(timeout=180.0) as client:
        async with client.stream("POST", settings.ollama_chat_url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("done"):
                    eval_count = data.get("eval_count")
                    eval_duration = data.get("eval_duration")
                    break
                chunk = data.get("message", {}).get("content", "")
                if chunk:
                    if ttft is None:
                        ttft = time.perf_counter() - t_start
                    answer_chars += len(chunk)

    total_time = time.perf_counter() - t_start
    tokens_per_sec = (eval_count / (eval_duration / 1e9)) if eval_count and eval_duration else None
    return {
        "ttft": ttft,
        "total_time": total_time,
        "tokens_per_sec": tokens_per_sec,
        "eval_count": eval_count,
        "answer_chars": answer_chars,
    }


def summarize(label: str, runs: list[dict]):
    ttfts = [r["ttft"] for r in runs if r["ttft"] is not None]
    tps = [r["tokens_per_sec"] for r in runs if r["tokens_per_sec"]]
    totals = sorted(r["total_time"] for r in runs)
    median = totals[len(totals) // 2]
    p95 = totals[min(int(len(totals) * 0.95), len(totals) - 1)]

    print(f"\n[{label}] n={len(runs)}")
    print(f"  TTFT 평균: {sum(ttfts)/len(ttfts):.3f}s")
    print(f"  tokens/sec 평균: {sum(tps)/len(tps):.2f}")
    print(f"  총 응답시간 median: {median:.3f}s, p95: {p95:.3f}s")


async def main():
    with open(TEST_QUERIES_PATH, encoding="utf-8") as f:
        queries = json.load(f)["queries"]

    results = {m: [] for m in MODELS}
    for repeat in range(1, REPEAT_N + 1):
        for item in queries:
            context = await get_context(item["query"], item["expected_category"])
            for model in MODELS:
                r = await generate_timed(model, item["query"], context)
                r.update({"id": item["id"], "repeat": repeat})
                results[model].append(r)
            print(f"repeat {repeat} id {item['id']} 완료")

    for model in MODELS:
        summarize(model, results[model])

    with open(os.path.join(SCRIPT_DIR, "results", "llm_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
