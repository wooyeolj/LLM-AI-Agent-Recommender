# qwen3:4b(think=False) vs llama3.2:3b 답변 품질 비교용 1회 생성 (반복 없음, 전체 답변 텍스트 보존)
import asyncio
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

import httpx

from app.core.config import settings
from app.services.ollama_client import SYSTEM_PROMPT, build_user_message
import bench_llm_model as blm


async def generate_full(model: str, query: str, context: str, think: bool | None) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(query, context)},
        ],
        "stream": True,
    }
    if think is not None:
        payload["think"] = think

    chunks = []
    async with httpx.AsyncClient(timeout=300.0) as client:
        async with client.stream("POST", settings.ollama_chat_url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("done"):
                    break
                chunk = data.get("message", {}).get("content", "")
                if chunk:
                    chunks.append(chunk)
    return "".join(chunks)


async def main():
    with open(blm.TEST_QUERIES_PATH, encoding="utf-8") as f:
        queries = json.load(f)["queries"]

    results = []
    for item in queries:
        context = await blm.get_context(item["query"], item["expected_category"])
        qwen_answer = await generate_full("qwen3:4b", item["query"], context, think=False)
        llama_answer = await generate_full("llama3.2:3b", item["query"], context, think=None)
        results.append({
            "id": item["id"],
            "query": item["query"],
            "expected_category": item["expected_category"],
            "context": context,
            "qwen3_4b_answer": qwen_answer,
            "llama3_2_3b_answer": llama_answer,
        })
        print(f"id {item['id']} 완료")
        with open(os.path.join(SCRIPT_DIR, "results", "llm_quality_raw.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
