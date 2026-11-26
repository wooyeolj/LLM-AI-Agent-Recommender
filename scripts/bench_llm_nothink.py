# qwen3:4b의 thinking 모드 on/off 비교 
import asyncio
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

import httpx
import time

from app.core.config import settings
from app.services.ollama_client import SYSTEM_PROMPT, build_user_message
import bench_llm_model as blm

MODEL = "qwen3:4b"


async def generate_timed_think(query: str, context: str, think: bool) -> dict:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(query, context)},
        ],
        "stream": True,
        "think": think,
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


async def main():
    with open(blm.TEST_QUERIES_PATH, encoding="utf-8") as f:
        queries = json.load(f)["queries"]

    results = {"think_on": [], "think_off": []}
    for repeat in range(1, blm.REPEAT_N + 1):
        for item in queries:
            context = await blm.get_context(item["query"], item["expected_category"])
            for label, think in (("think_on", True), ("think_off", False)):
                r = await generate_timed_think(item["query"], context, think)
                r.update({"id": item["id"], "repeat": repeat, "label": label})
                results[label].append(r)
            print(f"repeat {repeat} id {item['id']} 완료")

    blm.summarize("qwen3:4b (think=True, 기존)", results["think_on"])
    blm.summarize("qwen3:4b (think=False)", results["think_off"])

    with open(os.path.join(SCRIPT_DIR, "results", "llm_nothink_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
