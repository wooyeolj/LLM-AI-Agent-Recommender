# gemma3:4b(현재 production 기본값) 속도+품질 측정 - qwen3:4b/llama3.2:3b 비교에 기준선 추가
import asyncio
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

import bench_llm_model as blm
import bench_llm_quality as blq

MODEL = "gemma3:4b"


async def run_speed():
    with open(blm.TEST_QUERIES_PATH, encoding="utf-8") as f:
        queries = json.load(f)["queries"]

    runs = []
    for repeat in range(1, blm.REPEAT_N + 1):
        for item in queries:
            context = await blm.get_context(item["query"], item["expected_category"])
            r = await blm.generate_timed(MODEL, item["query"], context)
            r.update({"id": item["id"], "repeat": repeat})
            runs.append(r)
            print(f"[속도] repeat {repeat} id {item['id']} 완료")

    blm.summarize(MODEL, runs)
    return runs


async def run_quality():
    with open(blm.TEST_QUERIES_PATH, encoding="utf-8") as f:
        queries = json.load(f)["queries"]

    answers = {}
    for item in queries:
        context = await blm.get_context(item["query"], item["expected_category"])
        answer = await blq.generate_full(MODEL, item["query"], context, think=None)
        answers[item["id"]] = answer
        print(f"[품질] id {item['id']} 완료")
    return answers


async def main():
    speed_runs = await run_speed()
    quality_answers = await run_quality()

    with open(os.path.join(SCRIPT_DIR, "results", "llm_gemma_raw.json"), "w", encoding="utf-8") as f:
        json.dump({"speed": speed_runs, "quality": quality_answers}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
