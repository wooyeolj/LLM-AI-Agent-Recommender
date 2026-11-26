# eval_100.json의 MODEL 쿼리 워밍업 스크립트.
# OFFLINE_MODE=false 확인!
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.pipeline.recommender import recommender_pipeline, get_pricing

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


async def main():
    with open(os.path.join(SCRIPT_DIR, "model_rules.json"), encoding="utf-8") as f:
        model_rules = json.load(f)
    with open(os.path.join(SCRIPT_DIR, "eval_100.json"), encoding="utf-8") as f:
        eval_set = json.load(f)
    by_id = {str(item["id"]): item["query"] for item in eval_set}

    pricing = await get_pricing()
    for qid in model_rules:
        query = by_id.get(qid)
        if not query:
            print(f"[{qid}] eval_100.json에 없음, 스킵")
            continue
        print(f"[{qid}] {query}")
        try:
            _, table_data, _ = await recommender_pipeline._gather_model_data(query, pricing)
            print(f"  -> {len(table_data)}건 반환")
        except Exception as e:
            print("  error:", e)


if __name__ == "__main__":
    asyncio.run(main())
