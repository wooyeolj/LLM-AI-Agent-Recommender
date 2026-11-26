# HuggingFace REST API 크롤러 - 초기 DB용
import logging
import re
import httpx

logger = logging.getLogger(__name__)

HF_API_BASE = "https://huggingface.co/api/models"
HEADERS = {"Accept": "application/json"}

# HF pipeline_tag 태그
HF_PIPELINE_TAGS = {
    "text-generation", "text-to-image", "image-to-text", "image-to-image",
    "text-to-speech", "text-to-audio", "automatic-speech-recognition",
    "translation", "summarization", "question-answering",
    "text-classification", "token-classification", "zero-shot-classification",
    "object-detection", "image-classification", "image-segmentation",
    "feature-extraction", "conversational",
}

# 모델명에서 파라미터 수 추출
PARAMS_NAME_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*[bB](?:illion)?(?![\w])")


def extract_max_params_b(model_id: str, item: dict) -> float | None:
    safetensors_total = item.get("safetensors", {}).get("total")
    if safetensors_total:
        return round(safetensors_total / 1_000_000_000, 2)

    match = PARAMS_NAME_PATTERN.search(model_id)
    if match:
        return float(match.group(1))
    return None


def parse_item(item: dict) -> dict | None:
    model_id = item.get("modelId") or item.get("id", "")
    if not model_id:
        return None

    tags = item.get("tags", [])
    description = (
        item.get("cardData", {}).get("model_description")
        or item.get("description")
        or ""
    )
    if description and len(description) > 300:
        description = description[:300].rsplit(" ", 1)[0] + "..."

    return {
        "name": model_id,
        "url": f"https://huggingface.co/{model_id}",
        "description": description or f"HuggingFace 모델: {model_id}",
        "type": "MODEL",
        "pipeline_tag": item.get("pipeline_tag", ""),
        "downloads": item.get("downloads", 0),
        "likes": item.get("likes", 0),
        "tags": tags,
        "createdAt": item.get("createdAt", ""),
        "cost": "무료 (오픈소스)",
        "source": "hf",
        "max_params_b": extract_max_params_b(model_id, item),
    }


class HuggingFaceCrawler:
    def __init__(self):
        self.base_url = HF_API_BASE

    #실시간 검색 용
    async def fetch_models(self, search_query: str = None, limit: int = 10) -> list[dict]:

        params = {"sort": "downloads", "limit": limit, "full": "true"}

        if not search_query:
            params["pipeline_tag"] = "text-generation"
        elif search_query.lower() in HF_PIPELINE_TAGS:
            params["pipeline_tag"] = search_query.lower()
        else:
            params["search"] = search_query

        async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True) as client:
            try:
                response = await client.get(self.base_url, params=params, timeout=20.0)
                if response.status_code == 400 and "search" in params:
                    logger.warning("HF 검색어 오류 (%r) — text-generation 상위 모델로 대체", search_query)
                    params = {"sort": "downloads", "limit": limit, "full": "true",
                              "pipeline_tag": "text-generation"}
                    response = await client.get(self.base_url, params=params, timeout=20.0)
                response.raise_for_status()
            except Exception as e:
                logger.error("HuggingFace API 연결 실패: %s", e)
                return []

        return [m for item in response.json() if (m := parse_item(item))]

    #초기화 용
    async def fetch_top_models(self, limit: int = 50) -> list[dict]:
        params = {
            "sort": "downloads",
            "limit": limit,
            "pipeline_tag": "text-generation",
            "full": "true",
        }
        async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True) as client:
            try:
                response = await client.get(self.base_url, params=params, timeout=30.0)
                response.raise_for_status()
            except Exception as e:
                logger.error("HuggingFace API 연결 실패: %s", e)
                return []

        return [m for item in response.json() if (m := parse_item(item))]


hf_crawler = HuggingFaceCrawler()
