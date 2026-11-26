# 싱글톤(LazyProxy) 도입 전후 요청당 지연시간 비교
# 모델 재로딩 >> 서버 기동 시 1회만 로드
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import settings
from sentence_transformers import SentenceTransformer

N = 5
QUERY = "한국어 잘하는 무료 LLM 추천해줘"


def bench_without_singleton() -> list[float]:
    times = []
    for _ in range(N):
        t0 = time.perf_counter()
        model = SentenceTransformer(
            settings.EMBEDDING_MODEL,
            device=settings.MODEL_DEVICE,
            local_files_only=settings.OFFLINE_MODE,
        )
        model.encode(QUERY)
        times.append(time.perf_counter() - t0)
    return times


def bench_with_singleton() -> tuple[float, list[float]]:
    t0 = time.perf_counter()
    model = SentenceTransformer(
        settings.EMBEDDING_MODEL,
        device=settings.MODEL_DEVICE,
        local_files_only=settings.OFFLINE_MODE,
    )
    load_time = time.perf_counter() - t0

    times = []
    for _ in range(N):
        t0 = time.perf_counter()
        model.encode(QUERY)
        times.append(time.perf_counter() - t0)
    return load_time, times


def avg(xs):
    return sum(xs) / len(xs)


if __name__ == "__main__":
    print(f"OFFLINE_MODE={settings.OFFLINE_MODE}, N={N}")

    without = bench_without_singleton()
    print(f"\n[도입 전 - 매 요청마다 재로딩] 요청당 시간: {[f'{t:.3f}s' for t in without]}")
    print(f"  평균: {avg(without):.3f}s")

    load_time, with_singleton = bench_with_singleton()
    print(f"\n[도입 후 - 1회 로딩({load_time:.3f}s) + 요청당 추론만]")
    print(f"  최초 로딩(서버 기동 시 1회, 요청 지연과 무관): {load_time:.3f}s")
    print(f"  요청당 추론 시간: {[f'{t:.4f}s' for t in with_singleton]}")
    print(f"  평균: {avg(with_singleton):.4f}s")

    reduction = (avg(without) - avg(with_singleton)) / avg(without) * 100
    print(f"\n요청당 평균 지연시간 감소율: {reduction:.1f}%")
    print(f"  ({avg(without):.3f}s -> {avg(with_singleton):.4f}s)")
