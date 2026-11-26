# LLM & AI Agent 추천 시스템

![Unit Tests](https://github.com/wooyeolj/LLM-AI-Agent-Recommender/actions/workflows/test.yml/badge.svg)

2022년 ChatGPT 출시 이후 수백 개의 LLM과 에이전트 프레임워크가 출시되면서, 목적에 맞는 AI 도구를 선택하는 것이 하나의 과제가 되었다.
이 프로젝트는 사용자의 자연어 질문을 기반으로 HuggingFace, OpenRouter, GitHub API를 이용해 실시간으로 데이터를 수집하고, RAG (검색 증강 생성) 기술로 최적의 LLM 모델 또는 AI 에이전트 프레임워크를 제공한다.

---

## 목차

- [프로젝트 소개](#프로젝트-소개)
- [프로젝트 데모](#프로젝트-데모)
- [모델 특징](#모델-특징)
- [아키텍처](#아키텍처)
- [설계 결정](#설계-결정)
- [크롤링 전략](#크롤링-전략)
- [기술 스택](#기술-스택)
- [프로젝트 구조](#프로젝트-구조)
- [배포 설계](#배포-설계)
- [실행 방법](#실행-방법)
- [AI 모델 · 추론 환경 교체](#ai-모델--추론-환경-교체)
- [환경변수](#환경변수-env)
- [테스트](#테스트)
- [분류 정확도 평가](#분류-정확도-평가)
- [RAG 품질 평가](#rag-품질-평가)
- [성능 벤치마크 (A/B 테스트)](#성능-벤치마크-ab-테스트)
- [기술적 도전과 해결](#기술적-도전과-해결)
- [파인튜닝](#파인튜닝)
- [AWS 인프라 구축 및 배포](#AWS-인프라-구축-및-배포)
- [향후 개선 방향](#향후-개선-방향)

---

## 프로젝트 소개

본 프로젝트는 AI 도구의 선택 장벽을 낮추기 위해 사용자의 자연어 질문을 기반으로 최적의 AI 도구를 찾는다.
최초 1회 `init_db.py`로 초기 DB를 구성하며, 이후 요청마다 **분류–검색–크롤링–리랭킹–생성** 의 5단계 파이프라인이 동작한다.

**초기화**

`init_db.py` 실행 시 HuggingFace 상위 50개 모델, OpenRouter 카탈로그, 미리 선정한 GitHub 에이전트 프레임워크 15개를 수집해 ChromaDB에 저장

**요청 처리**

1. 사용자 질문을 **키워드 분류 + LLM fallback(gemma3:4b)** 으로 분류 (MODEL / AGENT / GENERAL)
2. 질문을 **임베딩(BGE-m3-ko)** 해 ChromaDB에서 유사 후보 20개 검색
3. 캐시에 없는 키워드이거나 TTL(14일)이 만료된 경우 **HuggingFace / GitHub API** 에서 실시간 수집 후 DB UPSERT (UPDATE & INSERT)
4. **리랭킹(BGE-reranker-v2-m3)** 으로 쿼리 관련도를 비교해 상위 3~5개 선별
5. **Ollama(gemma3:4b)** 가 선별된 결과를 SSE 스트리밍을 통한 자연어 답변으로 제공

외부 유료 API 없이 완전 로컬 실행이 가능하며, Docker와 로컬 환경을 모두 지원한다.

---

## 프로젝트 데모

<img width="1500" alt="Animation" src="https://github.com/user-attachments/assets/0da8730a-0b4a-43f0-8279-4ac8502bc206" />

<br>

<table>
  <tr>
    <td colspan="2"><b>질문 :</b> 그림을 잘 그리는 저렴한 AI 추천해줘 &nbsp;&nbsp; <b>기대 카테고리 :</b> MODEL</td>
  </tr>
  <tr>
    <td width="90%"><img width="100%" alt="모델" src="https://github.com/user-attachments/assets/7aea442f-0670-4b6a-8435-dddca05c3287" /></td>
    <td width="10%" align="center"><b>MODEL</b></td>
  </tr>
  <tr>
    <td colspan="2"><b>질문 :</b> 매일 아침 뉴스를 요약해서 자동으로 보내는 시스템을 만들고 싶어 &nbsp;&nbsp; <b>기대 카테고리 :</b> AGENT</td>
  </tr>
  <tr>
    <td width="90%"><img width="100%" alt="에이전트" src="https://github.com/user-attachments/assets/cd1de979-b15d-4bc3-bdbf-ea29f05609f2" /></td>
    <td width="10%" align="center"><b>AGENT</b></td>
  </tr>
  <tr>
    <td colspan="2"><b>질문 :</b> 하루에 물을 얼마나 마시면 좋아? &nbsp;&nbsp; <b>기대 카테고리 :</b> GENERAL</td>
  </tr>
  <tr>
    <td width="90%"><img width="100%" alt="제네럴" src="https://github.com/user-attachments/assets/8323fa66-773c-4f85-8683-4d5ed611533b" /></td>
    <td width="10%" align="center"><b>GENERAL</b></td>
  </tr>
</table>





---

## 모델 특징

### Gemma3:4b — 로컬 추론 LLM

| 항목 | 내용 |
|------|------|
| 크기 | 4B 파라미터로 CPU, Google Colab 무료 환경에서도 안정적 |
| 한국어 | 모델 크기 대비 한국어 이해 및 구조화된 답변 생성 품질 우수 |
| 선택 이유 | 외부 API 비용 없이 로컬 실행을 유지하면서도 실용적인 품질 확보 |

### dragonkue/BGE-m3-ko — 임베딩

| 항목 | 내용 |
|------|------|
| 베이스 | BAAI/BGE-M3 (다국어 임베딩 SOTA 모델) |
| 특화 | 한국어 데이터로 추가 파인튜닝 |
| 선택 이유 | 기반 모델 대비 한국어 쿼리 의미 매칭 정확도 향상 |

### BAAI/bge-reranker-v2-m3 — 리랭킹

| 항목 | 내용 |
|------|------|
| 베이스 | 임베딩 모델과 동일한 아키텍처 기반(BGE) — 언어를 같은 방식으로 이해해 검색과 리랭킹 일관성 유지 |
| 구조 | Cross-Encoder — 쿼리와 문서 쌍을 직접 비교해 정밀한 관련도 점수 산출 |
| 선택 이유 | 벡터 검색의 한계를 보완해 상위 결과의 정확도를 높임 |

---

## 아키텍처

```
사용자 질문 ── (최대 2,000자)
    │
    ▼
[쿼리 분류기] ── 키워드 기반 1차 분류 → MODEL / AGENT / GENERAL
    │              모호한 경우 LLM fallback (gemma3:4b)
    ▼
[벡터 검색] ── ChromaDB (cosine 유사도)
    │           llm_items DB / agent_items DB
    ▼
[실시간 크롤링] ── 캐시에 없는 키워드 또는 TTL(14일) 만료 시 실행
    │              HuggingFace API (모델) / GitHub API (에이전트)
    ▼
[리랭커] ── BGE-reranker-v2-m3 (Cross-Encoder)
    │        MODEL 상위 5개 / AGENT 상위 3개 선별
    ▼
[LLM 답변 생성] ── Ollama (gemma3:4b)
    │              선별 결과로 답변 생성
    ▼
SSE 스트리밍 → Streamlit UI (실시간 출력)
```

---

## 설계 결정

주요 기술 선택의 배경과 강점을 정리

| 결정 | 대안 | 선택 이유 및 강점 | 소스코드 |
|------|------|-----------------|---------|
| **Retrieve & Rerank** ChromaDB(20개) → CrossEncoder(MODEL 5개 / AGENT 3개) | CrossEncoder만 전체 DB에 적용 | CrossEncoder는 쿼리-문서 쌍을 하나씩 비교하므로 문서 수에 비례해 시간이 증가. ChromaDB로 후보를 먼저 좁혀 정밀도 및 속도 확보 | `app/pipeline/recommender.py` |
| **카테고리 분류** MODEL / AGENT / GENERAL | 분류 없음 또는 2분류 | MODEL/AGENT는 각각 다른 DB로 저장 및 검색이 이뤄지고, GENERAL은 LLM으로 바로 처리해 불필요한 검색을 방지 | `app/services/query_classifier.py` |
| **분류 구조** 키워드 1차 → LLM fallback | 모든 쿼리를 LLM으로 분류 | "LLM", "에이전트" 등 명확한 키워드가 있는 쿼리는 수ms 내 분류 가능. LLM 호출(0.5~5초)은 키워드 분류가 불가능한 경우에만 발생해 평균 응답 시간 단축 | `app/services/query_classifier.py` |
| **SSE 스트리밍** | 일반 HTTP 또는 WebSocket | 본 서비스는 서버→클라이언트 단방향 스트리밍만 필요. SSE는 HTTP 표준으로 FastAPI `StreamingResponse`로 간단히 구현되어 사용자의 체감 대기 시간 단축 | `app/api/routes.py` |
| **싱글톤 패턴** (임베딩 · 리랭커) | 요청마다 모델 로드 | BGE-m3-ko, CrossEncoder 각각 초기 로드에 10~30초 소요. 첫 요청 시 한 번만 로드하는 싱글톤 구조로 추가 지연 방지 | `app/services/embedder.py`, `app/services/reranker.py` |
| **한국어 태그 보강** (`PIPELINE_KO`) | 영어 원문 그대로 저장 | "그림 그려줘"와 "text-to-image" 간 임베딩 거리가 큼. 한국어 동의어("이미지생성 그림생성")를 미리 매핑해 한국어 쿼리와 태그 간 매칭 정확도 향상 | `crawler/data_processor.py` |
| **Ollama 로컬 LLM** | LLM API | API 키 없이 누구나 실행 가능해 접근성 확보 및 모델 교체 유연성 제공 | `app/services/ollama_client.py` |
| **프롬프트 인젝션 부분 방어** system/user 역할 분리 + SYSTEM_PROMPT 가드 | 지시문과 사용자 입력 혼합 | 지시문은 system, 사용자 입력은 user로 격리해 입력값이 지시문을 덮어쓰는 것을 방지하고, 지시문에 프롬프트 인젝션 거부 규칙을 추가. | `app/services/ollama_client.py` |
| **리랭커 점수 필터** 임계값 미만 차단 | 필터링 없음 | logit -1.0 미만 문서를 차단해 "GPT-9" 같은 가공 모델명 입력 시 발생하는 LLM 환각 위험 감소. | `app/pipeline/recommender.py` |

---

## 크롤링 전략

| 소스 | 수집 항목 | 수집 시점 |
|------|----------|----------|
| **HuggingFace API** | 모델명, 설명, pipeline_tag, 다운로드수, 좋아요, 태그, 출시일 | 초기화 + 실시간(TTL) |
| **OpenRouter API** | 모델명, 설명, 가격(입출력 per 1M tokens), 출시일 | 초기화 + 실시간(TTL) |
| **GitHub API** | 별점, 업데이트일, 지원 LLM, 로컬 지원 여부, 설명, 사용 사례 | 초기화 + 실시간(TTL) |

- HuggingFace 모델에는 다운로드수·좋아요 지표가 표시되며, OpenRouter 모델은 해당 지표를 제공하지 않아 `-`로 표시
- 쿼리 키워드와 pipeline tag 매핑으로 필터링 정확도 향상
- 동일 키워드는 14(TTL)일간 재크롤링 하지 않음
- 임베딩 결과는 FIFO 방식으로 512개까지 메모리 캐싱

---

## 기술 스택

| 분류 | 기술 |
|------|------|
| 언어 | Python 3.11+ |
| LLM | Ollama + gemma3:4b (로컬 실행) |
| 임베딩 | dragonkue/BGE-m3-ko (한국어 특화 튜닝) |
| 리랭킹 | BAAI/bge-reranker-v2-m3 |
| ML 라이브러리 | sentence-transformers (임베딩 · CrossEncoder 실행) |
| 벡터 DB | ChromaDB |
| 백엔드 | FastAPI + uvicorn (SSE 스트리밍) |
| HTTP 클라이언트 | httpx (Ollama · HuggingFace · GitHub API 비동기 통신) |
| 프론트엔드 | Streamlit |
| 요청 속도 제한 | slowapi (10 req/min) |
| 컨테이너 | Docker |

---

## 프로젝트 구조

```
my-llm-project/
├── app/
│   ├── main.py                    # FastAPI 앱 진입
│   ├── api/routes.py              # FastAPI 엔드포인트
│   ├── core/
│   │   ├── config.py              # 환경변수 관리
│   │   ├── types.py               # 카테고리 Enum 정의 (MODEL / AGENT / GENERAL)
│   │   ├── limiter.py             # slowapi 요청 속도 제한
│   │   └── utils.py               # LazyProxy (ML 모델 지연 로딩)
│   ├── pipeline/recommender.py    # RAG 파이프라인 (분류→검색→크롤링→리랭킹→생성)
│   └── services/
│       ├── embedder.py            # BGE-m3-ko 임베딩
│       ├── vector_store.py        # ChromaDB 저장 및 검색
│       ├── reranker.py            # BGE-reranker-v2-m3 리랭킹
│       ├── query_classifier.py    # 쿼리 분류
│       └── ollama_client.py       # LLM 응답 생성
├── crawler/
│   ├── huggingface_crawler.py     # HF API 수집
│   ├── openrouter_crawler.py      # OpenRouter API 수집
│   ├── github_crawler.py          # GitHub API 수집
│   └── data_processor.py          # 크롤링 데이터 가공 · 저장
├── scripts/
│   ├── init_db.py                 # 초기 DB 구축
│   ├── run_crawler.py             # 수동 크롤링 트리거
│   ├── evaluate_queries.py        # 쿼리 분류 정확도 평가
│   ├── evaluate_rag.py            # RAG 품질 평가 (RAG Triad + CrossEncoder)
│   └── test_queries.json          # 평가용 쿼리 모음
├── tests/
│   ├── unit/                      # 외부 서비스 없이 실행 가능한 단위 테스트
│   │   ├── test_functions.py
│   │   ├── test_ollama_client.py
│   │   └── test_query_classifier.py
│   └── integration/               # 실제 서비스 연결 필요한 통합 테스트
│       ├── test_embedder.py
│       ├── test_reranker.py
│       ├── test_vector_rerank.py
│       ├── test_crawler.py
│       ├── test_pipeline.py
│       └── test_api.py
├── frontend.py                    # Streamlit UI (SSE 스트리밍)
├── .env.example                   # 환경변수 템플릿
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## 배포 설계

로컬 · Docker 동시 지원

Ollama(LLM)는 **호스트**에서 실행되고, 백엔드(FastAPI)와 UI(Streamlit)는 **로컬 또는 Docker** 중 선택해 실행할 수 있다.

**LLM 교체 유연성**
LLM이 호스트에서 분리 실행되므로 `.env`의 `OLLAMA_MODEL`로 모델을 교체하거나, `OLLAMA_URL`로 추론 환경을 Google Colab의 GPU로 전환할 수 있다.

**로컬 · Docker 주소 자동 전환**
`config.py`가 로컬 기본 주소(`127.0.0.1:11434`)를 제공하고, Docker 실행 시 `docker-compose.yml`가 도커 주소(`host.docker.internal:11434`)로 덮어써 두 구성 모두 .env 수정 없이 실행 가능하다.

---

## 실행 방법

### 사전 요구사항

- Python 3.11+
- [Ollama](https://ollama.ai) 설치 및 모델 다운로드

```bash
ollama pull gemma3:4b
```

최초 실행 시 임베딩(BGE-m3-ko) 및 리랭커(bge-reranker-v2-m3) 모델이 자동으로 다운로드되며 사용자의 환경에 따라 수 분 소요됨

### 로컬 실행

```bash
# 1. 가상환경 생성 및 활성화
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\Activate.ps1      # Windows (PowerShell)

# 2. 의존성 설치
pip install -r requirements.txt

# 3. 환경변수 설정
cp .env.example .env

# 4. 초기 DB 구축
python3 scripts/init_db.py

# 5. 백엔드 실행
python3 app/main.py

# 6. 프론트엔드 실행 (새 터미널)
streamlit run frontend.py
```

브라우저에서 `http://localhost:8501` 접속

### Docker 실행

LLM(Ollama)만 호스트에서 실행하고, FastAPI 백엔드와 Streamlit UI는 Docker로 실행한다.

```bash
# 1. Ollama 서비스 확인 (호스트에서 실행 됨)
ollama pull gemma3:4b

# 2. 환경변수 설정
cp .env.example .env

# 3. 초기 DB 구축 (최초 1회)
docker compose run --rm app python3 scripts/init_db.py

# 4. 전체 실행
docker compose up --build
```

브라우저에서 `http://localhost:8501` 접속

---

## AI 모델 · 추론 환경 교체

### AI 모델 교체

LLM 모델   : .env의 `OLLAMA_MODEL` 교체
임베딩 모델 : .env의 `EMBEDDING_MODEL` 교체
리랭킹 모델 : .env의 `RERANKER_MODEL` 교체

### 추론 환경 교체 (Colab)

```python
# Colab 셀에서 실행
!curl -fsSL https://ollama.ai/install.sh | sh
!ollama pull gemma3:4b &
!pip install pyngrok
from pyngrok import ngrok
url = ngrok.connect(11434, "http")
print(url)  # URL을 .env의 OLLAMA_URL로 교체
```

### 추론 디바이스 교체

| 환경 | 설정 | 비고 |
|------|------|------|
| CPU (기본) | `MODEL_DEVICE=cpu` | 추가 설치 없음 |
| GPU (CUDA) | `MODEL_DEVICE=cuda` | CUDA 버전 PyTorch 별도 설치 필요 |
| Google Colab | `MODEL_DEVICE=cuda` | T4 GPU 무료 제공, CUDA 기본 설치됨 |

---

## 환경변수 (.env)

| 변수 | 기본값 | 설명 |
|------|--------|------|
| `BACKEND_HOST` | `0.0.0.0` | FastAPI 서버 호스트 |
| `BACKEND_PORT` | `8000` | FastAPI 서버 포트 |
| `BACKEND_URL` | `http://localhost:8000` | 백엔드 서버 주소 |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | LLM 서버 주소 |
| `OLLAMA_MODEL` | `gemma3:4b` | Ollama LLM 모델명 |
| `MODEL_DEVICE` | `cpu` | 추론 디바이스 (cpu / cuda) |
| `EMBEDDING_MODEL` | `dragonkue/BGE-m3-ko` | 임베딩 모델 |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | 리랭킹 모델 |
| `CACHE_TTL_DAYS` | `14` | 크롤링 및 가격 정보 캐시 TTL (일) |
| `GITHUB_TOKEN` | (선택) | GitHub API 인증 토큰. 미설정 시 60 req/h, 설정 시 5,000 req/h |
| `CHROMA_DB_PATH` | `<프로젝트루트>/data/chroma_data` | ChromaDB 저장 경로 |


---

## 테스트

### 단위 테스트 (외부 서비스 불필요)

```bash
pytest tests/unit/ -v
```

### 통합 테스트 (임베딩·리랭킹·ChromaDB 필요)

```bash
pytest tests/integration/ -m integration -v
```

### 서버 응답 테스트 (백엔드 실행 필요)

```bash
pytest tests/integration/test_api.py -m integration -v
```

---

## 분류 정확도 평가

```bash
python3 scripts/evaluate_queries.py
```

`scripts/test_queries.json`에 정의된 10개의 쿼리를 각 5회 실행하여 분류 정확도와 평균 분류 속도를 평가.

| 쿼리 | 기대 카테고리 | 분류 경로 |
|------|-------------|-----------|
| 내가 수집한 자료들로 발표 ppt를 만들 무료 AI를 추천해줘 | MODEL 또는 AGENT | LLM fallback |
| 그림을 잘 그리는 저렴한 AI 추천해줘 | MODEL | LLM fallback |
| 내 자금관리를 도와줄 비서가 필요해 | AGENT | 키워드 히트 |
| 내 물리학 수업 과제를 도와줄 고성능 AI를 추천해줘 | MODEL | LLM fallback |
| 하루에 물을 얼마나 마시면 좋아? | GENERAL | LLM fallback |
| 한국어 잘하는 무료 LLM 추천해줘 | MODEL | 키워드 히트 |
| 코딩 잘하는 ai는 뭐가 있어? | MODEL | LLM fallback |
| 매일 아침 뉴스를 요약해서 자동으로 보내는 시스템을 만들고 싶어 | AGENT | LLM fallback |
| 내 일정 관리를 도와줄 시스템이 필요해 | AGENT | LLM fallback |
| 파이썬이랑 자바 중 어느 것이 취업에 유리할까? | GENERAL | LLM fallback |


### 측정 결과

| 카테고리 | 정확도 | 비고 |
|---------|--------|------|
| MODEL | 100% (20/20) | |
| AGENT | 100% (15/15) | |
| GENERAL | 80% (8/10) | Q10 5회 중 2회 오분류 |
| 전체 | 96% (48/50) | |

LLM의 비결정적 특성으로 인해 재실행 시 분류 결과가 달라질 수 있다.
[`scripts/evaluate_queries_result.json`](scripts/evaluate_queries_result.json) 참조.

---

## RAG 품질 평가

```bash
python3 scripts/evaluate_rag.py
```

`scripts/test_queries.json`의 쿼리를 실행해 RAG 파이프라인의 품질을 평가.

### 측정 지표

| 지표 | 설명 | 범위 |
|------|------|------|
| Context Relevance | 검색된 문서가 질문과 얼마나 관련 있는가 | 0 ~ 1 |
| Groundedness | 생성된 답변이 검색 문서에 근거하는가 | 0 ~ 1 |
| Answer Relevance | 최종 답변이 원래 질문에 답하는가 | 0 ~ 1 |
| AVG RAG Score | 위 세 지표의 평균 (GENERAL 쿼리 제외) | 0 ~ 1 |
| CrossEncoder Top-1 | 리랭킹 1위 문서의 관련도 점수 (sigmoid) | 0 ~ 1 |
| CrossEncoder avg | 검색된 전체 문서 관련도 평균 (sigmoid) | 0 ~ 1 |

주의: Judge와 생성 모델이 동일(`gemma3:4b`)하므로 self-flattery 편향 주의. 절대값보다 쿼리 간 상대 비교에 활용하시오

### 측정 결과

`gemma3:4b` judge 답변품질 평균은 0.817 (AVG RAG Score). CrossEncoder 검색 관련성은 0.502 (Top-1, sigmoid)로 중립에 가깝다. judge LLM이 중립적인 검색 결과에도 높은 점수를 부여한다는 점에서 자기편향(self-flattery)을 수치로 확인 가능하다.

#### 쿼리별 요약

| Q | 분류 | Top-1 | RAG |
|---|------|-------|------|
| 1 | MODEL ✓ | 0.502 | 0.90 |
| 2 | MODEL ✓ | 0.503 | 0.90 |
| 3 | AGENT ✓ | 0.500 | 0.82 |
| 4 | MODEL ✓ | 0.501 | 0.97 |
| 5 | GENERAL ✓ | — | N/A |
| 6 | MODEL ✓ | 0.506 | 0.90 |
| 7 | MODEL ✓ | 0.505 | 0.90 |
| 8 | AGENT ✓ | 0.500 | 0.82 |
| 9 | AGENT ✓ | 0.500 | 0.77 |
| 10 | MODEL ✗ | 0.500 | 0.38 |

- AGENT 쿼리(Q3·Q8·Q9)는 미리 선정한 GitHub 에이전트 프레임워크 15개 고정 DB에서만 검색되며, 한국어 쿼리와 영어 메타데이터 간 도메인 갭으로 Top-1이 0.500(중립)에 수렴한다.
- Q10은 유일한 분류 오류 발생 쿼리로, 기대 카테고리가 GENERAL임에도 MODEL로 분류되었다. RAG 점수 0.38은 컨텍스트-질문 불일치를 judge가 감지한 결과이다. 

LLM의 비결정적 특성으로 인해 재실행 시 분류 결과가 달라질 수 있다.
[`scripts/evaluate_rag_result.json`](scripts/evaluate_rag_result.json) 참조.

---

## 성능 벤치마크 (A/B 테스트)

위 "분류 정확도 평가"·"RAG 품질 평가"와 별개로, 구조적 설계 결정(싱글턴, 리랭커, 임베딩 모델, 한국어 태그 매핑, LLM 모델 선택)이 실제로 효과가 있는지 **같은 코퍼스·같은 평가셋에서 조건 하나씩만 바꿔 측정**했다.

- 평가 스크립트: [`scripts/evaluate_retrieval.py`](scripts/evaluate_retrieval.py) + `scripts/bench_*.py`
- 평가셋: [`scripts/eval_100.json`](scripts/eval_100.json) (100문항) + [`scripts/model_rules.json`](scripts/model_rules.json) (문항별 정답 판정 규칙)
- 원본 결과: [`scripts/results/`](scripts/results/)

### 0. 평가 방법론

- **hit@5 / MRR 판정 기준**: `model_rules.json`에 정의된 `must`(필수 조건) / `must_any`(조건 중 하나) / `boost`(가중 조건)를 실제로 만족하는지로 채점한다. 조건을 전부 만족하면 1.0, 일부만 만족하면 0.5(부분 점수), 그 외 0점. 절대 값(0.5~0.6대)은 보수적으로 측정되며, **A/B 비교의 변화량**이 핵심
- **샘플 수(N) 고정**: 100문항 중 MODEL+AGENT 멀티카테고리 10문항은 모호성을 이유로, 분류 정확도 계산에는 포함하지만 리트리벌(hit@5/MRR) 계산에서는 항상 제외해 비교 대상 간 N을 동일하게 유지했다.
- **코퍼스 고정**: 모든 A/B 비교는 코퍼스를 동결한 상태에서 실행해, 크롤링 시점 차이로 인한 교란 요인을 제거했다.
- **측정 환경**: Docker 컨테이너(Linux 6.6, WSL2) / Python 3.11.15 / CPU 전용 추론(GPU 미사용) / sentence-transformers 5.4.1 / torch 2.11.0 / ChromaDB 1.5.8. 모든 벤치마크를 동일 환경에서 측정해 환경 차이로 인한 교란 요인을 제거. 절대적인 지연시간(ms/s) 수치는 추론 환경에서는 달라질 가능성 존재.

### 1. 싱글턴 패턴 

**가설:** 요청마다 임베딩 모델(SentenceTransformer)을 새로 생성하면 매번 모델 로딩 비용이 발생해 비효율적일 것이다.

**측정치:** 요청당 평균 지연시간 **3.210s → 0.148s** (N=5)

**결론:** **95.4% 감소.** `app/core/utils.py`의 `LazyProxy`로 최초 1회만 로드해 재사용하는 현재 구조의 효과를 정량적으로 확인.

### 2. 임베딩 모델 비교 — BGE-m3-ko vs Qwen3-Embedding-0.6B

**가설:** 한국어 특화 임베딩 모델이 범용 다국어 임베딩 모델보다 한국어 쿼리 리트리벌에서 더 정확할 것이다.

**측정치:** hit@5 **0.600 vs 0.533**, MRR **0.514 vs 0.420**, 쿼리 인코딩 시간 717.1ms vs 719.7ms (N=45)

**결론:** 한국어 특화 모델(BGE-m3-ko)이 정확도 전 지표에서 우세하고, 속도는 거의 동일해 **속도 희생 없이 정확도 우위를 확보**.

### 3. 리랭커 on/off

**가설:** 리랭커를 거치면 벡터 검색 top-20을 재정렬해 정확도가 유의미하게 개선될 것이다.

**측정치:** hit@5 **0.662(OFF) → 0.669(ON)**(+0.007), MRR **0.576 → 0.577**(+0.001), 평균 지연시간 **18.8ms → 6,377.5ms**(×339) (N=65)

**결론:** 정확도 개선은 1%p 미만인데 지연시간은 339배 증가함 — "리랭커를 쓰면 유의미하게 개선될 것"이라는 가설과 반대됨.

- **왜 효과가 작은가:** 이미 한국어 특화 임베딩(②)과 한국어 동의어 매핑(④)으로 벡터 검색 단계의 정렬 품질 자체가 높아, top-20 안에서의 순서가 CrossEncoder 없이도 이미 상위 5개에 정답이 몰려 있는 경우가 많다. 리랭커가 재정렬할 가능성이 애초에 적다.
- **왜 지연시간이 증가하는가:** 벡터 검색은 쿼리 1회 임베딩 후 코사인 유사도 계산(상수 시간에 가까움)인 반면, CrossEncoder 리랭킹은 쿼리-문서 20쌍을 **각각** 모델에 통과시켜야 해서 문서 수에 비례해 추론 횟수가 늘어난다. 

### 4. 한국어 동의어 매핑 (`PIPELINE_KO`) on/off

**가설:** HuggingFace `pipeline_tag`(영문)를 한국어 동의어로 매핑해 문서 텍스트를 구성하면 한국어 쿼리와의 임베딩 유사도가 개선될 것이다.

**측정치:** hit@5 **0.411(OFF) → 0.600(ON)**(+0.189), MRR **0.301 → 0.514**(+0.213) (N=45)

**결론:** 5개 벤치마크 중 **가장 큰 개선폭.** 한국어 서비스에서는 도메인 용어의 현지화가 가장 효과가 크다.

### 5. LLM 모델 비교 — gemma3:4b(현재 기본값) vs qwen3:4b(thinking on/off) vs llama3.2:3b

**가설:** gemma3:4b가 비슷한 크기의 다른 소형 모델보다 우월할 것이다.

**측정치 1 — 속도 (N=50, 5회×10문항):**

| 조건 | TTFT | 총응답시간 median | p95 | tokens/sec |
|---|---|---|---|---|
| gemma3:4b (현재 기본값) | 12.4s | 31.1s | 48.3s | 11.92 |
| qwen3:4b (think=True, 기본 설정) | 270.7s | 257.2s | 601.0s | 8.18 |
| qwen3:4b (think=False) | 13.7s | 191.5s | 436.5s | 8.93 |
| llama3.2:3b | 14.9s | 28.7s | 65.4s | 12.87 |

qwen3:4b는 thinking을 끄면 TTFT가 270.7s → 13.7s(−94.9%)로 줄지만, median 191.5s로 gemma3:4b(31.1s)·llama3.2:3b(28.7s)보다 6배 이상 느려, 순수 생성 속도에서 부족한 성능을 보임

**측정치 2 — 답변 품질 (동일 조건):**

| 모델 | 범위 밖(GENERAL) 질문 거절 | 할루시네이션 | 출력 상태 |
|---|---|---|---|
| gemma3:4b | 정확히 거절 | 2건 | 깨끗한 한국어 |
| qwen3:4b | 가장 일관되게 거절 | 거의 없음 | 영어 추론 노출 |
| llama3.2:3b | 범위를 벗어나 오답 | 다수 (근거 없는 추천) | 대체로 깨끗 |

**결론:** 세 모델을 모두 측정한 결과 **기본값인 gemma3:4b가 속도와 신뢰성의 균형이 가장 좋았다.** llama3.2:3b는 속도는 비슷하지만 범위 밖 질문에 오답하고 할루시네이션이 더 많았고, qwen3:4b는 답변 규칙은 가장 잘 지키지만 thinking을 꺼도 느리고 내부 추론이 그대로 노출되는 치명적 결함이 있었다. gemma3:4b도 완벽하지 않아(위 2건의 사실 오류) 프롬프트 가드레일 보강이 요구된다.

---

## 기술적 도전과 해결

### 소형 LLM의 선택지 순서 편향

**문제:** 분류 정확도 평가 중 LLM fallback 발생 시 AGENT가 정답인 쿼리를 반복적으로 MODEL로 분류하는 현상 발생

**원인:** 소형 LLM의 프롬프트에서 먼저 등장한 선택지를 선호하는 경향(Primacy Bias)으로 인해 모호한 쿼리는 항상 첫 번째 선택지인 MODEL로 분류함

**시도한 해결책:**
1. MODEL, AGENT 키워드 개선 → 특정 쿼리만 해결
2. 쿼리 문구 변경 → 근본 원인 해결 아님
3. **프롬프트 선택지 순서 변경 (`AGENT`를 먼저 제시)** → 문제 해결

**교훈:** 소형 LLM일수록 프롬프트 구조가 결과를 좌우한다.

### FlagReranker → CrossEncoder 교체

**문제:** 초기 리랭킹 구현에 FlagEmbedding 라이브러리의 `FlagReranker`를 사용했으나, `test_reranker` 실행 중 `XLMRobertaTokenizer` 호환 문제로 오류 발생.

**원인:** FlagEmbedding이 요구하는 토크나이저 버전과 설치된 transformers 버전이 충돌.

**해결:** sentence-transformers의 `CrossEncoder`로 교체. 동일한 `BAAI/bge-reranker-v2-m3` 모델을 사용하면서 의존성 충돌 없이 동작 성공.

**교훈:** 라이브러리 선택 시 기능뿐 아니라 의존성 충돌 가능성도 고려해야 한다. 더 범용적인 라이브러리가 안정성 면에서 유리하다.

---

## 파인튜닝
LLM의 도메인 특화 어휘 학습 및 구조화된 답변 생성 품질 향상을 위한 파인튜닝을 진행하였다.

Google Colab 무료 환경(T4 GPU)에서 **google/gemma-3-4b-it** 모델을 QLoRA로 직접 파인튜닝했다.

| 항목 | 내용 |
|------|------|
| 베이스 모델 | google/gemma-3-4b-it |
| 학습 방식 | QLoRA (4-bit NF4 양자화 + LoRA rank=16) |
| 데이터셋 | AI 도구 추천 Q&A 60개 설계 (MODEL 25 / AGENT 25 / GENERAL 10, 학습 48 / 검증 12) |
| 학습 환경 | Google Colab T4 GPU (15GB VRAM), 약 15분 |
| Eval Loss | 4.99 → 1.27 |
| Perplexity | 148.04 → 3.57 |
| ROUGE-1 | 0.22 → 0.20  |
| ROUGE-L | 0.18 → 0.17 |


1. **Eval Loss (검증 손실)** — 검증 문항 12개에 대한 예측 오차값. 4.99 → 1.27 약 75% 감소
2. **Perplexity (혼란도)** — 다음 단어 선택 시 후보 선택지 수. 148 → 3.57 약 98% 감소해 다음 단어를 확신 있게 예측한다.
3. **ROUGE-1** — 생성한 답변과 정답 문장 사이에서의 단어 겹침 비율(0~1). 0.22 → 0.20으로 소폭 낮아졌는데, 이는 파인튜닝 후 답변이 짧고 간결해지며 단어 수 자체가 줄었기 때문으로 추정됨.
4. **ROUGE-L** — 겹치는 단어들이 정답과 비슷한 순서까지 반영하는 값. ROUGE-1과 같은 이유로 소폭 낮아졌다.


<img width="2100" height="500" alt="comparison" src="https://github.com/user-attachments/assets/4b7df03c-bbd2-4b44-a498-e3348cfad4ad" />

> 파인튜닝 전은 장황하게 답변하는 반면, 파인튜닝 후는 핵심 도구명과 선택 근거만 간결하게 제시한다. 답변 포맷이 최적화되고, 필요한 토큰 수도 크게 줄었다.

<img width="2100" height="750" alt="training_loss"  src="https://github.com/user-attachments/assets/f2b81979-2155-4174-abb3-ae3cc5c3a293" />

> Train Loss는 5.08 → 1.22로 꾸준히 감소했다(감소율 76%). Eval Loss와 비슷한 추세로, 이는 과적합 징후 없이 학습 됨을 확인.


**⚠️ 데이터셋 규모 한계 ⚠️**

> 학습 데이터가 60개(학습 48 / 검증 12)로 적어, 정량 지표(Loss·Perplexity·ROUGE)는 파인튜닝 전후 변화 추이 확인용으로 활용할 것

현재 프로젝트는 실시간 크롤링 기반 RAG 구조라 파인튜닝 된 모델을 직접 연결 시 최신 정보 반영이 어려워 적용 방식 검토 중

[파인튜닝 상세 기록 (HuggingFace)](https://huggingface.co/wooyeolj/gemma-3-4b-airecommender)

---

## AWS 인프라 구축 및 배포

클라우드 비용을 최적화하기 위해, 전체 스택 배포 대신 인프라 검증을 위한 FastAPI 경량화 컨테이너 배포를 진행

### AWS 인프라 구성

| 항목 | 내용 |
|------|------|
| EC2 인스턴스 | Ubuntu 26.04, t3.micro 생성 및 관리 |
| 보안 그룹 | 인바운드 규칙 설정 (SSH 22, HTTP 80, FastAPI 8000) |
| 키 페어 | .pem 파일 생성 및 SSH 접속 |
| Docker | EC2 서버에 Docker 설치 및 컨테이너 배포 |
| 탄력적 IP | 고정 IP 할당 및 배포 검증 후 회수 |

### 배포 및 검증 - API 문서 (Swagger UI)

현재 AWS 리소스는 모두 안전하게 EIP 해지 및 인스턴스 중지됨

<img width="1919" height="1030" alt="DOCS파일" src="https://github.com/user-attachments/assets/add5a2e8-0bcd-4c93-9fdc-5ec6ad6daef5" />


### 전체 스택 배포 계획

로컬 LLM(`gemma3:4b`) 및 원활한 전체 스택 서빙을 위한 요구 사양

| 항목 | 내용 |
|------|------|
| 인스턴스 | t2.medium 이상 (RAM 4GB+) |
| Ollama | gemma3:4b 모델 로컬 실행 |

---

## 향후 개선 방향

| 항목 | 현황 | 비고 |
|------|------|------|
| 벤치마크 점수 표시 | 미구현 | 주요 벤치마크 사이트의 공개 API가 없거나 동적 렌더링 구조로 크롤링이 어려움 |
| 에이전트 프레임워크 자동 탐색 | 15개 수동 선정 | `agent` 키워드 검색 시 AI와 무관한 repo가 다수 포함되어 검증된 15개의 프레임워크 수동 선정. 향후 `topic:llm-agent` 필터 + star 기준으로 자동 탐색 예정 |
| 분류 키워드 우회 방어 | 키워드 + LLM fallback 분류 구조 | "LLM이 뭐야"처럼 의도 외 키워드 히트 발생. 임베딩 거리와 결합한 하이브리드 분류 검토 |
| 대화 히스토리 | 각 질문이 독립적으로 처리됨 | 이전 대화 맥락이 다음 질문에 반영되지 않음. 대화 메모리 저장 검토 |
| HF-OpenRouter 모델 퍼지 매칭 | 소문자 정규화 + 단축명 매칭 | 두 API 간 모델 매칭 실패 시 유료 모델이 무료로 오분류. 정규화 강화 또는 `rapidfuzz` 적용 예정 |
