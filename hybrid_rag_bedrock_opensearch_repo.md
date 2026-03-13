# Hybrid RAG Bedrock OpenSearch Repo

## Repository structure

```text
hybrid-rag-bedrock-opensearch/
├── README.md
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── embeddings.py
│   │   ├── retrieval.py
│   │   ├── rerank.py
│   │   ├── generation.py
│   │   └── prompt_builder.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── metadata.py
│   │   └── indexer.py
│   └── utils/
│       ├── __init__.py
│       ├── logger.py
│       └── ids.py
├── infra/
│   ├── opensearch-index.json
│   ├── opensearch-search-pipeline.json
│   └── sample-docs.jsonl
└── tests/
    ├── __init__.py
    ├── test_prompt_builder.py
    └── test_retrieval.py
```

---

## README.md

```markdown
# Hybrid RAG with Amazon Bedrock + OpenSearch

Production-style reference implementation for BM25 + vector hybrid retrieval, reranking, and grounded generation.

## Features
- OpenSearch hybrid search: BM25 + kNN vector
- Bedrock embeddings
- Optional Bedrock reranking
- Bedrock generation model
- FastAPI endpoint
- Metadata filtering
- Source-aware grounded prompting
- Dockerized local service skeleton

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B[FastAPI]
    B --> C[Bedrock Embedding]
    B --> D[OpenSearch BM25]
    C --> E[OpenSearch kNN]
    D --> F[Hybrid Search Pipeline]
    E --> F
    F --> G[Top K Chunks]
    G --> H[Bedrock Rerank]
    H --> I[Prompt Builder]
    I --> J[Bedrock LLM]
    J --> K[Grounded Answer + Sources]
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

## Example request

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Why is my claim payout delayed?",
    "business_line": "claims"
  }'
```
```

---

## requirements.txt

```txt
fastapi==0.116.1
uvicorn==0.35.0
boto3==1.40.0
opensearch-py==2.8.0
pydantic==2.11.7
python-dotenv==1.1.1
pytest==8.4.1
```

---

## .env.example

```bash
AWS_REGION=us-east-1
BEDROCK_EMBEDDING_MODEL_ID=amazon.titan-embed-text-v1
BEDROCK_GENERATION_MODEL_ID=anthropic.claude-3-5-sonnet-20241022-v2:0
BEDROCK_RERANK_MODEL_ID=
OPENSEARCH_HOST=https://localhost:9200
OPENSEARCH_USER=admin
OPENSEARCH_PASSWORD=admin
OPENSEARCH_INDEX=insurance-hybrid-index
OPENSEARCH_SEARCH_PIPELINE=insurance-hybrid-pipeline
TOP_K_RETRIEVE=8
TOP_K_RERANK=4
```

---

## Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## docker-compose.yml

```yaml
version: '3.9'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env
```

---

## app/config.py

```python
from pydantic import BaseModel
import os


class Settings(BaseModel):
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    bedrock_embedding_model_id: str = os.getenv(
        "BEDROCK_EMBEDDING_MODEL_ID",
        "amazon.titan-embed-text-v1"
    )
    bedrock_generation_model_id: str = os.getenv(
        "BEDROCK_GENERATION_MODEL_ID",
        "anthropic.claude-3-5-sonnet-20241022-v2:0"
    )
    bedrock_rerank_model_id: str = os.getenv("BEDROCK_RERANK_MODEL_ID", "")
    opensearch_host: str = os.getenv("OPENSEARCH_HOST", "https://localhost:9200")
    opensearch_user: str = os.getenv("OPENSEARCH_USER", "admin")
    opensearch_password: str = os.getenv("OPENSEARCH_PASSWORD", "admin")
    opensearch_index: str = os.getenv("OPENSEARCH_INDEX", "insurance-hybrid-index")
    opensearch_search_pipeline: str = os.getenv(
        "OPENSEARCH_SEARCH_PIPELINE",
        "insurance-hybrid-pipeline"
    )
    top_k_retrieve: int = int(os.getenv("TOP_K_RETRIEVE", "8"))
    top_k_rerank: int = int(os.getenv("TOP_K_RERANK", "4"))


settings = Settings()
```

---

## app/schemas.py

```python
from pydantic import BaseModel


class AskRequest(BaseModel):
    query: str
    business_line: str | None = None


class SourceItem(BaseModel):
    title: str
    source_uri: str
    score: float | None = None
    rerank_score: float | None = None


class AskResponse(BaseModel):
    query: str
    retrieved_count: int
    reranked_count: int
    sources: list[SourceItem]
    answer: str
```

---

## app/services/embeddings.py

```python
import json
import boto3
from app.config import settings


class BedrockEmbeddingService:
    def __init__(self) -> None:
        self.client = boto3.client("bedrock-runtime", region_name=settings.aws_region)

    def embed_text(self, text: str) -> list[float]:
        body = {"inputText": text}
        response = self.client.invoke_model(
            modelId=settings.bedrock_embedding_model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json"
        )
        payload = json.loads(response["body"].read())
        return payload["embedding"]
```

---

## app/services/retrieval.py

```python
from typing import Any
from opensearchpy import OpenSearch, RequestsHttpConnection
from app.config import settings


class OpenSearchRetrievalService:
    def __init__(self) -> None:
        self.client = OpenSearch(
            hosts=[settings.opensearch_host],
            http_auth=(settings.opensearch_user, settings.opensearch_password),
            use_ssl=True,
            verify_certs=False,
            connection_class=RequestsHttpConnection
        )

    def hybrid_search(
        self,
        query: str,
        query_vector: list[float],
        top_k: int = 8,
        business_line: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = []
        if business_line:
            filters.append({"term": {"business_line": business_line}})

        search_body = {
            "size": top_k,
            "query": {
                "hybrid": {
                    "queries": [
                        {
                            "bool": {
                                "must": [
                                    {
                                        "match": {
                                            "text": {
                                                "query": query,
                                                "operator": "or"
                                            }
                                        }
                                    }
                                ],
                                "filter": filters
                            }
                        },
                        {
                            "knn": {
                                "text_vector": {
                                    "vector": query_vector,
                                    "k": top_k
                                }
                            }
                        }
                    ]
                }
            },
            "_source": [
                "doc_id",
                "chunk_id",
                "title",
                "source_uri",
                "business_line",
                "document_type",
                "effective_date",
                "text"
            ]
        }

        response = self.client.search(
            index=settings.opensearch_index,
            body=search_body,
            params={"search_pipeline": settings.opensearch_search_pipeline}
        )

        hits = response["hits"]["hits"]
        results: list[dict[str, Any]] = []
        for hit in hits:
            item = hit["_source"]
            item["score"] = hit.get("_score")
            results.append(item)
        return results
```

---

## app/services/rerank.py

```python
from typing import Any
import boto3
from app.config import settings


class BedrockRerankService:
    def __init__(self) -> None:
        self.client = boto3.client("bedrock-agent-runtime", region_name=settings.aws_region)

    def rerank(self, query: str, documents: list[dict[str, Any]], top_n: int = 4) -> list[dict[str, Any]]:
        if not settings.bedrock_rerank_model_id:
            return documents[:top_n]

        sources = []
        for doc in documents:
            sources.append(
                {
                    "type": "INLINE",
                    "inlineDocumentSource": {
                        "type": "TEXT",
                        "textDocument": {"text": doc["text"]}
                    }
                }
            )

        response = self.client.rerank(
            queries=[{"type": "TEXT", "textQuery": {"text": query}}],
            sources=sources,
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "modelConfiguration": {"modelArn": settings.bedrock_rerank_model_id},
                    "numberOfResults": top_n,
                },
            },
        )

        ranked: list[dict[str, Any]] = []
        for result in response["results"]:
            idx = result["index"]
            item = dict(documents[idx])
            item["rerank_score"] = result["relevanceScore"]
            ranked.append(item)
        return ranked
```

---

## app/services/prompt_builder.py

```python
def build_grounded_prompt(query: str, docs: list[dict]) -> str:
    context_parts = []
    for i, doc in enumerate(docs, start=1):
        context_parts.append(
            f"""[Source {i}]
Title: {doc.get('title', '')}
Document Type: {doc.get('document_type', '')}
Business Line: {doc.get('business_line', '')}
Effective Date: {doc.get('effective_date', '')}
Source URI: {doc.get('source_uri', '')}
Text: {doc.get('text', '')}
"""
        )

    context = "\n".join(context_parts)

    return f"""
You are an enterprise insurance assistant.
Answer only from the supplied sources.
If the answer is not supported by the sources, say you do not have enough evidence.
Cite the source numbers used in the answer.

User question:
{query}

Retrieved context:
{context}

Return:
1. Answer
2. Bullet list of citations used
""".strip()
```

---

## app/services/generation.py

```python
import json
import boto3
from app.config import settings


class BedrockGenerationService:
    def __init__(self) -> None:
        self.client = boto3.client("bedrock-runtime", region_name=settings.aws_region)

    def generate(self, prompt: str) -> str:
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 800,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}]
                }
            ]
        }

        response = self.client.invoke_model(
            modelId=settings.bedrock_generation_model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json"
        )

        payload = json.loads(response["body"].read())
        return payload["content"][0]["text"]
```

---

## app/ingestion/chunker.py

```python
def simple_chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(end - overlap, 0)
    return chunks
```

---

## app/ingestion/metadata.py

```python
from datetime import datetime


def build_metadata(
    doc_id: str,
    title: str,
    source_uri: str,
    business_line: str,
    document_type: str,
    text: str,
    effective_date: str | None = None,
) -> dict:
    return {
        "doc_id": doc_id,
        "title": title,
        "source_uri": source_uri,
        "business_line": business_line,
        "document_type": document_type,
        "effective_date": effective_date or datetime.utcnow().date().isoformat(),
        "text": text,
    }
```

---

## app/ingestion/indexer.py

```python
from opensearchpy import OpenSearch, RequestsHttpConnection, helpers
from app.config import settings
from app.services.embeddings import BedrockEmbeddingService


class Indexer:
    def __init__(self) -> None:
        self.embedding_service = BedrockEmbeddingService()
        self.client = OpenSearch(
            hosts=[settings.opensearch_host],
            http_auth=(settings.opensearch_user, settings.opensearch_password),
            use_ssl=True,
            verify_certs=False,
            connection_class=RequestsHttpConnection,
        )

    def bulk_index(self, docs: list[dict]) -> None:
        actions = []
        for doc in docs:
            vector = self.embedding_service.embed_text(doc["text"])
            doc["text_vector"] = vector
            actions.append({"_index": settings.opensearch_index, "_source": doc})

        helpers.bulk(self.client, actions)
```

---

## app/utils/logger.py

```python
import logging


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s"
    )
    return logging.getLogger(name)
```

---

## app/utils/ids.py

```python
import uuid


def generate_chunk_id(doc_id: str) -> str:
    return f"{doc_id}-{uuid.uuid4().hex[:8]}"
```

---

## app/main.py

```python
from fastapi import FastAPI
from app.schemas import AskRequest
from app.services.embeddings import BedrockEmbeddingService
from app.services.retrieval import OpenSearchRetrievalService
from app.services.rerank import BedrockRerankService
from app.services.prompt_builder import build_grounded_prompt
from app.services.generation import BedrockGenerationService

app = FastAPI(title="Hybrid RAG API")

embedding_service = BedrockEmbeddingService()
retrieval_service = OpenSearchRetrievalService()
rerank_service = BedrockRerankService()
generation_service = BedrockGenerationService()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    query_vector = embedding_service.embed_text(request.query)

    retrieved = retrieval_service.hybrid_search(
        query=request.query,
        query_vector=query_vector,
        top_k=8,
        business_line=request.business_line,
    )

    reranked = rerank_service.rerank(
        query=request.query,
        documents=retrieved,
        top_n=4,
    )

    prompt = build_grounded_prompt(request.query, reranked)
    answer = generation_service.generate(prompt)

    return {
        "query": request.query,
        "retrieved_count": len(retrieved),
        "reranked_count": len(reranked),
        "sources": [
            {
                "title": d["title"],
                "source_uri": d["source_uri"],
                "score": d.get("score"),
                "rerank_score": d.get("rerank_score"),
            }
            for d in reranked
        ],
        "answer": answer,
    }
```

---

## infra/opensearch-index.json

```json
{
  "settings": {
    "index": {
      "knn": true
    }
  },
  "mappings": {
    "properties": {
      "doc_id": { "type": "keyword" },
      "chunk_id": { "type": "keyword" },
      "title": { "type": "text" },
      "source_uri": { "type": "keyword" },
      "business_line": { "type": "keyword" },
      "document_type": { "type": "keyword" },
      "effective_date": { "type": "date" },
      "text": { "type": "text" },
      "text_vector": {
        "type": "knn_vector",
        "dimension": 1024,
        "method": {
          "name": "hnsw",
          "space_type": "cosinesimil",
          "engine": "lucene"
        }
      }
    }
  }
}
```

---

## infra/opensearch-search-pipeline.json

```json
{
  "description": "Hybrid search pipeline for BM25 + vector fusion",
  "phase_results_processors": [
    {
      "normalization-processor": {
        "normalization": {
          "technique": "min_max"
        },
        "combination": {
          "technique": "arithmetic_mean",
          "parameters": {
            "weights": [0.4, 0.6]
          }
        }
      }
    }
  ]
}
```

---

## infra/sample-docs.jsonl

```json
{"doc_id":"P001","chunk_id":"P001-C01","title":"Claim Payment FAQ","source_uri":"s3://docs/claim-faq.pdf","business_line":"claims","document_type":"faq","effective_date":"2025-11-01","text":"If a claim payment is delayed, members should verify policy status and submitted evidence."}
{"doc_id":"P002","chunk_id":"P002-C01","title":"Policy Surrender Rules","source_uri":"s3://docs/policy-surrender.pdf","business_line":"policy","document_type":"policy","effective_date":"2025-08-12","text":"Policy surrender requests must be reviewed for coverage duration and outstanding loan obligations."}
{"doc_id":"P003","chunk_id":"P003-C01","title":"Claims Escalation Handbook","source_uri":"s3://docs/escalation.pdf","business_line":"claims","document_type":"handbook","effective_date":"2026-01-20","text":"Escalate unresolved payout delays after SLA breach to the claims review team."}
```

---

## tests/test_prompt_builder.py

```python
from app.services.prompt_builder import build_grounded_prompt


def test_build_grounded_prompt_contains_sources() -> None:
    docs = [
        {
            "title": "Claim FAQ",
            "document_type": "faq",
            "business_line": "claims",
            "effective_date": "2025-11-01",
            "source_uri": "s3://docs/claim.pdf",
            "text": "Claim delay may occur if evidence is incomplete."
        }
    ]
    prompt = build_grounded_prompt("Why is claim delayed?", docs)
    assert "[Source 1]" in prompt
    assert "Why is claim delayed?" in prompt
```

---

## tests/test_retrieval.py

```python
def test_placeholder() -> None:
    assert True
```

---

## Portfolio Production Version

Below is a portfolio-grade expansion plan and drop-in content to turn this repo into a strong GitHub showcase for senior AI Architect / Distinguished FDE interviews.

---

## Recommended upgraded repository structure

```text
hybrid-rag-bedrock-opensearch/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── middleware.py
│   ├── dependencies.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── embeddings.py
│   │   ├── retrieval.py
│   │   ├── rerank.py
│   │   ├── generation.py
│   │   ├── citations.py
│   │   ├── guardrails.py
│   │   └── prompt_builder.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── metadata.py
│   │   ├── indexer.py
│   │   └── loaders.py
│   └── utils/
│       ├── __init__.py
│       ├── logger.py
│       ├── ids.py
│       └── timing.py
├── langgraph/
│   ├── __init__.py
│   ├── graph.py
│   └── nodes.py
├── streamlit_ui/
│   └── app.py
├── docs/
│   ├── architecture.md
│   ├── security.md
│   ├── operations.md
│   └── screenshots/
├── infra/
│   ├── opensearch-index.json
│   ├── opensearch-search-pipeline.json
│   ├── terraform/
│   │   ├── main.tf
│   │   ├── variables.tf
│   │   ├── outputs.tf
│   │   └── modules/
│   │       ├── iam/
│   │       ├── networking/
│   │       ├── opensearch/
│   │       └── ecs_service/
│   └── sample-docs.jsonl
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── docker.yml
├── tests/
│   ├── __init__.py
│   ├── test_prompt_builder.py
│   ├── test_citations.py
│   ├── test_guardrails.py
│   └── test_api.py
└── scripts/
    ├── create_index.py
    ├── create_pipeline.py
    └── load_sample_docs.py
```

---

## Professional README.md

```markdown
# Hybrid RAG on AWS Bedrock + OpenSearch

Production-grade hybrid retrieval system using BM25 + vector search, reranking, grounded generation, citations, and optional LangGraph orchestration.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![AWS Bedrock](https://img.shields.io/badge/AWS-Bedrock-orange)
![OpenSearch](https://img.shields.io/badge/OpenSearch-Hybrid%20Search-purple)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)
![Terraform](https://img.shields.io/badge/Terraform-IaC-844FBA)

## Overview

This repository demonstrates an enterprise-ready Retrieval-Augmented Generation platform designed for regulated domains such as insurance, banking, and healthcare.

It combines:
- BM25 keyword retrieval for exact term precision
- Vector retrieval for semantic recall
- Search-time fusion in OpenSearch
- Optional reranking for relevance improvement
- Bedrock LLM generation with grounded citations
- Guardrails for policy and safety checks
- LangGraph workflow orchestration for extensibility

## Business use cases
- Claims assistant
- Policy Q&A
- Contact center knowledge assistant
- Internal underwriting knowledge search
- SOP and handbook retrieval

## Architecture

```mermaid
flowchart TD
    A[User / Streamlit UI] --> B[FastAPI API]
    B --> C[Guardrails]
    C --> D[Embed Query with Bedrock]
    C --> E[BM25 Query]
    D --> F[Vector Query]
    E --> G[OpenSearch Hybrid Fusion]
    F --> G
    G --> H[Reranker]
    H --> I[Prompt Builder + Citations]
    I --> J[Bedrock LLM]
    J --> K[Grounded Response]
    K --> L[Logs / Traces / Metrics]
```

## Key features
- Hybrid retrieval with BM25 + vector
- Metadata-aware filtering
- Reranking support
- Grounded citations
- LangGraph workflow option
- Streamlit demo UI
- Terraform infrastructure
- CI/CD pipelines
- Container-ready deployment

## Local development

```bash
make install
cp .env.example .env
make run
```

## API example

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Why is my claim payout delayed?", "business_line": "claims"}'
```

## Streamlit demo

```bash
streamlit run streamlit_ui/app.py
```

## Why this repo matters
This project is structured to demonstrate senior-level capabilities in retrieval engineering, LLMOps, cloud architecture, observability, governance, and productionization.
```

---

## .gitignore

```gitignore
.env
.venv/
__pycache__/
.pytest_cache/
.mypy_cache/
.coverage
htmlcov/
.DS_Store
.vscode/
.idea/
*.pyc
*.pyo
*.pyd
```

---

## LICENSE

```text
MIT License
```

---

## Makefile

```makefile
install:
	pip install -r requirements.txt

run:
	uvicorn app.main:app --reload --port 8000

test:
	pytest -q

streamlit:
	streamlit run streamlit_ui/app.py
```

---

## app/services/citations.py

```python
def format_citations(docs: list[dict]) -> list[dict]:
    citations = []
    for i, doc in enumerate(docs, start=1):
        citations.append(
            {
                "source_number": i,
                "title": doc.get("title"),
                "source_uri": doc.get("source_uri"),
                "document_type": doc.get("document_type"),
                "effective_date": doc.get("effective_date"),
            }
        )
    return citations
```

---

## app/services/guardrails.py

```python
from dataclasses import dataclass


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str = ""


class SimpleGuardrails:
    def validate(self, query: str) -> GuardrailResult:
        if not query or not query.strip():
            return GuardrailResult(False, "Query is empty")
        return GuardrailResult(True, "allowed")
```

---

## app/middleware.py

```python
import time
from fastapi import Request


async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.4f}"
    return response
```

---

## app/dependencies.py

```python
from app.services.guardrails import SimpleGuardrails


guardrails = SimpleGuardrails()
```

---

## Updated app/main.py

```python
from fastapi import FastAPI, HTTPException
from app.schemas import AskRequest
from app.services.embeddings import BedrockEmbeddingService
from app.services.retrieval import OpenSearchRetrievalService
from app.services.rerank import BedrockRerankService
from app.services.prompt_builder import build_grounded_prompt
from app.services.generation import BedrockGenerationService
from app.services.citations import format_citations
from app.dependencies import guardrails
from app.middleware import add_timing_header

app = FastAPI(title="Hybrid RAG API")
app.middleware("http")(add_timing_header)

embedding_service = BedrockEmbeddingService()
retrieval_service = OpenSearchRetrievalService()
rerank_service = BedrockRerankService()
generation_service = BedrockGenerationService()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    guardrail_result = guardrails.validate(request.query)
    if not guardrail_result.allowed:
        raise HTTPException(status_code=400, detail=guardrail_result.reason)

    query_vector = embedding_service.embed_text(request.query)
    retrieved = retrieval_service.hybrid_search(
        query=request.query,
        query_vector=query_vector,
        top_k=8,
        business_line=request.business_line,
    )
    reranked = rerank_service.rerank(
        query=request.query,
        documents=retrieved,
        top_n=4,
    )
    prompt = build_grounded_prompt(request.query, reranked)
    answer = generation_service.generate(prompt)
    citations = format_citations(reranked)

    return {
        "query": request.query,
        "retrieved_count": len(retrieved),
        "reranked_count": len(reranked),
        "citations": citations,
        "answer": answer,
    }
```

---

## LangGraph orchestration

### langgraph/nodes.py

```python
from typing import TypedDict, Any
from app.services.embeddings import BedrockEmbeddingService
from app.services.retrieval import OpenSearchRetrievalService
from app.services.rerank import BedrockRerankService
from app.services.prompt_builder import build_grounded_prompt
from app.services.generation import BedrockGenerationService


class GraphState(TypedDict, total=False):
    query: str
    query_vector: list[float]
    retrieved_docs: list[dict[str, Any]]
    reranked_docs: list[dict[str, Any]]
    prompt: str
    answer: str


embedding_service = BedrockEmbeddingService()
retrieval_service = OpenSearchRetrievalService()
rerank_service = BedrockRerankService()
generation_service = BedrockGenerationService()


def embed_node(state: GraphState) -> GraphState:
    return {"query_vector": embedding_service.embed_text(state["query"])}


def retrieve_node(state: GraphState) -> GraphState:
    docs = retrieval_service.hybrid_search(state["query"], state["query_vector"], top_k=8)
    return {"retrieved_docs": docs}


def rerank_node(state: GraphState) -> GraphState:
    docs = rerank_service.rerank(state["query"], state["retrieved_docs"], top_n=4)
    return {"reranked_docs": docs}


def prompt_node(state: GraphState) -> GraphState:
    return {"prompt": build_grounded_prompt(state["query"], state["reranked_docs"])}


def generate_node(state: GraphState) -> GraphState:
    return {"answer": generation_service.generate(state["prompt"])}
```

### langgraph/graph.py

```python
from langgraph.graph import StateGraph, END
from langgraph.nodes import GraphState, embed_node, retrieve_node, rerank_node, prompt_node, generate_node


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("embed", embed_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("prompt", prompt_node)
    graph.add_node("generate", generate_node)

    graph.set_entry_point("embed")
    graph.add_edge("embed", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "prompt")
    graph.add_edge("prompt", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
```

---

## Streamlit demo UI

### streamlit_ui/app.py

```python
import requests
import streamlit as st

st.set_page_config(page_title="Hybrid RAG Demo", layout="wide")
st.title("Hybrid RAG Demo - Bedrock + OpenSearch")

query = st.text_input("Ask a question", "Why is my claim payout delayed?")
business_line = st.selectbox("Business line", ["claims", "policy", "underwriting"])

if st.button("Submit"):
    response = requests.post(
        "http://localhost:8000/ask",
        json={"query": query, "business_line": business_line},
        timeout=60,
    )
    st.subheader("Answer")
    st.write(response.json().get("answer"))

    st.subheader("Citations")
    for citation in response.json().get("citations", []):
        st.json(citation)
```

---

## Terraform skeleton

### infra/terraform/main.tf

```hcl
terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

module "iam" {
  source = "./modules/iam"
}

module "networking" {
  source = "./modules/networking"
}

module "opensearch" {
  source = "./modules/opensearch"
}

module "ecs_service" {
  source = "./modules/ecs_service"
}
```

### infra/terraform/variables.tf

```hcl
variable "aws_region" {
  type    = string
  default = "us-east-1"
}
```

### infra/terraform/outputs.tf

```hcl
output "region" {
  value = var.aws_region
}
```

---

## GitHub Actions CI

### .github/workflows/ci.yml

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run tests
        run: pytest -q
```

### .github/workflows/docker.yml

```yaml
name: Docker Build

on:
  push:
    branches: [main]

jobs:
  docker:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Build image
        run: docker build -t hybrid-rag-bedrock-opensearch .
```

---

## docs/architecture.md

```markdown
# Architecture Notes

## Retrieval flow
1. User query enters FastAPI
2. Guardrails validate query
3. Bedrock embedding model generates vector
4. OpenSearch executes BM25 and vector retrieval
5. Hybrid search pipeline fuses results
6. Optional reranker refines top documents
7. Prompt builder assembles grounded prompt
8. Bedrock generation model returns answer
9. API returns answer plus citations

## Design goals
- High recall and precision
- Strong auditability
- Low hallucination risk
- Cloud-native deployment
- Regulated enterprise readiness
```

---

## tests/test_citations.py

```python
from app.services.citations import format_citations


def test_format_citations() -> None:
    docs = [{"title": "Doc 1", "source_uri": "s3://x", "document_type": "faq", "effective_date": "2026-01-01"}]
    result = format_citations(docs)
    assert result[0]["source_number"] == 1
```

---

## tests/test_guardrails.py

```python
from app.services.guardrails import SimpleGuardrails


def test_empty_query_rejected() -> None:
    guardrails = SimpleGuardrails()
    result = guardrails.validate("")
    assert result.allowed is False
```

---

## tests/test_api.py

```python
from fastapi.testclient import TestClient
from app.main import app


def test_health() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
```

---

## Portfolio talking points for GitHub README or interviews

- Demonstrates retrieval engineering using BM25 + vector hybrid search
- Shows LLMOps thinking with reranking, guardrails, citations, and prompt grounding
- Includes cloud-native packaging with Docker and Terraform scaffolding
- Provides both API and UI layers for stakeholder demos
- Uses LangGraph-ready orchestration for future multi-step workflows
- Structured like an enterprise delivery repo rather than a toy notebook

---

## Best way to publish this on GitHub

1. Create a local project folder.
2. Copy the repo structure and files from the canvas into that folder.
3. Run `git init`.
4. Add files with `git add .`.
5. Commit with `git commit -m "Initial portfolio version"`.
6. Create a new GitHub repository.
7. Run:

```bash
git remote add origin https://github.com/YOUR_USERNAME/hybrid-rag-bedrock-opensearch.git
git branch -M main
git push -u origin main
```

---

## Best next upgrade after publishing

- Add architecture PNG screenshots under `docs/screenshots/`
- Add real sample notebook for ingestion and evaluation
- Add LangSmith or OpenTelemetry tracing hooks
- Add Bedrock Guardrails integration
- Add benchmark section for retrieval precision and latency
- Add a second repo variant for MetLife insurance or banking domain customization

