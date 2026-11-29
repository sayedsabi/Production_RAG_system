# Production-Grade RAG System

A Retrieval-Augmented Generation (RAG) system built with Python, Sentence Transformers, ChromaDB, BM25, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, Ollama and FastAPI.

The project demonstrates how to build a document question-answering pipeline with persistent vector storage, hybrid retrieval, incremental ingestion, evaluation and API integration.

## 1. Project Overview

This system allows users to ingest documents and ask natural-language questions about their contents.

It combines semantic vector search and keyword-based retrieval to identify relevant document chunks. The retrieved candidates are combined using Reciprocal Rank Fusion and refined using a Cross-Encoder before being passed to a local LLM for answer generation.

## 2. Architecture

```text
                 DOCUMENTS
                     |
                     v
              Document Loader
                     |
                     v
                  Chunking
                     |
                     v
                  Embeddings
                     |
                     v
                 ChromaDB
                     |
          +----------+----------+
          |                     |
          v                     v
     Vector Search          BM25 Search
          |                     |
          +----------+----------+
                     |
                     v
             Reciprocal Rank
                  Fusion
                     |
                     v
             Cross-Encoder
                Reranking
                     |
                     v
              Context Builder
                     |
                     v
               Prompt Builder
                     |
                     v
                Ollama LLM
                     |
                     v
             Answer + Sources
```

## 3. Key Features

### Document Processing
- Supports PDF, TXT and Markdown documents.
- Document chunking with configurable chunk size and overlap.
- SHA-256 file fingerprinting.
- Incremental ingestion of new and modified documents.
- Detection and removal of deleted documents.

### Embeddings and Vector Storage
- Sentence Transformers using `all-MiniLM-L6-v2`.
- 384-dimensional embeddings.
- Persistent ChromaDB storage.
- Cosine-distance-based vector retrieval.
- Metadata-based filtering support.

### Hybrid Retrieval
- Semantic retrieval using vector embeddings.
- Keyword retrieval using BM25.
- Reciprocal Rank Fusion to combine rankings.
- Cross-Encoder reranking using `cross-encoder/ms-marco-MiniLM-L-6-v2`.

### Generation
- Local LLM integration through Ollama.
- Qwen3 4B model.
- Context construction from retrieved chunks.
- Source metadata returned with generated answers.

### Evaluation
- Retrieval evaluation using Precision@K, Recall@K and MRR.
- Fact coverage baseline.
- Source precision and recall.
- Abstention accuracy baseline.
- Answerable, unanswerable and partially answerable evaluation cases.

### API
- FastAPI backend.
- Document ingestion endpoint.
- Question-answering endpoint.
- Health-check endpoint.
- Request validation and error handling.

### Containerization
- Dockerfile.
- Docker Compose configuration.
- Persistent ChromaDB volume.
- Configurable Ollama connection.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| LLM Runtime | Ollama |
| Language Model | Qwen3 4B |
| Backend | FastAPI |
| Testing | Pytest |
| Containerization | Docker |

## 5. Project Structure

```text
02-production-rag-system/
│
├── data/
│   ├── raw/
│   ├── evaluation/
│   └── chroma_db/
│
├── src/
│   ├── api/
│   ├── ingestion/
│   ├── chunking/
│   ├── embeddings/
│   ├── retrieval/
│   ├── generation/
│   ├── evaluation/
│   └── vector_store/
│
├── tests/
│   └── test_api.py
│
├── experiment_bm25.py
├── experiment_chroma.py
├── experiment_chroma_pipeline.py
├── experiment_change_detection.py
├── experiment_fingerprint.py
├── experiment_hybrid.py
├── experiment_incremental_ingestion.py
├── experiment_llm.py
├── experiment_manifest.py
├── experiment_rag_evaluation.py
├── experiment_rag_generation.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 6. Local Setup

### Prerequisites

- Python 3.11 or compatible version.
- Git.
- Ollama.
- Docker Desktop (for containerized execution).

### Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd 02-production-rag-system
```

### Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
pip install -r requirements.txt
```

### Download and run the LLM

Install Ollama and download the model:

```powershell
ollama pull qwen3:4b
```

Make sure the Ollama service is running.

### Start the API

```powershell
uvicorn src.api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

## 7. API Endpoints

### Health Check

`GET /health`

Checks API availability and reports the ChromaDB collection count.

### Document Ingestion

`POST /ingest`

Triggers incremental document ingestion.

The ingestion process detects new, modified and deleted documents and updates persistent vector storage.

### Question Answering

`POST /query`

Example request:

```json
{
  "question": "What happens when an access token expires?",
  "top_k": 3
}
```

The API returns:

- Original question.
- Generated answer.
- Supporting source metadata.
- Number of retrieved chunks.

## 8. Running Tests

Run the API test suite:

```powershell
pytest tests/test_api.py -v
```

The tests cover:
- Health endpoint.
- Query endpoint.
- Empty-question validation.
- Invalid top-k validation.
- Document ingestion endpoint.

External model and database operations are mocked in the API tests where appropriate.

## 9. Docker Execution

Build the application:

```powershell
docker compose build
```

Start the container:

```powershell
docker compose up
```

Access the API:

http://localhost:8000/docs

Ollama runs separately on the host machine. Docker Compose configures the API to reach it through `host.docker.internal`.

Stop the application:

```powershell
docker compose down
```

## 10. Engineering Challenges and Learnings

During development, the following engineering concepts and problems were explored:

- Choosing chunk sizes and overlap to preserve useful context.
- Understanding cosine similarity and vector ranking.
- Combining semantic and lexical retrieval.
- Understanding why RRF uses rank positions rather than raw scores.
- Understanding Cross-Encoder reranking and its limitations.
- Avoiding duplicate document chunks during incremental ingestion.
- Detecting modified and deleted documents using SHA-256 fingerprints.
- Maintaining persistent vector storage.
- Handling local LLM latency and generation-quality limitations.
- Separating API request validation from application logic.
- Testing API behaviour using mocks.
- Packaging applications with Docker.

## 11. Known Limitations

- Chunking currently uses character-based splitting rather than semantic or token-aware splitting.
- The evaluation dataset is small and should be expanded for meaningful performance conclusions.
- Lexical evaluation metrics do not fully measure semantic correctness or faithfulness.
- Local Qwen3 generation can be slow and may produce verbose reasoning-style responses.
- Retrieval quality depends on the quality of source documents and candidate selection.
- The current application is a learning and engineering project, not a fully hardened production deployment.

## 12. Future Improvements

Potential future enhancements include:

- Semantic and token-aware chunking.
- Larger and more diverse evaluation datasets.
- Semantic faithfulness evaluation.
- Improved answer generation and citation validation.
- Streaming responses.
- Authentication and authorization.
- Cloud deployment and monitoring.

---

**Project:** Production-Grade RAG System  
**Focus:** Retrieval-Augmented Generation, ML Engineering, Backend Development and Production Reliability.
