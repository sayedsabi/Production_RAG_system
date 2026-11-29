
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.ingestion.incremental_ingestion import run_incremental_ingestion
from src.embeddings.embedder import Embedder
from src.vector_store.chroma_store import ChromaVectorStore

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker

from src.generation.llm_client import OllamaClient
from src.generation.rag_chain import RAGChain


app = FastAPI(
    title="Production RAG API",
    description="API for document ingestion and question answering",
    version="1.0.0"
)


# Request schemas

class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class IngestionResponse(BaseModel):
    message: str


# Initialize shared components

embedder = Embedder()

vector_store = ChromaVectorStore(
    collection_name="rag_chunks"
)

reranker = CrossEncoderReranker()

llm = OllamaClient()

rag_chain = RAGChain(llm)

bm25 = None


def load_bm25_index():

    global bm25

    stored_data = vector_store.collection.get(
        include=["documents", "metadatas"]
    )

    chunks = []

    for chunk_id, document, metadata in zip(
        stored_data["ids"],
        stored_data["documents"],
        stored_data["metadatas"]
    ):

        chunks.append({
            "chunk_id": chunk_id,
            "document_id": metadata["document_id"],
            "source": metadata["source"],
            "chunk_index": metadata["chunk_index"],
            "text": document
        })

    bm25 = BM25Retriever(chunks) if chunks else None


@app.on_event("startup")
def startup_event():

    load_bm25_index()


# Endpoint 1: Document ingestion

@app.post("/ingest", response_model=IngestionResponse)
def ingest_documents():

    try:

        run_incremental_ingestion()

        load_bm25_index()

        return {
            "message": "Document ingestion completed and BM25 index refreshed."
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Ingestion failed: {str(error)}"
        )


# Endpoint 2: Question answering

@app.post("/query")
def query_documents(request: QueryRequest):

    if bm25 is None:

        raise HTTPException(
            status_code=404,
            detail="No documents are available. Ingest documents first."
        )

    try:

        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty."
            )

        # 1. Generate query embedding

        query_embedding = embedder.embed_query(question)

        # 2. Vector search using persistent ChromaDB

        vector_data = vector_store.search(
            query_embedding=query_embedding,
            top_k=request.top_k
        )

        vector_results = []

        for chunk_id, document, metadata, distance in zip(
            vector_data["ids"][0],
            vector_data["documents"][0],
            vector_data["metadatas"][0],
            vector_data["distances"][0]
        ):

            vector_results.append({
                "chunk_id": chunk_id,
                "document_id": metadata["document_id"],
                "source": metadata["source"],
                "chunk_index": metadata["chunk_index"],
                "text": document,
                "score": 1 - distance
            })

        # 3. BM25 search

        bm25_results = bm25.search(
            question,
            top_k=request.top_k
        )

        # 4. Hybrid retrieval using RRF

        hybrid_results = reciprocal_rank_fusion(
            [vector_results, bm25_results],
            top_k=request.top_k
        )

        # 5. Cross-encoder reranking

        reranked_results = reranker.rerank(
            query=question,
            chunks=hybrid_results,
            top_k=request.top_k
        )

        # 6. Generate answer

        result = rag_chain.generate_answer(
            question,
            reranked_results
        )

        return {
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_chunks": len(reranked_results)
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Query failed: {str(error)}"
        )


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "collection_count": vector_store.collection.count()
    }
