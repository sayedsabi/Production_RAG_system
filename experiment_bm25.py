from pathlib import Path

from src.ingestion.loader import load_directory
from src.chunking.chunk_documents import chunk_document
from src.retrieval.bm25_retriever import BM25Retriever


loaded = load_directory(Path("data/raw"))

chunks = []

for document in loaded["documents"]:
    chunks.extend(chunk_document(document))

retriever = BM25Retriever(chunks)

queries = [
    "access tokens expire",
    "convolutional neural networks",
    "connection pooling"
]

for query in queries:

    print(f"\nQUERY: {query}")

    results = retriever.search(query, top_k=3)

    for result in results:

        print(
            f"Chunk: {result['chunk_id']} | "
            f"BM25 Score: {result['bm25_score']:.4f}"
        )