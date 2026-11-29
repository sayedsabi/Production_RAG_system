from pathlib import Path

from src.ingestion.loader import load_directory
from src.chunking.chunk_documents import chunk_document
from src.embeddings.embedder import Embedder

from src.retrieval.retriever import retrieve
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker


# 1. Load and chunk documents
loaded = load_directory(Path("data/raw"))

chunks = []

for document in loaded["documents"]:
    chunks.extend(chunk_document(document))


# 2. Generate embeddings
embedder = Embedder()
embedded_chunks = embedder.embed_chunks(chunks)


# 3. Initialize BM25
bm25 = BM25Retriever(chunks)


# 4. Search using both methods
query = "What happens when an access token expires?"

vector_results = retrieve(
    query,
    embedded_chunks,
    embedder,
    top_k=3
)

bm25_results = bm25.search(
    query,
    top_k=3
)


# 5. Fuse rankings
hybrid_results = reciprocal_rank_fusion(
    [vector_results, bm25_results],
    top_k=3
)

# 7. Initialize reranker
reranker = CrossEncoderReranker()

# 8. Rerank hybrid candidates
reranked_results = reranker.rerank(
    query=query,
    chunks=hybrid_results,
    top_k=3
)

# 9. Display reranked results
print("\nRERANKED RESULTS:")

for result in reranked_results:
    print(
        result["chunk_id"],
        "Reranker Score:",
        round(result["reranker_score"], 4)
    )


# 6. Display results
print("\nVECTOR SEARCH:")
for result in vector_results:
    print(result["chunk_id"])

print("\nBM25 SEARCH:")
for result in bm25_results:
    print(result["chunk_id"])

print("\nHYBRID SEARCH:")
for result in hybrid_results:
    print(
        result["chunk_id"],
        "RRF Score:",
        round(result["rrf_score"], 5)
    )