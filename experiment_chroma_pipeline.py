
from pathlib import Path

from src.ingestion.loader import load_directory
from src.chunking.chunk_documents import chunk_document
from src.embeddings.embedder import Embedder
from src.vector_store.chroma_store import ChromaVectorStore


# 1. Load documents
result = load_directory(Path("data/raw"))
documents = result["documents"]

# 2. Chunk documents
all_chunks = []

for document in documents:
    chunks = chunk_document(
        document,
        chunk_size=500,
        overlap=50
    )
    all_chunks.extend(chunks)

# 3. Generate embeddings
embedder = Embedder()
embedded_chunks = embedder.embed_chunks(all_chunks)

# 4. Connect to ChromaDB
vector_store = ChromaVectorStore(
    collection_name="rag_chunks"
)

# 5. Store embedded chunks
vector_store.add_chunks(embedded_chunks)

print("Documents loaded:", len(documents))
print("Chunks generated:", len(all_chunks))
print("Records in ChromaDB:", vector_store.collection.count())


# 6. Convert query into embedding
query = "What happens when an access token expires?"
query_embedding = embedder.embed_query(query)

# 7. Search ChromaDB
results = vector_store.search(
    query_embedding=query_embedding,
    top_k=3,
    where={"document_id": "api_security"}
)

# 8. Display retrieved chunks
for rank, (chunk_id, document, metadata, distance) in enumerate(
    zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ),
    start=1
):
    print(f"\nRank: {rank}")
    print("Chunk ID:", chunk_id)
    print("Source:", metadata["source"])
    print("Cosine distance:", round(distance, 4))
    print("Text:", document[:200])
for chunk_id, document, metadata, distance in zip(
    results["ids"][0],
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):
   print(f"\nChunk ID: {chunk_id}")
   print(f"Source: {metadata['source']}")
   print(f"Distance: {distance:.4f}")
   print(f"Text: {document[:200]}")
