
import chromadb


class ChromaVectorStore:

    def __init__(
        self,
        persist_directory="./data/chroma_db",
        collection_name="rag_documents"
    ):
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, embedded_chunks):
        if not embedded_chunks:
            return

        ids = [
            chunk["chunk_id"]
            for chunk in embedded_chunks
        ]

        documents = [
            chunk["text"]
            for chunk in embedded_chunks
        ]

        embeddings = [
            chunk["embedding"]
            for chunk in embedded_chunks
        ]

        metadatas = [
            {
                "document_id": chunk["document_id"],
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"]
            }
            for chunk in embedded_chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def search(self, query_embedding, top_k=3, where=None):

     if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

     count = self.collection.count()

     if count == 0:
        return {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

     query_args = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, count)
     }

     if where is not None:
        query_args["where"] = where

     results = self.collection.query(**query_args)

     return results

        
    def delete_document(self, document_id):

     self.collection.delete(
        where={"document_id": document_id})
     
    def replace_document_chunks(self, document_id, embedded_chunks):

     existing = self.collection.get(
        where={"document_id": document_id}
     )

     existing_ids = set(existing["ids"])

     new_ids = {
        chunk["chunk_id"]
        for chunk in embedded_chunks
     }

     # First, insert or update the new chunks
     self.add_chunks(embedded_chunks)

     # Then remove chunks that no longer exist
     stale_ids = existing_ids - new_ids

     if stale_ids:
        self.collection.delete(ids=list(stale_ids))

     print(f"Updated document: {document_id}")
     print(f"New chunks: {len(new_ids)}")
     print(f"Removed stale chunks: {len(stale_ids)}") 
    

    
