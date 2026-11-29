
import chromadb

# 1. Create a persistent ChromaDB client
client = chromadb.PersistentClient(
    path="./data/chroma_db"
)

# 2. Create or retrieve a collection
collection = client.get_or_create_collection(
    name="rag_documents"
)

# 3. Insert sample records
collection.upsert(
    ids=["test_001", "test_002"],
    embeddings=[
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ],
    documents=[
        "Machine learning models learn patterns from data.",
        "Python dictionaries store key-value pairs."
    ],
    metadatas=[
        {"source": "ml.txt", "category": "machine_learning"},
        {"source": "python.txt", "category": "programming"}
    ]
)

# 4. Inspect collection
print("Total records:", collection.count())

# 5. Retrieve a record
results = collection.get(
    ids=["test_001"],
    include=["documents", "metadatas"]
)

print("\nRetrieved record:")
print(results)
