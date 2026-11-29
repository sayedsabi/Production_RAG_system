
from pathlib import Path

from src.ingestion.change_detector import (
    detect_changes,
    detect_deleted_documents
)
from src.ingestion.manifest import Manifest
from src.ingestion.loader import load_document
from src.chunking.chunk_documents import chunk_document
from src.embeddings.embedder import Embedder
from src.vector_store.chroma_store import ChromaVectorStore


def run_incremental_ingestion():

    manifest = Manifest()
    previous_manifest = manifest.load()

    file_paths = sorted(
        path for path in Path("data/raw").iterdir()
        if path.is_file()
    )

    changes = detect_changes(file_paths, previous_manifest)

    deleted_files = detect_deleted_documents(
        previous_manifest,
        file_paths
    )

    print("Deleted:", len(deleted_files))
    print("New:", len(changes["new"]))
    print("Modified:", len(changes["modified"]))
    print("Unchanged:", len(changes["unchanged"]))

    files_to_process = changes["new"] + changes["modified"]

    updated_manifest = previous_manifest.copy()

    # Initialize vector store if there are changes
    if deleted_files or files_to_process:

        vector_store = ChromaVectorStore(
            collection_name="rag_chunks"
        )

    else:
        print("No ingestion changes detected.")
        return

    # Process deleted documents first
    for deleted_path in deleted_files:

        document_id = Path(deleted_path).stem

        print(f"Deleting document: {document_id}")

        vector_store.delete_document(document_id)

        updated_manifest.pop(deleted_path, None)

    # Process new and modified documents
    if files_to_process:

        embedder = Embedder()

        for item in files_to_process:

            file_path = Path(item["path"])

            print(f"\nProcessing: {file_path}")

            document = load_document(file_path)

            chunks = chunk_document(document)

            embedded_chunks = embedder.embed_chunks(chunks)

            vector_store.replace_document_chunks(
                document["document_id"],
                embedded_chunks
            )

            updated_manifest[item["path"]] = item["hash"]

    # Save manifest after processing
    manifest.save(updated_manifest)

    print("\nIncremental ingestion completed!")


if __name__ == "__main__":
    run_incremental_ingestion()
