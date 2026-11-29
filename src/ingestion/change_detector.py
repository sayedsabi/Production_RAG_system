from pathlib import Path

from src.ingestion.fingerprint import calculate_file_hash


def detect_changes(file_paths, previous_manifest):

    new_files = []
    modified_files = []
    unchanged_files = []

    for file_path in file_paths:

        file_hash = calculate_file_hash(file_path)
        file_key = Path(file_path).as_posix()

        if file_key not in previous_manifest:
            new_files.append({
                "path": file_key,
                "hash": file_hash
            })

        elif previous_manifest[file_key] != file_hash:
            modified_files.append({
                "path": file_key,
                "hash": file_hash
            })

        else:
            unchanged_files.append({
                "path": file_key,
                "hash": file_hash
            })

    return {
        "new": new_files,
        "modified": modified_files,
        "unchanged": unchanged_files
    }
def detect_deleted_documents(previous_manifest, current_file_paths):

    current_files = {
        Path(file_path).as_posix()
        for file_path in current_file_paths
    }

    deleted_files = []

    for previous_path in previous_manifest:
        if previous_path not in current_files:
            deleted_files.append(previous_path)

    return deleted_files