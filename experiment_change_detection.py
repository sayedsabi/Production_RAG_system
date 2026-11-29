from pathlib import Path

from src.ingestion.change_detector import detect_changes


file_paths = list(Path("data/raw").glob("*"))

previous_manifest = {
    "data/raw/api_security.md": "old_hash_123",
    "data/raw/database.md": "old_hash_456",
    "data/raw/python.md": "old_hash_789"
}

changes = detect_changes(file_paths, previous_manifest)

print("NEW DOCUMENTS:")
for item in changes["new"]:
    print(item["path"])

print("\nMODIFIED DOCUMENTS:")
for item in changes["modified"]:
    print(item["path"])

print("\nUNCHANGED DOCUMENTS:")
for item in changes["unchanged"]:
    print(item["path"])