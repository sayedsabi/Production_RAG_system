from pathlib import Path

from src.ingestion.fingerprint import calculate_file_hash


file_path = Path("data/raw/api_security.md")

fingerprint = calculate_file_hash(file_path)

print("File:", file_path)
print("SHA-256:", fingerprint)