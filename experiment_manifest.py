from pathlib import Path

from src.ingestion.fingerprint import calculate_file_hash
from src.ingestion.manifest import Manifest


manifest = Manifest()

# Load previously saved fingerprints
previous_manifest = manifest.load()

# Scan current documents
file_paths = list(Path("data/raw").glob("*"))

# Calculate current fingerprints
current_manifest = {}

for file_path in file_paths:
    file_key = file_path.as_posix()
    current_manifest[file_key] = calculate_file_hash(file_path)

# Save current fingerprints
manifest.save(current_manifest)

print("Previous manifest:", previous_manifest)
print("\nCurrent manifest:", current_manifest)
print("\nManifest saved successfully!")