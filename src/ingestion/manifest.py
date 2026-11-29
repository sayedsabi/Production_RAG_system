import json
from pathlib import Path


class Manifest:
    def __init__(self, manifest_path="data/manifest.json"):
        self.manifest_path = Path(manifest_path)

    def load(self):
        if not self.manifest_path.exists():
            return {}

        with open(self.manifest_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def save(self, manifest_data):
        self.manifest_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(self.manifest_path, "w", encoding="utf-8") as file:
            json.dump(manifest_data, file, indent=4)