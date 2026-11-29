
import os
import requests


class OllamaClient:

    def __init__(
        self,
        model="qwen3:4b",
        base_url=None
    ):
        self.model = model

        self.base_url = (
            base_url
            or os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434"
            )
        )

    def generate(self, prompt):

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer concisely using only the supplied context."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 256,
                "num_ctx": 2048
            }
        }

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=(10, 180)
            )

            response.raise_for_status()

            result = response.json()

            return result["message"]["content"].strip()

        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "Could not connect to Ollama. "
                "Make sure Ollama is running."
            )

        except requests.exceptions.Timeout:
            raise RuntimeError("Ollama request timed out.")

        except requests.exceptions.HTTPError as error:
            raise RuntimeError(f"Ollama API error: {error}")
