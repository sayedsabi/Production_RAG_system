from src.generation.llm_client import OllamaClient


llm = OllamaClient()

prompt = """
You are a helpful technical assistant.

Explain Retrieval-Augmented Generation
in three simple sentences.
"""

answer = llm.generate(prompt)

print("\nLLM RESPONSE:")
print(answer)