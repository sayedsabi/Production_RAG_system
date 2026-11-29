from src.generation.context_builder import build_context
from src.generation.prompt_template import build_prompt


class RAGChain:

    def __init__(self, llm_client):
        self.llm_client = llm_client

    def generate_answer(self, question, chunks):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        if not chunks:
            return {
                "answer": "I don't have enough information in the provided documents to answer this question.",
                "sources": []
            }

        # 1. Build context
        context = build_context(chunks)

        # 2. Construct prompt
        prompt = build_prompt(context, question)

        # 3. Generate answer
        answer = self.llm_client.generate(prompt)

        # 4. Collect source references
        sources = []

        for chunk in chunks:
            source = {
                "source": chunk.get("source", "Unknown"),
                "chunk_id": chunk.get("chunk_id", "Unknown")
            }

            if source not in sources:
                sources.append(source)

        return {
            "answer": answer,
            "sources": sources
        }