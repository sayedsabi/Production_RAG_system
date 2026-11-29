from src.generation.llm_client import OllamaClient
from src.generation.rag_chain import RAGChain


# Initialize LLM
llm = OllamaClient()

# Initialize RAG chain
rag = RAGChain(llm)


# Sample retrieved chunks
chunks = [
    {
        "chunk_id": "api_security_0",
        "source": "data/raw/api_security.md",
        "text": """
        Access tokens expire after 15 minutes.
        Refresh tokens can be used to obtain
        new access tokens.
        """
    }
]


# Ask a question
question = "What happens when an access token expires?"

result = rag.generate_answer(question, chunks)


print("\nQUESTION:")
print(question)

print("\nGENERATED ANSWER:")
print(result["answer"])

print("\nSOURCES:")
for source in result["sources"]:
    print(source)