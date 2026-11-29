from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, chunks, top_k=3):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if not chunks:
            return []

        pairs = [
            (query, chunk["text"])
            for chunk in chunks
        ]

        scores = self.model.predict(pairs)

        ranked_results = []

        for chunk, score in zip(chunks, scores):

            result = chunk.copy()
            result["reranker_score"] = float(score)

            ranked_results.append(result)

        ranked_results.sort(
            key=lambda x: x["reranker_score"],
            reverse=True
        )

        return ranked_results[:top_k]