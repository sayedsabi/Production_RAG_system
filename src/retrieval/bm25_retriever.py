from rank_bm25 import BM25Okapi
import re


class BM25Retriever:

    def __init__(self, chunks):

        self.chunks = chunks

        self.tokenized_documents = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_documents)

    def tokenize(self, text):

        return re.findall(r"\b\w+\b", text.lower())

    def search(self, query, top_k=3):

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if not self.chunks:
            return []

        tokenized_query = self.tokenize(query)

        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = scores.argsort()[::-1][:top_k]

        results = []

        for index in ranked_indices:

            result = self.chunks[index].copy()
            result["bm25_score"] = float(scores[index])

            results.append(result)

        return results