
import json

from pathlib import Path

from src.generation.llm_client import OllamaClient
from src.generation.rag_chain import RAGChain

from src.evaluation.rag_metrics import (
    calculate_fact_coverage,
    calculate_source_precision,
    calculate_source_recall,
    calculate_abstention_accuracy
)


# Load evaluation dataset
dataset_path = Path("data/evaluation/rag_evaluation_dataset.json")

with open(dataset_path, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)


# Initialize RAG pipeline
llm = OllamaClient()
rag = RAGChain(llm)


# Sample retrieved chunks
# We will integrate actual retrieval in a later step.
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


all_results = []


# Evaluate each question
for test_case in evaluation_data:

    question = test_case["question"]

    print("\n" + "=" * 60)
    print(f"TEST CASE: {test_case['id']}")
    print(f"QUESTION: {question}")

    # Generate answer
    result = rag.generate_answer(question, chunks)

    answer = result["answer"]

    predicted_sources = [
        source["source"]
        for source in result["sources"]
    ]

    expected_sources = test_case["expected_sources"]
    expected_facts = test_case["expected_facts"]

    # Calculate metrics
    fact_coverage = calculate_fact_coverage(
        answer,
        expected_facts
    )

    source_precision = calculate_source_precision(
        predicted_sources,
        expected_sources
    )

    source_recall = calculate_source_recall(
        predicted_sources,
        expected_sources
    )

    abstention_accuracy = calculate_abstention_accuracy(
        answer,
        test_case["answerability"]
    )

    # Display results
    print("\nGENERATED ANSWER:")
    print(answer)

    print("\nMETRICS:")
    print(f"Fact Coverage:       {fact_coverage:.2f}")
    print(f"Source Precision:    {source_precision:.2f}")
    print(f"Source Recall:       {source_recall:.2f}")
    print(f"Abstention Accuracy: {abstention_accuracy:.2f}")

    all_results.append({
        "id": test_case["id"],
        "fact_coverage": fact_coverage,
        "source_precision": source_precision,
        "source_recall": source_recall,
        "abstention_accuracy": abstention_accuracy
    })


# Calculate average metrics
print("\n" + "=" * 60)
print("FINAL EVALUATION SUMMARY")

metric_names = [
    "fact_coverage",
    "source_precision",
    "source_recall",
    "abstention_accuracy"
]

for metric in metric_names:

    valid_scores = [
        result[metric]
        for result in all_results
        if result[metric] is not None
    ]

    if valid_scores:
        average = sum(valid_scores) / len(valid_scores)
        print(f"{metric}: {average:.2f}")
    else:
        print(f"{metric}: N/A")