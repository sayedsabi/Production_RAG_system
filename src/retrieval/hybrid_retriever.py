def reciprocal_rank_fusion(
    result_lists,
    top_k=3,
    k=60
):
    scores = {}
    chunk_lookup = {}

    for results in result_lists:

        for rank, chunk in enumerate(results, start=1):

            chunk_id = chunk["chunk_id"]

            rrf_score = 1 / (k + rank)

            scores[chunk_id] = (
                scores.get(chunk_id, 0) + rrf_score
            )

            chunk_lookup[chunk_id] = chunk

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    fused_results = []

    for chunk_id in ranked_ids[:top_k]:

        result = chunk_lookup[chunk_id].copy()
        result["rrf_score"] = scores[chunk_id]

        fused_results.append(result)

    return fused_results