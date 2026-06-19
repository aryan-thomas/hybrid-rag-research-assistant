from sentence_transformers import CrossEncoder

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
def rerank(
        query,
        candidate_indices,
        chunks,
        top_k=5):

    pairs = []

    for idx in candidate_indices:

        pairs.append(
            [
                query,
                chunks[idx]["chunk_text"]
            ]
        )

    scores = model.predict(
        pairs
    )

    ranked = sorted(
        zip(candidate_indices, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked[:top_k]