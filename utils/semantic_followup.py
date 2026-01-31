from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


def is_semantic_followup(
    current_query: str,
    previous_query: str,
    embedding_model,
    similarity_threshold: float = 0.4,
    max_words: int = 6
) -> bool:
    """
    Detect whether current query is a semantic follow-up
    """

    if not previous_query:
        return False

    # Short queries are more likely to be follow-ups
    if len(current_query.split()) > max_words:
        return False

    # Generate embeddings
    curr_emb = embedding_model.embed_query(current_query)
    prev_emb = embedding_model.embed_query(previous_query)

    # Cosine similarity
    similarity = cosine_similarity(
        [curr_emb],
        [prev_emb]
    )[0][0]

    return similarity < similarity_threshold