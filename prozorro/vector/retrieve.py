from prozorro.config import RELEVANCE_THRESHOLD
from prozorro.vector.embedder import Embedder


def retrieve(collection, embedder: Embedder, query: str, top_k: int) -> list[dict]:
    query_vec = embedder.embed_query(query)
    results = collection.query(query_embeddings=[query_vec], n_results=top_k)

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0], strict=True
    ):
        hits.append({"text": doc, "metadata": meta, "distance": dist})
    return hits


def build_context(hits: list[dict]) -> tuple[str, list[dict]]:
    """Split hits into relevant (below threshold) vs all, and render the
    relevant ones into a context block. Returns (context_text, relevant_hits)."""
    relevant = [h for h in hits if h["distance"] <= RELEVANCE_THRESHOLD]
    context_text = "\n---\n".join(h["text"] for h in relevant)
    return context_text, relevant
