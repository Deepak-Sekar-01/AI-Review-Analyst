import chromadb
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "reviews"


def load_model() -> SentenceTransformer:
    """
    Loads the sentence-transformer embedding model.
    First call downloads ~80MB from HuggingFace. Subsequent calls use cache.
    Called once and cached at the app level via @st.cache_resource in app.py.
    """
    return SentenceTransformer(EMBEDDING_MODEL)


def build_index(reviews: list[dict], model: SentenceTransformer):
    """
    Embeds all reviews and stores them in a ChromaDB in-memory collection.

    Args:
        reviews: list of {id, text, metadata} dicts from parser.py
        model: loaded SentenceTransformer instance

    Returns:
        collection: ChromaDB collection ready for querying
    """
    client = chromadb.EphemeralClient()

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    texts = [r["text"] for r in reviews]
    ids = [r["id"] for r in reviews]
    metadatas = [r["metadata"] for r in reviews]

    # Embed all reviews — sentence-transformers handles batching internally
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    # Add to ChromaDB in batches of 100 — avoids memory spikes on large datasets
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        collection.add(
            ids=ids[i:i + batch_size],
            documents=texts[i:i + batch_size],
            embeddings=embeddings[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size]
        )

    return collection


def query_index(
    question: str,
    collection,
    model: SentenceTransformer,
    top_k: int = 10
) -> list[dict]:
    """
    Embeds the question and retrieves the top_k most semantically similar reviews.

    Returns:
        list of {id, text, metadata, distance} dicts
        distance is cosine distance — lower means more similar
    """
    question_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": round(results["distances"][0][i], 4)
        })

    return chunks