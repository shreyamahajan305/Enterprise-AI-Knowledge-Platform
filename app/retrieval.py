
import re

from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient


# ==========================================
# 1. Load Models and Connect to Qdrant
# ==========================================

model = SentenceTransformer("all-MiniLM-L6-v2")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

client = QdrantClient(
    url="http://localhost:6333"
)

COLLECTION_NAME = "enterprise_documents"


def close_qdrant():
    client.close()


# ==========================================
# 2. Text Cleaning and Tokenization
# ==========================================

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "do", "does", "did", "what", "which", "who",
    "how", "many", "much", "in", "on", "at", "to",
    "for", "of", "and", "or", "but", "with", "by",
    "from", "about", "as", "it", "this", "that",
    "these", "those", "their", "they", "you", "your",
    "get", "can", "could", "would", "should"
}


def tokenize(text):

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    return {
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
    }


# ==========================================
# 3. Semantic Retrieval
# ==========================================

def retrieve_documents(query, top_k=5):

    query_embedding = model.encode(query).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )

    return results.points


# ==========================================
# 4. Keyword Retrieval from Qdrant
# ==========================================

def keyword_retrieve(query, top_k=5):

    query_words = tokenize(query)

    scored_chunks = []
    offset = None

    while True:

        records, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for record in records:

            payload = record.payload

            chunk_text = payload["chunk_text"]
            chunk_words = tokenize(chunk_text)

            matched_words = query_words.intersection(
                chunk_words
            )

            score = len(matched_words)

            if score > 0:

                scored_chunks.append({
                    "chunk_id": payload["chunk_id"],
                    "document_name": payload["document_name"],
                    "chunk_text": chunk_text,
                    "semantic_score": 0.0,
                    "keyword_score": score
                })

        if offset is None:
            break

    scored_chunks.sort(
        key=lambda item: item["keyword_score"],
        reverse=True
    )

    return scored_chunks[:top_k]


# ==========================================
# 5. Hybrid Retrieval
# ==========================================

def hybrid_retrieve(query, top_k=10):

    semantic_results = retrieve_documents(
        query,
        top_k=top_k
    )

    keyword_results = keyword_retrieve(
        query,
        top_k=top_k
    )

    combined_chunks = {}

    for result in semantic_results:

        chunk_id = result.payload["chunk_id"]

        combined_chunks[chunk_id] = {
            "chunk_id": chunk_id,
            "document_name": result.payload["document_name"],
            "chunk_text": result.payload["chunk_text"],
            "semantic_score": float(result.score),
            "keyword_score": 0
        }

    for chunk in keyword_results:

        chunk_id = chunk["chunk_id"]

        if chunk_id not in combined_chunks:

            combined_chunks[chunk_id] = {
                "chunk_id": chunk_id,
                "document_name": chunk["document_name"],
                "chunk_text": chunk["chunk_text"],
                "semantic_score": 0.0,
                "keyword_score": 0
            }

        combined_chunks[chunk_id]["keyword_score"] += (
            chunk["keyword_score"]
        )

    return list(combined_chunks.values())


# ==========================================
# 6. Reranking
# ==========================================

def rerank_results(query, candidates, top_k=3):

    if not candidates:
        return []

    pairs = [
        (query, candidate["chunk_text"])
        for candidate in candidates
    ]

    scores = reranker.predict(pairs)

    print("Reranker scores:", scores)

    for candidate, score in zip(candidates, scores):

        candidate["rerank_score"] = float(score)

    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return candidates[:top_k]


# ==========================================
# 7. Test Hybrid Retrieval
# ==========================================

if __name__ == "__main__":

    question = "How many paid leave days do employees get?"

    try:

        print("\n========== HYBRID RETRIEVAL ==========")

        hybrid_results = hybrid_retrieve(
            question,
            top_k=5
        )

        print(
            "Number of hybrid candidates:",
            len(hybrid_results)
        )

        print("\n========== RERANKING ==========")

        reranked_results = rerank_results(
            question,
            hybrid_results,
            top_k=3
        )

        print(
            "Number of reranked results:",
            len(reranked_results)
        )

        for result in reranked_results:

            print("\nChunk ID:", result["chunk_id"])
            print("Document:", result["document_name"])
            print("Semantic Score:", result["semantic_score"])
            print("Keyword Score:", result["keyword_score"])
            print("Rerank Score:", result["rerank_score"])
            print("Chunk:", result["chunk_text"])

    finally:

        close_qdrant()
        print("\nQdrant client closed successfully")
