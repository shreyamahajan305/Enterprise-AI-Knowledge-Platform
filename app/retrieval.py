from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient

from app.ingestion import ingest_documents


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Connect to persistent Qdrant database
client = QdrantClient(url="http://localhost:6333")

COLLECTION_NAME = "enterprise_documents"

def close_qdrant():
    client.close()


# ==========================================
# 1. Semantic Retrieval
# ==========================================
def retrieve_documents(query, top_k=3):
    query_embedding = model.encode(query).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    )

    return results.points


# ==========================================
# 2. Keyword Retrieval
# ==========================================
def keyword_retrieve(query, chunks, top_k=3):
    query_words = set(query.lower().split())

    scored_chunks = []

    for chunk in chunks:
        chunk_words = set(chunk["chunk_text"].lower().split())

        score = len(query_words.intersection(chunk_words))

        scored_chunks.append((score, chunk))

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        chunk
        for score, chunk in scored_chunks[:top_k]
    ]


# ==========================================
# 3. Hybrid Retrieval
# ==========================================
def hybrid_retrieve(query, chunks, top_k=3):

    # Get semantic results
    semantic_results = retrieve_documents(
        query,
        top_k=top_k
    )

    # Get keyword results
    keyword_results = keyword_retrieve(
        query,
        chunks,
        top_k=top_k
    )

    # Store unique chunks
    combined_chunks = {}

    # Add semantic results
    for result in semantic_results:

        chunk_id = result.payload["chunk_id"]

        combined_chunks[chunk_id] = {
            "chunk_id": chunk_id,
            "document_name": result.payload["document_name"],
            "chunk_text": result.payload["chunk_text"],
            "semantic_score": result.score,
            "keyword_score": 0
        }

    # Add keyword results
    for chunk in keyword_results:

        chunk_id = chunk["chunk_id"]

        if chunk_id not in combined_chunks:

            combined_chunks[chunk_id] = {
                "chunk_id": chunk_id,
                "document_name": chunk["document_name"],
                "chunk_text": chunk["chunk_text"],
                "semantic_score": 0,
                "keyword_score": 0
            }

        combined_chunks[chunk_id]["keyword_score"] += 1

    # Return combined results
    return list(combined_chunks.values())[:top_k]

def rerank_results(query, candidates, top_k=3):
    pairs = []

    for candidate in candidates:
        pairs.append(
            (
                query,
                candidate["chunk_text"]
            )
        )

    scores = reranker.predict(pairs)

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return candidates[:top_k]


# ==========================================
# 4. Test Hybrid Retrieval
# ==========================================
if __name__ == "__main__":
    
    query = "How many paid leave days do employees get?"

    chunks = ingest_documents()

    print("\n========== HYBRID RETRIEVAL ==========")

    hybrid_results = hybrid_retrieve(
        query,
        chunks,
        top_k=3
    )

    print(
        "Number of hybrid candidates:",
        len(hybrid_results)
    )

    print("\n========== RERANKING ==========")

    reranked_results = rerank_results(
        query,
        hybrid_results,
        top_k=3
    )

    print(
        "Number of reranked results:",
        len(reranked_results)
    )

    for result in reranked_results:

        print("\nChunk ID:", result["chunk_id"])

        print(
            "Document:",
            result["document_name"]
        )

        print(
            "Semantic Score:",
            result["semantic_score"]
        )

        print(
            "Keyword Score:",
            result["keyword_score"]
        )

        print(
            "Rerank Score:",
            result["rerank_score"]
        )

        print(
            "Chunk:",
            result["chunk_text"]
        )

    client.close()

    print("\nQdrant client closed successfully")