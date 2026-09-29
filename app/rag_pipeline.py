from app.ingestion import ingest_documents
from app.retrieval import hybrid_retrieve, rerank_results
from app.generation import generate_answer


def answer_question(question, top_k=3):
    # Step 1: Load document chunks
    chunks = ingest_documents()

    # Step 2: Retrieve candidate chunks
    candidates = hybrid_retrieve(
        question,
        chunks,
        top_k=top_k
    )

    # Step 3: Rerank candidates
    reranked_chunks = rerank_results(
        question,
        candidates,
        top_k=1
    )

    # Step 4: Generate answer using Qwen3
    answer = generate_answer(
        question,
        reranked_chunks
    )

    return {
        "question": question,
        "answer": answer,
        "sources": [
            {
                "document": chunk["document_name"],
                "chunk_id": chunk["chunk_id"],
                "evidence": chunk["chunk_text"]
            }
            for chunk in reranked_chunks
        ]
    }


if __name__ == "__main__":
    question = "How many paid leave days do employees get?"

    result = answer_question(question)

    print("\n========== RAG ANSWER ==========")
    print(result["answer"])

    print("\n========== SOURCES ==========")
    for source in result["sources"]:
        print("-", source)