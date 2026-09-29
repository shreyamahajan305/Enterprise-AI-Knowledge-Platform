from app.ingestion import ingest_documents
from app.retrieval import hybrid_retrieve, rerank_results
from app.generation import generate_answer


def answer_question(question, top_k=3):
    # Load all documents and create chunks
    chunks = ingest_documents()

    # Retrieve relevant chunks using semantic + keyword retrieval
    candidates = hybrid_retrieve(
        question,
        chunks,
        top_k=top_k
    )

    # Rerank the retrieved candidates
    # We keep the top 3 instead of only 1 so the LLM
    # has enough relevant context to answer correctly.
    reranked_chunks = rerank_results(
        question,
        candidates,
        top_k=3
    )

    # Generate the final answer using the retrieved evidence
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