
import re

from app.ingestion import ingest_documents
from app.retrieval import hybrid_retrieve, rerank_results
from app.generation import generate_answer


STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "of", "to", "in", "on", "for", "and", "or",
    "by", "with", "from", "that", "this", "it",
    "employees", "employee", "their", "they",
    "per", "what", "week"
}


def extract_answer_terms(answer):

    # Remove numbered-list prefixes
    cleaned = re.sub(
        r"(?m)^\s*\d+[.)]\s*",
        "",
        answer
    )

    words = re.findall(
        r"\b[a-zA-Z][a-zA-Z0-9+#]*\b",
        cleaned.lower()
    )

    return {
        word for word in words
        if word not in STOP_WORDS and len(word) >= 3
    }


def select_relevant_sources(answer, reranked_chunks):

    if answer.strip().lower() == (
        "i don't know based on the provided documents."
    ):
        return []

    answer_terms = extract_answer_terms(answer)

    # Identify factual numbers in the answer
    cleaned_answer = re.sub(
        r"(?m)^\s*\d+[.)]\s*",
        "",
        answer
    )

    answer_numbers = set(
        re.findall(r"\b\d+(?:\.\d+)?\b", cleaned_answer)
    )

    scored_chunks = []

    for chunk in reranked_chunks:

        text = chunk["chunk_text"].lower()

        chunk_words = set(
            re.findall(r"\b[a-zA-Z][a-zA-Z0-9+#]*\b", text)
        )

        matched_terms = answer_terms.intersection(chunk_words)

        matched_numbers = {
            number
            for number in answer_numbers
            if re.search(
                rf"(?<!\d){re.escape(number)}(?!\d)",
                text
            )
        }

        # Require numerical support when the answer contains numbers
        if answer_numbers:
            if not matched_numbers:
                continue

        # Require meaningful answer-term overlap
        if len(matched_terms) < min(2, len(answer_terms)):
            continue

        relevance = len(matched_terms) + len(matched_numbers)

        scored_chunks.append((relevance, chunk))

    if not scored_chunks:
        return []

    # Retain the chunks with the strongest answer overlap
    best_score = max(score for score, _ in scored_chunks)

    return [
        chunk
        for score, chunk in scored_chunks
        if score == best_score
    ]


def answer_question(question, top_k=5):

    chunks = ingest_documents()

    candidates = hybrid_retrieve(
        question,
        chunks,
        top_k=5
    )

    reranked_chunks = rerank_results(
        question,
        candidates,
        top_k=top_k
    )

    answer = generate_answer(
        question,
        reranked_chunks
    )

    relevant_chunks = select_relevant_sources(
        answer,
        reranked_chunks
    )

    sources = [
        {
            "document": chunk["document_name"],
            "chunk_id": chunk["chunk_id"],
            "evidence": chunk["chunk_text"],
            "relevance_score": round(
                chunk["rerank_score"], 3
            )
        }
        for chunk in relevant_chunks
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":

    question = "How many paid leave days do employees get?"

    result = answer_question(question)

    print("\n========== RAG ANSWER ==========")
    print(result["answer"])

    print("\n========== SOURCE CITATIONS ==========")

    for source in result["sources"]:
        print("\nDocument:", source["document"])
        print("Chunk ID:", source["chunk_id"])
        print("Relevance Score:", source["relevance_score"])
        print("Evidence:", source["evidence"])
