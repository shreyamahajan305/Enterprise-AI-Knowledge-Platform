
from ollama import chat

MODEL_NAME = "qwen3:8b"


def generate_answer(question, retrieved_chunks):

    # Return safely if no documents were retrieved
    if not retrieved_chunks:
        return "I don't know based on the provided documents."

    # Prepare retrieved document context
    context = "\n\n".join(
        [
            f"Source: {chunk['document_name']}\n"
            f"Content: {chunk['chunk_text']}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = f"""
You are an accurate enterprise document assistant.

Your task is to answer the user's question using ONLY
the information explicitly available in the retrieved context.

IMPORTANT RULES:

1. Read every retrieved context section carefully.

2. Search for the exact topic, week number, term, or
   information requested by the user.

3. If the requested information is explicitly present,
   answer it directly. Do not refuse.

4. For questions about a particular week in a checklist,
   locate that exact week and report its listed topics.

5. Do not confuse information from different weeks.

6. Do not invent facts or add information that is not
   supported by the retrieved context.

7. If the requested information is genuinely absent
   from all retrieved context, respond exactly:
   I don't know based on the provided documents.

8. Keep answers concise and direct.

9. Use numbered lists when multiple topics are requested.

EXAMPLE:

Context:
Week 8: Multithreading and concurrency

Question:
What is covered in Week 8?

Correct answer:
1. Multithreading
2. Concurrency

Do not refuse when the answer is explicitly available.

================ RETRIEVED CONTEXT ================

{context}

================ USER QUESTION =====================

{question}

================ ANSWER ============================
"""

    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        think=False,
        options={
            "temperature": 0
        }
    )

    return response["message"]["content"].strip()
