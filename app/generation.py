from ollama import chat


MODEL_NAME = "qwen3:8b"


def generate_answer(question, retrieved_chunks):
    context = "\n\n".join(
        [
            f"Source: {chunk['document_name']}\n"
            f"Content: {chunk['chunk_text']}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = f"""
You are an enterprise document assistant.

Answer the user's question using ONLY the information provided in the context below.

If the answer cannot be found in the context, say:
"I don't know based on the provided documents."

Do not invent information.

Context:
{context}

User Question:
{question}

Answer:
"""

    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]