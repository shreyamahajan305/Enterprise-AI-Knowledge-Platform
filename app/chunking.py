def chunk_text(text, chunk_size=300, overlap_paragraphs=1):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current_paragraphs = []
    current_length = 0

    for paragraph in paragraphs:
        paragraph_length = len(paragraph)

        # If adding this paragraph stays within the chunk size
        if current_paragraphs and current_length + paragraph_length + 2 <= chunk_size:
            current_paragraphs.append(paragraph)
            current_length += paragraph_length + 2

        else:
            # Save the current chunk
            if current_paragraphs:
                chunks.append("\n\n".join(current_paragraphs))

            # Keep the last complete paragraph as overlap
            overlap = current_paragraphs[-overlap_paragraphs:] if current_paragraphs else []

            current_paragraphs = overlap + [paragraph]
            current_length = sum(len(p) for p in current_paragraphs) + (
                2 * (len(current_paragraphs) - 1)
            )

    # Save the final chunk
    if current_paragraphs:
        chunks.append("\n\n".join(current_paragraphs))

    return chunks