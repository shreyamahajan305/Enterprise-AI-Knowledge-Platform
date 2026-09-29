def chunk_text(text, chunk_size=200, overlap=50):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        if not current_chunk:
            current_chunk = paragraph

        elif len(current_chunk) + 2 + len(paragraph) <= chunk_size:
            current_chunk += "\n\n" + paragraph

        else:
            chunks.append(current_chunk)

            overlap_text = current_chunk[-overlap:]

            # Move to the next complete word
            first_space = overlap_text.find(" ")

            if first_space != -1:
                overlap_text = overlap_text[first_space + 1:]

            current_chunk = overlap_text + "\n\n" + paragraph

    if current_chunk:
        chunks.append(current_chunk)
   
    return chunks