
import re


def chunk_text(text, chunk_size=600, overlap_paragraphs=1):
    paragraphs = [
        p.strip()
        for p in text.split("\n\n")
        if p.strip()
    ]

    def is_heading(paragraph):
        lines = paragraph.splitlines()
        first_line = lines[0].strip()

        return (
            len(lines) == 1
            and len(first_line) <= 100
            and not first_line.startswith(("●", "•", "-", "*"))
            and not re.match(r"^\d+[\.)]", first_line)
        )

    # Attach standalone headings to the following paragraph.
    sections = []
    i = 0

    while i < len(paragraphs):
        paragraph = paragraphs[i]

        if is_heading(paragraph) and i + 1 < len(paragraphs):
            sections.append(paragraph + "\n\n" + paragraphs[i + 1])
            i += 2
        else:
            sections.append(paragraph)
            i += 1

    chunks = []
    current = []
    current_length = 0

    for section in sections:
        section_length = len(section)

        if current and current_length + section_length + 2 > chunk_size:
            chunks.append("\n\n".join(current))

            overlap = (
                current[-overlap_paragraphs:]
                if overlap_paragraphs > 0
                else []
            )

            current = overlap.copy()
            current_length = sum(len(item) for item in current)
            current_length += 2 * max(0, len(current) - 1)

        current.append(section)
        current_length += section_length + (2 if len(current) > 1 else 0)

    if current:
        chunks.append("\n\n".join(current))

    return chunks
