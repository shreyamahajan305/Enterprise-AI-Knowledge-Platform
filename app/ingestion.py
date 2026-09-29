from pathlib import Path

from app.chunking import chunk_text
from app.pdf_loader import extract_text_from_pdf


def load_documents(data_folder="data/documents"):
    documents = []

    for file_path in Path(data_folder).iterdir():

        if file_path.suffix.lower() == ".txt":
            text = file_path.read_text(encoding="utf-8")

        elif file_path.suffix.lower() == ".pdf":
            text = extract_text_from_pdf(file_path)

        else:
            continue

        if text.strip():
            documents.append({
                "document_name": file_path.name,
                "text": text
            })

    return documents


def ingest_documents(data_folder="data/documents"):
    documents = load_documents(data_folder)

    chunks = []

    for document in documents:
        document_chunks = chunk_text(document["text"])

        for index, chunk in enumerate(document_chunks):
            chunks.append({
                "chunk_id": f"{document['document_name']}_{index}",
                "document_name": document["document_name"],
                "chunk_text": chunk
            })

    return chunks