
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PointIdsList,
    PayloadSchemaType,
)

from app.ingestion import ingest_single_document


COLLECTION_NAME = "enterprise_documents"
QDRANT_URL = "http://localhost:6333"

model = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(url=QDRANT_URL, timeout=60)


def create_stable_id(chunk):
    unique_value = (
        f"{chunk['document_name']}:"
        f"{chunk['chunk_id']}:"
        f"{chunk['chunk_text']}"
    )
    return str(uuid5(NAMESPACE_URL, unique_value))


def ensure_payload_index():

    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError("Qdrant collection does not exist.")

    info = client.get_collection(COLLECTION_NAME)

    if "document_name" not in info.payload_schema:
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="document_name",
            field_schema=PayloadSchemaType.KEYWORD,
            wait=True,
        )


def index_single_document(file_path):

    chunks = ingest_single_document(file_path)

    if not chunks:
        raise ValueError("No chunks were generated.")

    document_name = chunks[0]["document_name"]

    # Generate embeddings before changing existing records.
    texts = [chunk["chunk_text"] for chunk in chunks]
    embeddings = model.encode(texts)

    if len(embeddings) != len(chunks):
        raise RuntimeError("Embedding count does not match chunk count.")

    points = []

    for chunk, embedding in zip(chunks, embeddings):
        points.append(
            PointStruct(
                id=create_stable_id(chunk),
                vector=embedding.tolist(),
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "document_name": document_name,
                    "chunk_text": chunk["chunk_text"],
                },
            )
        )

    new_ids = {point.id for point in points}

    ensure_payload_index()

    # Upload new records first.
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True,
    )

    # Find old records belonging to this document.
    document_filter = Filter(
        must=[
            FieldCondition(
                key="document_name",
                match=MatchValue(value=document_name),
            )
        ]
    )

    stale_ids = []
    offset = None

    while True:
        records, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=document_filter,
            limit=100,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )

        for record in records:
            if record.id not in new_ids:
                stale_ids.append(record.id)

        if offset is None:
            break

    # Delete only outdated records for this document.
    if stale_ids:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=PointIdsList(points=stale_ids),
            wait=True,
        )

    print(f"Document: {document_name}")
    print(f"New chunks indexed: {len(points)}")
    print(f"Old chunks removed: {len(stale_ids)}")
    print("Incremental indexing completed successfully.")


def close_client():
    client.close()
