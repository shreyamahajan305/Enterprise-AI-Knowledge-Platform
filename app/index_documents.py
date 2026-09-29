from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams

from app.ingestion import ingest_documents


model = SentenceTransformer("all-MiniLM-L6-v2")

client = QdrantClient(url="http://localhost:6333")
COLLECTION_NAME = "enterprise_documents"


def index_documents():
    chunks = ingest_documents()

    print("Total chunks:", len(chunks))

    if not chunks:
        print("No documents found.")
        return

    texts = [chunk["chunk_text"] for chunk in chunks]

    embeddings = model.encode(texts)

    print("Generated embeddings:", len(embeddings))
    print("Embedding dimensions:", len(embeddings[0]))

    # Recreate collection to remove stale vectors
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=len(embeddings[0]),
            distance=Distance.COSINE
        )
    )

    points = []

    for index, chunk in enumerate(chunks):
        points.append(
            PointStruct(
                id=index,
                vector=embeddings[index].tolist(),
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "document_name": chunk["document_name"],
                    "chunk_text": chunk["chunk_text"]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print("Documents indexed successfully")


if __name__ == "__main__":
    index_documents()
    client.close()
    print("Qdrant client closed successfully")
