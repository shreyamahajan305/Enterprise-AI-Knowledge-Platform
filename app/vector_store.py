from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


COLLECTION_NAME = "enterprise_documents"


client = QdrantClient(url="http://localhost:6333")


try:
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE
            )
        )

        print("Qdrant collection created successfully")
    else:
        print("Qdrant collection already exists")

finally:
    client.close()