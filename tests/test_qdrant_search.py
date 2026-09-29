from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

model = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(url="http://localhost:6333")

question = "How many paid leave days do employees get?"

vector = model.encode(question).tolist()

results = client.query_points(
    collection_name="enterprise_documents",
    query=vector,
    limit=3
).points

print("QUESTION:", question)
print("\nTOP RESULTS:")

for i, result in enumerate(results, start=1):
    print(f"\nRank {i}:")
    print("Score:", round(result.score, 4))
    print("Document:", result.payload["document_name"])
    print("Chunk:", result.payload["chunk_id"])
    print("Text:", result.payload["chunk_text"])
