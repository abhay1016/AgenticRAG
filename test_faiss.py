from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

print("Loading model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Model loaded")

chunks = [
    "Artificial intelligence is transforming industries.",
    "Machine learning uses data to learn patterns.",
    "FAISS enables semantic vector search."
]

print("Creating embeddings...")

embeddings = model.encode(chunks)

print("Embeddings created")

embeddings = np.array(
    embeddings,
    dtype="float32"
)

dimension = embeddings.shape[1]

print("Creating FAISS index...")

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

print("SUCCESS")
print("Vectors stored:", index.ntotal)