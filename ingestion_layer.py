import pickle
import faiss
from src.loader import load_pdfs
from src.chunker import create_chunks
from src.embedder import create_embeddings
from src.retriever import create_faiss_index
documents = load_pdfs()

chunks = create_chunks(documents)
embeddings = create_embeddings(chunks)
print(chunks[0])
# print("Number of embeddings:", len(embeddings))
# print("Embedding dimension:", len(embeddings[0]))
with open(
    "data/storage/chunks.pkl",
    "wb"
) as f:

    pickle.dump(
        chunks,
        f
    )

index = create_faiss_index(
    embeddings
)
faiss.write_index(
    index,
    "data/storage/faiss_index.bin"
)