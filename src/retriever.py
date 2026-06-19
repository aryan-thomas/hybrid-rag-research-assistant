import faiss
import numpy as np
from rank_bm25 import BM25Okapi


def create_faiss_index(embeddings):

    embeddings = np.array(
        embeddings,
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(
        dimension
    )

    index.add(embeddings)

    return index
def search(
        query_embedding,
        index,
        k=5):

    distances, indices = index.search(
        query_embedding,
        k
    )

    return distances, indices



