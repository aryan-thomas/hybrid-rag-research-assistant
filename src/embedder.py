from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

def create_embeddings(chunks):

    texts = [
        chunk["chunk_text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        show_progress_bar=True
    )

    return embeddings
def embed_query(query):

    return model.encode(
        [query]
    )