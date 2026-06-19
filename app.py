import pickle
import faiss
from src.embedder import embed_query
from src.retriever import search
from src.bm25_retriever import (
    create_bm25_index,
    bm25_search
)
from src.reranker import rerank
from src.generator import (
     generate_answer,
     build_context
)
with open(
    "data/storage/chunks.pkl",
    "rb"
) as f:

    chunks = pickle.load(f)
print(chunks[12])
index=faiss.read_index("data/storage/faiss_index.bin")

bm25= create_bm25_index(chunks)

#query starts-
query = "What is self attention?"
query_embedding = embed_query(query)

bm25_results = bm25_search(
    query,
    bm25,
    chunks,
    k=5
)

distances, indices = search(
    query_embedding,
    index,
    k=5
)
# # BM25 search results
# print("\nBM25 Results:\n")

# for idx in bm25_results:

#     print("="*50)

#     print(
#         chunks[idx]["source"]
#     )

#     print(
#         chunks[idx]["chunk_text"][:300]
#     )
# #FAISS search results
# print("\nQuery:", query)

# for idx in indices[0]:

#     print("\n" + "="*60)

#     print("Source:",
#           chunks[idx]["source"])

#     print("Page:",
#           chunks[idx]["page_number"])

#     print(
#         chunks[idx]["chunk_text"][:300]
#     )
def hybrid_search(
        faiss_indices,
        bm25_indices):

    combined = []

    for idx in faiss_indices:
        combined.append(idx)

    for idx in bm25_indices:
        combined.append(idx)

    unique_results = list(
        dict.fromkeys(combined)
    )

    return unique_results
hybrid_results = hybrid_search(
    indices[0],
    bm25_results
)
reranked_results = rerank(
    query,
    hybrid_results,
    chunks,
    top_k=5
)
context = build_context(
    reranked_results,
    chunks
)
prompt = f"""
You are an AI assistant.

Answer ONLY using the provided context.

If the answer is not present,
say:
"I could not find the answer in the documents."

Context:
{context}

Question:
{query}

Answer:
"""
# for idx, score in reranked_results:

#     print("="*60)

#     print("Score:", score)

#     print("Source:",
#           chunks[idx]["source"])

#     print(chunks[idx]["chunk_text"][:300])
answer=generate_answer(prompt)
print(answer)
seen = set()

# print("\nSources:")

# for idx, score in reranked_results:

#     citation = (
#         chunks[idx]["source"],
#         chunks[idx]["page_number"]
#     )

#     if citation not in seen:

#         seen.add(citation)

#         print(
#             f"- {citation[0]} "
#             f"(Page {citation[1]})"
#         )