import requests


def generate_answer(prompt):

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:1b",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]

def build_context(
        reranked_results,
        chunks):

    context = ""

    for idx, score in reranked_results:

        context += f"""
Source: {chunks[idx]['source']}
Page: {chunks[idx]['page_number']}

{chunks[idx]['chunk_text']}

------------------
"""

    return context