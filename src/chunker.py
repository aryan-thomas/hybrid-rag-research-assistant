def create_chunks(documents,
                  chunk_size=500,
                  overlap=100):

    chunks = []

    chunk_id = 0

    for document in documents:

        source = document["source"]

        for page in document["pages"]:

            page_number = page["page_number"]

            text = page["text"]

            start = 0

            while start < len(text):

                end = start + chunk_size

                chunk_text = text[start:end]

                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "source": source,
                        "page_number": page_number,
                        "chunk_text": chunk_text
                    }
                )

                chunk_id += 1

                start += chunk_size - overlap

    return chunks