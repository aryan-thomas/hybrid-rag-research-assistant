import pymupdf4llm
import fitz
import os

def load_pdfs(pdf_folder="data/pdfs"):

    documents = []

    for filename in os.listdir(pdf_folder):

        if filename.endswith(".pdf"):

            pdf_path = os.path.join(pdf_folder, filename)

            pdf_document = fitz.open(pdf_path)

            document = {
                "source": filename,
                "pages": []
            }

            for page_num in range(len(pdf_document)):

                markdown_text = pymupdf4llm.to_markdown(
                    pdf_path,
                    pages=[page_num]
                )

                document["pages"].append(
                    {
                        "page_number": page_num + 1,
                        "text": markdown_text
                    }
                )

            documents.append(document)

    return documents