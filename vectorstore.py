import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from chunker import pdf_to_chunks

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)


def build_vectorstore(chunks, collection="pdf_docs", persist_dir="chroma_db"):
    """Embed the chunks and store them in ChromaDB."""
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection,
        persist_directory=persist_dir,
    )


if __name__ == "__main__":
    chunks = pdf_to_chunks("sample.pdf", "sample.pdf")
    db = build_vectorstore(chunks)
    print(f"Stored {len(chunks)} chunks")

    query = input("Search the PDF: ")
    for doc in db.similarity_search(query, k=3):
        print(f"\n[page {doc.metadata['page']}] {doc.page_content[:300]}")