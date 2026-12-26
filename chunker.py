from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def pdf_to_chunks(pdf_file, source_name="document.pdf"):
    """Read a PDF (path or file object) and return a list of chunks with page numbers."""
    reader = PdfReader(pdf_file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(Document(page_content=text, metadata={"source": source_name, "page": i}))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(pages)


if __name__ == "__main__":
    chunks = pdf_to_chunks("sample.pdf", "sample.pdf")
    print(f"Total chunks: {len(chunks)}")
    print("--- Chunk 1 ---")
    print(chunks[0].page_content)
    print("Metadata:", chunks[0].metadata)