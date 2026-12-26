from pypdf import PdfReader


def extract_text(pdf_path):
    """Return all the text from a PDF file as one string."""
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


if __name__ == "__main__":
    text = extract_text("sample.pdf")
    print(f"Characters extracted: {len(text)}")
    print("--- First 500 characters ---")
    print(text[:500])