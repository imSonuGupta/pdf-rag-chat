import os
from dotenv import load_dotenv
from google import genai
from read_pdf import extract_text

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def ask(pdf_text, question):
    prompt = (
        "Answer the question using ONLY the document below. "
        "If the answer is not in the document, say you can't find it.\n\n"
        f"--- DOCUMENT ---\n{pdf_text}\n--- END DOCUMENT ---\n\n"
        f"Question: {question}"
    )
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
    text = extract_text("sample.pdf")
    question = input("Ask a question about the PDF: ")
    print("\nAnswer:", ask(text, question))