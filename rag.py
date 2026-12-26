import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from chunker import pdf_to_chunks
from vectorstore import build_vectorstore

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

def to_text(content):
    """Convert an LLM reply (string or list of parts) into plain text."""
    if isinstance(content, list):
        return "".join(
            part["text"] if isinstance(part, dict) and "text" in part else str(part)
            for part in content
        ).strip()
    return content.strip()


def answer_question(db, question, k=4):
    """Retrieve the top-k chunks and ask the LLM to answer from them."""
    docs = db.similarity_search(question, k=k)
    context = "\n\n".join(
        f"[{d.metadata['source']}, page {d.metadata['page']}]\n{d.page_content}"
        for d in docs
    )
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you can't find it.\n\n"
        f"--- CONTEXT ---\n{context}\n--- END CONTEXT ---\n\n"
        f"Question: {question}"
    )
    answer = to_text(llm.invoke(prompt).content)
    sources = sorted({(d.metadata["source"], d.metadata["page"]) for d in docs})
    return answer, [f"{name} (p.{page})" for name, page in sources]

def rewrite_question(history, question):
    """Turn a follow-up question into a standalone question using the chat history."""
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    prompt = (
        "Given the conversation and a follow-up question, rewrite the follow-up "
        "as a standalone question. Return ONLY the rewritten question.\n\n"
        f"Conversation:\n{convo}\n\nFollow-up: {question}"
    )
    return to_text(llm.invoke(prompt).content)

if __name__ == "__main__":
    chunks = pdf_to_chunks("sample.pdf", "sample.pdf")
    db = build_vectorstore(chunks, collection="test_rag", persist_dir="chroma_test")
    question = input("Ask a question about the PDF: ")
    answer, sources = answer_question(db, question)
    print("\nAnswer:", answer)
    print("Sources:", ", ".join(sources))