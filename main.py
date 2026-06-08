import sys

from app.loader import load_pdf
from app.retriever import get_retriever
from app.splitter import split_documents
from app.vector_store import create_vector_store, load_vector_store

INSPECT_QUESTIONS = [
    "What is the dress code?",
    "Can employees work from home?",
    "What is the company's social media policy?",
    "What are the working hours?",
    "How many casual leaves do employees get?",
    "How many PTO days do employees get per year?",
]


def _safe_print(text: str) -> None:
    """Avoid Windows console UnicodeEncodeError on handbook text."""
    sys.stdout.buffer.write((text + "\n").encode(sys.stdout.encoding or "utf-8", errors="replace"))


def build_index():
    documents = load_pdf()
    print(f"Loaded {len(documents)} pages")

    chunks = split_documents(documents)
    print(f"\nDone: {len(chunks)} chunks ready for embedding.")

    create_vector_store(chunks)


def inspect_retrieval(k: int = 3):
    vs = load_vector_store()
    retriever = get_retriever(vs, k=k)

    for question in INSPECT_QUESTIONS:
        _safe_print("\n" + "=" * 60)
        _safe_print(f"Q: {question}")

        docs = retriever.invoke(question)
        for i, doc in enumerate(docs, 1):
            _safe_print(f"\n--- Chunk {i} ---")
            _safe_print(doc.page_content[:400])


def test_retriever():
    inspect_retrieval()


def test_qa():
    import os

    from app.qa import build_qa_chain

    provider = os.getenv("LLM_PROVIDER", "openai")
    print(f"Using LLM provider: {provider}\n")

    vs = load_vector_store()
    retriever = get_retriever(vs, k=5)
    chain = build_qa_chain(retriever)

    questions = [
        "How many PTO days do employees get per year?",
        "What is the dress code?",
        "How many casual leaves do employees get?",
    ]

    for question in questions:
        _safe_print("\n" + "=" * 60)
        _safe_print(f"Q: {question}")
        try:
            answer = chain.invoke(question)
            _safe_print(f"\nA: {answer}")
        except Exception as e:
            err = str(e).lower()
            if "insufficient_quota" in err or "quota" in err and "openai" in err:
                _safe_print(
                    "\nOpenAI error: no billing credits on this account. "
                    "Fix: https://platform.openai.com/settings/organization/billing "
                    "OR set LLM_PROVIDER=anthropic in .env"
                )
            elif "credit balance" in err or "billing" in err:
                _safe_print(
                    "\nAnthropic error: add credits at "
                    "https://console.anthropic.com/settings/billing "
                    "OR set LLM_PROVIDER=openai in .env (with OpenAI billing)"
                )
            raise


def chat():
    """Interactive terminal chat (Step 3)."""
    import os

    from app.qa import build_qa_chain

    vs = load_vector_store()
    retriever = get_retriever(vs, k=5)
    chain = build_qa_chain(retriever)
    print(f"Handbook chat — provider: {os.getenv('LLM_PROVIDER', 'groq')}")
    print("Type 'quit' to exit.\n")

    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if not q:
            continue
        print(f"\nBot: {chain.invoke(q)}\n")


def main():
    test_qa()


if __name__ == "__main__":
    main()
