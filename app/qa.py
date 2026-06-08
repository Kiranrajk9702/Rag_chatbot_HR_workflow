import os

from dotenv import load_dotenv

load_dotenv(override=True)

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


def _chat_model() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()

    if provider == "groq":
        from langchain_groq import ChatGroq

        api_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")
        if not api_key:
            raise ValueError(
                "Set GROQ_API_KEY in .env — https://console.groq.com/keys"
            )
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        if model.startswith("groq:"):
            model = model.removeprefix("groq:")
        return ChatGroq(model=model, temperature=0, groq_api_key=api_key)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        return ChatOllama(model=model, temperature=0)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "Set OPENAI_API_KEY in .env — https://platform.openai.com/api-keys"
            )
        return ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "Set ANTHROPIC_API_KEY in .env — https://console.anthropic.com/settings/keys"
            )
        return ChatAnthropic(
            model="claude-3-5-haiku-20241022",
            temperature=0,
            api_key=api_key,
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER={provider!r}. "
        "Use 'groq', 'ollama', 'openai', or 'anthropic' in .env"
    )


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_qa_chain(retriever):
    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant. Answer ONLY using the context below.
If the answer is not in the context, say "I don't know based on the handbook."

Context:
{context}

Question:
{question}

Answer:"""
    )

    llm = _chat_model()

    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
