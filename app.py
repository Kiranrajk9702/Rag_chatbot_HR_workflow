import html
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

from app.qa import build_qa_chain
from app.retriever import get_retriever
from app.vector_store import load_vector_store

CHROMA_DIR = Path("chroma_db")
BOT_NAME = "Handbook Assistant"
APP_TITLE = "Employee Handbook"

SUGGESTIONS = [
    "How many PTO days do employees get per year?",
    "What is the dress code?",
    "Can employees work from home?",
    "What is the social media policy?",
]

UI_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Segoe+UI:wght@400;500;600&display=swap');

    #MainMenu, footer, header { visibility: hidden; height: 0; }
    .stDeployButton { display: none; }

    .stApp {
        background: linear-gradient(180deg, #dce8f5 0%, #e8eef4 100%);
        font-family: 'Segoe UI', Roboto, sans-serif;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
        max-width: 420px;
    }

    .chat-widget {
        background: #ffffff;
        border-radius: 16px;
        box-shadow: 0 8px 32px rgba(0, 60, 120, 0.12);
        overflow: hidden;
        border: 1px solid #e0e6ed;
    }

    .widget-header {
        background: #0078D4;
        color: #ffffff;
        padding: 14px 16px;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    .widget-logo {
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.1rem;
        flex-shrink: 0;
    }

    .widget-title {
        font-size: 1rem;
        font-weight: 600;
        margin: 0;
        letter-spacing: 0.01em;
    }

    .widget-body {
        background: #ffffff;
        padding: 16px;
        min-height: 280px;
    }

    .bot-label {
        font-size: 0.72rem;
        color: #9aa0a6;
        margin-bottom: 4px;
        font-weight: 500;
    }

    .bubble-bot {
        background: #F1F3F4;
        color: #1a1a1a;
        padding: 12px 14px;
        border-radius: 14px;
        font-size: 0.9rem;
        line-height: 1.55;
        margin-bottom: 14px;
        max-width: 92%;
    }

    .bubble-user-wrap {
        display: flex;
        justify-content: flex-end;
        margin-bottom: 14px;
    }

    .bubble-user {
        background: #0078D4;
        color: #ffffff;
        padding: 10px 14px;
        border-radius: 14px;
        font-size: 0.9rem;
        line-height: 1.5;
        max-width: 85%;
    }

    .pill-hint {
        display: flex;
        justify-content: flex-end;
        margin: 8px 0 16px;
    }

    .pill-hint span {
        border: 1px solid #dadce0;
        background: #ffffff;
        color: #5f6368;
        padding: 8px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
    }

    .sources-toggle {
        margin-top: 8px;
        font-size: 0.78rem;
        color: #0078D4;
    }

    .source-box {
        margin-top: 6px;
        padding: 8px 10px;
        background: #e8eef4;
        border-radius: 8px;
        font-size: 0.75rem;
        color: #5f6368;
        line-height: 1.45;
        white-space: pre-wrap;
    }

    div[data-testid="stChatInput"] {
        border-top: 1px solid #e8eaed;
        padding: 12px 16px 16px;
        background: #ffffff;
        margin: 0 -1rem;
    }

    div[data-testid="stChatInput"] textarea {
        background: #ffffff !important;
        border: 1px solid #dadce0 !important;
        color: #1a1a1a !important;
        border-radius: 10px !important;
        font-size: 0.88rem !important;
    }

    div[data-testid="stChatInput"] textarea::placeholder {
        color: #9aa0a6 !important;
    }

    .suggestion-btn button {
        background: #ffffff !important;
        border: 1px solid #dadce0 !important;
        color: #5f6368 !important;
        border-radius: 999px !important;
        font-size: 0.8rem !important;
        padding: 0.45rem 0.9rem !important;
    }

    .suggestion-btn button:hover {
        border-color: #0078D4 !important;
        color: #0078D4 !important;
        background: #f0f7ff !important;
    }

    .new-chat-wrap button {
        background: #ffffff !important;
        border: 1px solid #0078D4 !important;
        color: #0078D4 !important;
        border-radius: 999px !important;
        font-size: 0.78rem !important;
    }
</style>
"""


@st.cache_resource(show_spinner="Loading handbook...")
def get_qa_chain():
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            "Vector database not found. Build chroma_db first (run your indexing pipeline)."
        )
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k=5)
    return build_qa_chain(retriever), retriever


def render_bot_message(content: str, sources: list[str] | None = None):
    safe = html.escape(content).replace("\n", "<br>")
    sources_html = ""
    if sources:
        parts = []
        for i, s in enumerate(sources, 1):
            preview = html.escape(s[:350] + ("..." if len(s) > 350 else ""))
            parts.append(f'<div class="source-box"><b>Source {i}</b><br>{preview}</div>')
        sources_html = (
            '<details class="sources-toggle"><summary>View sources</summary>'
            + "".join(parts)
            + "</details>"
        )
    st.markdown(
        f"""
        <div class="bot-label">{BOT_NAME}</div>
        <div class="bubble-bot">{safe}{sources_html}</div>
        """,
        unsafe_allow_html=True,
    )


def render_user_message(content: str):
    safe = html.escape(content).replace("\n", "<br>")
    st.markdown(
        f'<div class="bubble-user-wrap"><div class="bubble-user">{safe}</div></div>',
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📘",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown(UI_CSS, unsafe_allow_html=True)

    st.markdown('<div class="chat-widget">', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="widget-header">
            <div class="widget-logo">📘</div>
            <p class="widget-title">{APP_TITLE}</p>
        </div>
        <div class="widget-body">
        """,
        unsafe_allow_html=True,
    )

    try:
        chain, retriever = get_qa_chain()
    except FileNotFoundError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error(f"Failed to start: {e}")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.markdown('<div class="new-chat-wrap">', unsafe_allow_html=True)
    if st.button("New chat"):
        st.session_state.messages = []
        st.session_state.pop("pending_question", None)
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    if not st.session_state.messages:
        st.markdown(
            f"""
            <div class="bot-label">{BOT_NAME}</div>
            <div class="bubble-bot">
                Welcome to {APP_TITLE} Chat!<br>
                Ask anything about company policies, leave, dress code, and more.
            </div>
            <div class="pill-hint"><span>Click a topic below to start</span></div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="suggestion-btn">', unsafe_allow_html=True)
        for i, suggestion in enumerate(SUGGESTIONS):
            if st.button(suggestion, key=f"sug_{i}", use_container_width=True):
                st.session_state["pending_question"] = suggestion
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                render_user_message(msg["content"])
            else:
                render_bot_message(msg["content"], msg.get("sources"))

    st.markdown("</div></div>", unsafe_allow_html=True)

    pending = st.session_state.pop("pending_question", None)
    prompt = pending or st.chat_input("Type your message and hit 'Enter'")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.spinner(""):
            try:
                answer = chain.invoke(prompt)
                docs = retriever.invoke(prompt)
                sources = [d.page_content for d in docs]
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as e:
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"Sorry, something went wrong: {e}"}
                )
        st.rerun()


if __name__ == "__main__":
    main()
