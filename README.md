# RAG Chatbot — HR Employee Handbook

End-to-end **Retrieval-Augmented Generation (RAG)** chatbot over an employee handbook PDF. Ask HR policy questions and get answers grounded in the document.

## Features

- PDF load → chunk → embed → **Chroma** vector store
- **Sentence Transformers** embeddings (local, free)
- **Groq** LLM (`llama-3.1-8b-instant`) for answers
- **Streamlit** web UI (blue/white chat widget)
- Source chunks visible per answer

## Project structure

```
├── app.py              # Streamlit UI
├── main.py             # CLI: build index, test retrieval, test Q&A
├── app/
│   ├── loader.py       # PDF loading
│   ├── splitter.py     # Text chunking
│   ├── vector_store.py # Chroma + embeddings
│   ├── retriever.py    # Similarity search
│   └── qa.py           # RAG chain (Groq / Ollama / OpenAI / Anthropic)
├── data/               # Place Employee-Handbook.pdf here
├── chroma_db/          # Generated locally (not in git)
└── .env                # API keys (not in git)
```

## Setup

1. **Clone**

   ```bash
   git clone https://github.com/Kiranrajk9702/Rag_chatbot_HR_workflow.git
   cd Rag_chatbot_HR_workflow
   ```

2. **Python 3.11+** and virtual env

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   pip install -r requirements.txt
   ```

3. **Environment**

   Copy `.env.example` to `.env` and set:

   ```env
   LLM_PROVIDER=groq
   GROQ_API_KEY=your_key
   GROQ_MODEL=llama-3.1-8b-instant
   ```

   Get a free key: [console.groq.com](https://console.groq.com/keys)

4. **PDF**

   Put `Employee-Handbook.pdf` in `data/`.

5. **Build vector index** (once)

   In `main.py`, call `build_index()` from `main()`, or run your pipeline until `chroma_db/` exists.

6. **Run web app**

   ```bash
   streamlit run app.py
   ```

## CLI commands

```bash
python main.py          # runs test_qa() by default
streamlit run app.py    # web chat
```

## Tech stack

| Layer | Tool |
|--------|------|
| PDF | LangChain + PyPDF |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector DB | Chroma |
| LLM | Groq (default) |
| UI | Streamlit |

## License

MIT (or your choice)
