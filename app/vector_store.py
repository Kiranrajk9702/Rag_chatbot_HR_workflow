from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

PERSIST_DIR = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_vector_store():
    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=_embeddings(),
    )


def create_vector_store(chunks):
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings(),
        persist_directory=PERSIST_DIR,
    )

    print("Vector Database Created Successfully!")

    return vector_store
