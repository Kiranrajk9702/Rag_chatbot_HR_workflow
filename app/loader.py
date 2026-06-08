from langchain_community.document_loaders import PyPDFLoader


def load_pdf():
    pdf_path = "data/Employee-Handbook.pdf"

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    return documents