from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total Chunks: {len(chunks)}")
    print("\nFirst Chunk Preview:\n")
    print(chunks[0].page_content)

    return chunks
