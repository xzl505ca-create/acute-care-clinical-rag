import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_and_chunk_protocols(data_dir: str = "./protocols_data"):
    """
    Loads PDF guidelines from a local directory and chunks them
    into semantic blocks for vector embedding.
    """
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"Directory '{data_dir}' created. Please drop your PDF clinical guidelines here.")
        return []

    # Load PDFs from directory
    loader = PyPDFDirectoryLoader(data_dir)
    raw_documents = loader.load()
    print(f"Loaded {len(raw_documents)} raw document pages from {data_dir}.")
    # Initialize text splitter optimized for structured medical text
    # Overlap ensures context isn't lost across sentence boundaries
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    chunked_docs = text_splitter.split_documents(raw_documents)
    print(f"Successfully split into {len(chunked_docs)} semantic chunks.")

    return chunked_docs


if __name__ == "__main__":
    chunks = load_and_chunk_protocols()
    if chunks:
        print(f"Sample Chunk Preview: \n{chunks[0].page_content[:300]}...")