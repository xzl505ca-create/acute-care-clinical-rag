from ingest_protocols import load_and_chunk_protocols
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings


def build_vector_database():
    chunks = load_and_chunk_protocols()
    if not chunks:
        print("No chunks found.")
        return

    print("Loading local embedding model...")
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    print("Embedding chunks and building Chroma vector store...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    print(f"Vector store successfully created! Total vectors stored: {vectorstore._collection.count()}")


if __name__ == "__main__":
    build_vector_database()