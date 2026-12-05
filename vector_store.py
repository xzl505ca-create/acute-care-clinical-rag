import os
import re
from typing import List
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_chroma import Chroma

DATA_DIR = "./protocols_data"
CHROMA_DIR = "./chroma_db"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Matches common clinical guideline section headers:
# e.g., "1. Precautions", "POST-OPERATIVE PRECAUTIONS", or "Weight-Bearing Status:"
SECTION_HEADER_PATTERN = re.compile(
    r"^(?:(?:\d+\.)+\s+[A-Z][^\n]{2,80}|[A-Z][A-Z\s/\-()]{4,80}|[A-Z][A-Za-z\s/\-()]{2,60}:)$"
)


def split_page_by_sections(doc: Document) -> List[Document]:
    """
    Splits a PDF page into structure-aware section blocks before character-level splitting,
    preserving the active clinical guideline section header in metadata['section'].
    """
    lines = doc.page_content.splitlines()
    sections: List[Document] = []
    current_section = "General Protocol Overview"
    buffer: List[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped and SECTION_HEADER_PATTERN.match(stripped):
            if buffer:
                section_text = "\n".join(buffer).strip()
                if section_text:
                    meta = {**doc.metadata, "section": current_section}
                    sections.append(Document(page_content=section_text, metadata=meta))
                buffer = []
            current_section = stripped.rstrip(":")
        else:
            buffer.append(line)

    if buffer:
        section_text = "\n".join(buffer).strip()
        if section_text:
            meta = {**doc.metadata, "section": current_section}
            sections.append(Document(page_content=section_text, metadata=meta))

    return sections


def load_and_chunk_protocols(data_dir: str = DATA_DIR) -> List[Document]:
    loader = PyPDFDirectoryLoader(data_dir)
    raw_docs = loader.load()
    print(f"Loaded {len(raw_docs)} raw document pages from {data_dir}.")

    # 1. Partition pages along clinical guideline section boundaries
    section_docs: List[Document] = []
    for doc in raw_docs:
        section_docs.extend(split_page_by_sections(doc))

    # 2. Split within each section using structural separators
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n• ", "\n- ", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(section_docs)

    # 3. Prefix each chunk with its parent section so embeddings & LLM retain section context
    for chunk in chunks:
        section_label = chunk.metadata.get("section", "General Protocol Overview")
        if not chunk.page_content.startswith(f"[Section: {section_label}]"):
            chunk.page_content = f"[Section: {section_label}]\n{chunk.page_content}"

    print(f"Successfully split into {len(chunks)} structure-aware semantic chunks.")
    return chunks


def build_vector_store():
    chunks = load_and_chunk_protocols()
    print(f"Loading local ONNX embedding model ({EMBEDDING_MODEL})...")
    embeddings = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL)

    print("Embedding chunks and building Chroma vector store...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    count = vectorstore._collection.count()
    print(f"Vector store successfully created! Total vectors stored: {count}")


if __name__ == "__main__":
    build_vector_store()