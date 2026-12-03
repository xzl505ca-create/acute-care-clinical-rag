from typing import List, Optional
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from backend.config import settings
from backend.schemas import SourceEvidence
from langchain_community.embeddings import FastEmbedEmbeddings

class ClinicalRetriever:
    def __init__(self):
        self._embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-base-en-v1.5")
        self._vectorstore: Optional[Chroma] = None
        self._retriever = None

    def _ensure_initialized(self):
        if self._vectorstore is None:
            print("⏳ Initializing embedding model and ChromaDB...")
            self._embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
            self._vectorstore = Chroma(
                persist_directory=settings.CHROMA_PERSIST_DIR,
                embedding_function=self._embeddings
            )
            # Use MMR (Maximal Marginal Relevance) for diversity across pages
            # fetch_k: candidate pool size; lambda_mult: balance (0.5 = 50% relevance, 50% diversity)
            self._retriever = self._vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": settings.TOP_K,
                    "fetch_k": 20,
                    "lambda_mult": 0.5
                }
            )
            print("✅ Vector store ready with MMR retrieval.")

    def retrieve(self, query: str) -> List[SourceEvidence]:
        self._ensure_initialized()
        raw_docs = self._retriever.invoke(query)
        evidence_list = []
        seen_contents = set()

        for doc in raw_docs:
            clean_text = doc.page_content.strip()
            if clean_text in seen_contents:
                continue
            seen_contents.add(clean_text)

            source_file = doc.metadata.get("source", "Unknown Guideline")
            evidence_list.append(
                SourceEvidence(
                    source_file=source_file,
                    page_content=doc.page_content,
                    metadata=doc.metadata
                )
            )
        return evidence_list

clinical_retriever = ClinicalRetriever()