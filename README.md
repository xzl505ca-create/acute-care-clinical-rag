# 🏥 Acute Care Clinical Practice Guideline Assistant

An AI-powered Retrieval-Augmented Generation (RAG) web application designed to provide acute care physical therapists and clinicians with instant, evidence-based answers extracted directly from complex post-operative and critical care protocols (Total Knee Arthroplasty, Total Hip Arthroplasty, Open-Heart/CABG, and Stroke rehabilitation).

---

## 🚀 Key Features

*   **Domain-Specific RAG Pipeline:** Ingests unstructured clinical PDF guidelines and breaks them down into context-aware semantic chunks.
*   **Local Vector Database:** Utilizes **ChromaDB** for fast, local similarity search without relying on external cloud vector storage.
*   **Open-Source Embeddings:** Powered by HuggingFace (`sentence-transformers/all-mpnet-base-v2`) to run offline and free of cost.
*   **Interactive Web UI:** Built with **Streamlit** to give clinicians a clean, reactive chat interface with source document citations.

---

## 🏗️ System Architecture & Data Flow

```text
[Clinical PDF Protocols] 
       ↓ (LangChain PyPDFLoader)
[Text Chunking (RecursiveCharacterTextSplitter)]
       ↓ (HuggingFace Embeddings Model)
[ChromaDB Vector Store (Persistent Local Storage)]
       ↓ (Semantic Similarity Search)
[Streamlit Interactive UI (Query & Source Verification)]