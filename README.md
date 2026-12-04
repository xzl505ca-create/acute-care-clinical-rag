# 🩺 Acute Care Clinical Practice Guideline RAG Assistant (`clinical-rag-engine`)

An evidence-grounded Retrieval-Augmented Generation (RAG) system built to assist acute care physical therapists with rapid verification of post-operative surgical precautions (e.g., posterior total hip arthroplasty protocols, weight-bearing orders, and mobility milestones) directly from institutional PDF guidelines.

* **Live Frontend UI:** [https://acute-care-clinical-rag.streamlit.app](https://acute-care-clinical-rag.streamlit.app) *(update if you chose a custom subdomain)*
* **Live Backend API:** [https://acute-care-clinical-rag.onrender.com](https://acute-care-clinical-rag.onrender.com)
* **Interactive API Docs (Swagger):** [https://acute-care-clinical-rag.onrender.com/docs](https://acute-care-clinical-rag.onrender.com/docs)

---

## 🏗️ System Architecture

The system uses a decoupled two-tier cloud architecture separating the stateless presentation layer from the stateful vector-search and inference backend:

```text
┌───────────────────────────────────────────────────────────────────┐
│  Frontend Client (Streamlit Community Cloud)                      │
│  • Stateless UI (streamlit_app.py)                                │
│  • Streams real-time SSE tokens & renders verifiable PDF citations │
└─────────────────────────────────┬─────────────────────────────────┘
                                  │ HTTPS POST /api/v1/query/stream
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│  Backend Service (Dockerized FastAPI on Render)                   │
│  • Async Uvicorn + Pydantic validation + lazy store initialization│
│  • Embeddings: ONNX FastEmbed (BAAI/bge-small-en-v1.5, 384-dim)   │
│  • Vector DB: ChromaDB (HNSW index) + MMR diversity search (k=8)  │
│  • LLM Inference: Provider-agnostic (Groq cloud / vLLM / Ollama)  │
└───────────────────────────────────────────────────────────────────┘