from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import json
from backend.config import settings
from backend.schemas import QueryRequest, QueryResponse
from backend.core.retriever import clinical_retriever
from backend.core.generator import clinical_generator

app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    description="Production REST API for Evidence-Based Acute Care Clinical Practice Protocols."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz", tags=["System"])
def health_check():
    return {"status": "healthy", "service": settings.PROJECT_NAME}


@app.post("/api/v1/query", response_model=QueryResponse, tags=["RAG"])
def query_clinical_guidelines(payload: QueryRequest):
    try:
        citations = clinical_retriever.retrieve(payload.query)
        answer = clinical_generator.generate(payload.query, citations)
        return QueryResponse(
            query=payload.query,
            grounded_answer=answer,
            citations=citations
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/query/stream", tags=["RAG"])
async def query_stream_endpoint(payload: QueryRequest):
    """Streams response chunks via Server-Sent Events (SSE)."""
    citations = clinical_retriever.retrieve(payload.query)

    async def event_generator():
        metadata = {
            "citations": [c.model_dump() for c in citations]
        }
        yield f"event: metadata\ndata: {json.dumps(metadata)}\n\n"

        async for token in clinical_generator.generate_stream(payload.query, citations):
            yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"

        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)