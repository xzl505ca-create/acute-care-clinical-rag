from pydantic import BaseModel, Field
from typing import List, Dict, Any

class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        description="Clinical question to evaluate",
        example="What are the weight-bearing precautions for total knee arthroplasty?"
    )

class SourceEvidence(BaseModel):
    source_file: str
    page_content: str
    metadata: Dict[str, Any] = {}

class QueryResponse(BaseModel):
    query: str
    grounded_answer: str
    citations: List[SourceEvidence]