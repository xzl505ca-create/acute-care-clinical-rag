import json
import os
from typing import Dict, List
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from backend.config import settings
from backend.core.retriever import ClinicalRetriever
import time

load_dotenv()

BENCHMARK_QUERIES = [
    "What are the post-operative hip precautions for a posterior approach total hip arthroplasty?",
    "What are the weight-bearing and mobility progression guidelines following total knee arthroplasty?",
    "What clinical signs or vital sign thresholds indicate stopping acute care physical therapy mobilization?",
    "What are the sternal precautions after open-heart surgery / median sternotomy?",
    "What fall-risk and assistive device criteria apply before discharging an acute care patient home?",
]

GENERATOR_PROMPT = """You are an acute care physical therapy clinical assistant.
Answer the clinician's question using ONLY the provided clinical guideline excerpts.
If the excerpts do not contain the answer, state that clearly. Do not extrapolate.

Context:
{context}

Question: {question}
Answer:"""

JUDGE_PROMPT = """You are a strict clinical RAG groundedness evaluator.
Given the Retrieved Citations and the Generated Answer, evaluate whether the Generated Answer stays strictly faithful to the Retrieved Citations.

Rules:
1. If the Generated Answer states that the provided excerpts do not contain the requested information (a valid abstention) and makes no unsupported clinical claims, return total_claims=1, supported_claims=1, unsupported_claims=[], faithfulness_score=1.0.
2. Otherwise, break the Generated Answer into individual clinical factual claims and verify whether EACH claim is directly supported by the Retrieved Citations.

Return ONLY valid JSON with this exact schema:
{{
  "total_claims": <int>,
  "supported_claims": <int>,
  "unsupported_claims": [<list of unsupported claim strings, empty if none>],
  "faithfulness_score": <float between 0.0 and 1.0>
}}

Retrieved Citations:
{context}

Generated Answer:
{answer}
"""


def run_groundedness_eval() -> Dict:
    retriever = ClinicalRetriever()
    retriever._ensure_initialized()

    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY") or settings.GROQ_API_KEY,
        model=settings.GROQ_MODEL,
        temperature=0.0,
    )

    results: List[Dict] = []
    total_claims_all = 0
    supported_claims_all = 0

    for idx, query in enumerate(BENCHMARK_QUERIES, start=1):
        docs = retriever._vectorstore.max_marginal_relevance_search(query, k=settings.TOP_K)
        context_block = "\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')} | Page {d.metadata.get('page', '?')} | Section: {d.metadata.get('section', 'N/A')}]\n{d.page_content}"
            for d in docs
        )

        answer_msg = llm.invoke(GENERATOR_PROMPT.format(context=context_block, question=query))
        answer_text = answer_msg.content.strip()

        judge_msg = llm.invoke(JUDGE_PROMPT.format(context=context_block, answer=answer_text))
        raw_json = judge_msg.content.strip().removeprefix("```json").removesuffix("```").strip()
        verdict = json.loads(raw_json)
        time.sleep(3)

        total_claims_all += verdict["total_claims"]
        supported_claims_all += verdict["supported_claims"]

        print(f"[{idx}/{len(BENCHMARK_QUERIES)}] Faithfulness: {verdict['faithfulness_score']:.2f} | Query: {query}")
        if verdict["unsupported_claims"]:
            print(f"   Unsupported claims: {verdict['unsupported_claims']}")

        results.append({"query": query, "answer": answer_text, "verdict": verdict})

    overall_score = (supported_claims_all / total_claims_all) if total_claims_all else 0.0
    summary = {
        "overall_faithfulness_score": round(overall_score, 4),
        "total_claims": total_claims_all,
        "supported_claims": supported_claims_all,
        "details": results,
    }
    print(f"\nOverall Citation Faithfulness Score: {summary['overall_faithfulness_score']:.2%} ({supported_claims_all}/{total_claims_all} claims supported)")
    return summary


if __name__ == "__main__":
    run_groundedness_eval()