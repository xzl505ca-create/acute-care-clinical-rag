from typing import List, AsyncGenerator
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.config import settings
from backend.schemas import SourceEvidence

TEMPLATE = """You are an expert physical therapy and clinical compliance assistant. 
Answer the question strictly and solely based on the following retrieved evidence-based guidelines. 
If the answer cannot be found in the provided text, state clearly: "I cannot find the answer in the provided clinical guidelines." Do not guess or hallucinate.

Retrieved Guidelines:
{context}

Question: {user_query}

Grounded Clinical Answer:"""

class ClinicalGenerator:
    def __init__(self):
        self.prompt = ChatPromptTemplate.from_template(TEMPLATE)
        self.output_parser = StrOutputParser()
        self.llm = self._init_llm()
        self.chain = self.prompt | self.llm | self.output_parser

    def _init_llm(self):
        provider = settings.LLM_PROVIDER.lower()
        if provider == "ollama":
            from langchain_community.llms import Ollama
            return Ollama(
                model=settings.OLLAMA_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0
            )
        elif provider == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(
                model_name=settings.GROQ_MODEL,
                temperature=0,
                groq_api_key=settings.GROQ_API_KEY
            )
        elif provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model_name="gpt-4o-mini",
                temperature=0,
                openai_api_key=settings.OPENAI_API_KEY
            )
        elif provider == "vllm":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                base_url=settings.VLLM_BASE_URL,
                api_key="EMPTY",
                model_name=settings.VLLM_MODEL,
                temperature=0
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

    def generate(self, query: str, evidence: List[SourceEvidence]) -> str:
        context_text = "\n\n".join(e.page_content for e in evidence)
        return self.chain.invoke({"context": context_text, "user_query": query})

    async def generate_stream(self, query: str, evidence: List[SourceEvidence]) -> AsyncGenerator[str, None]:
        context_text = "\n\n".join(e.page_content for e in evidence)
        async for chunk in self.chain.astream({"context": context_text, "user_query": query}):
            if chunk:
                yield chunk

clinical_generator = ClinicalGenerator()