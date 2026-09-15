from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def query_clinical_guidelines(question: str):
    # Load the locally persisted vector store
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

    # Perform semantic similarity search across your clinical PDFs
    print(f"\nSearching clinical guidelines for: '{question}'\n" + "="*50)
    results = vectorstore.similarity_search(question, k=3)

    for i, doc in enumerate(results, 1):
        print(f"\n[Match {i}]")
        print(doc.page_content)
        print(f"Source Document: {doc.metadata.get('source', 'Unknown')}")

if __name__ == "__main__":
    # Test query for a core post-op protocol question
    query_clinical_guidelines("What are contraindications for total knee arthroplasty?")