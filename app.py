import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Page configuration
st.set_page_config(page_title="Acute Care Clinical RAG Assistant", layout="centered")

st.title("🏥 Acute Care Clinical Practice Guideline Assistant")
st.markdown("Query evidence-based post-operative rehab protocols (TKA, THA, Open Heart, Stroke) instantly.")


# Initialize embedding model and vector store (cached so it loads only once)
@st.cache_resource
def load_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)


vectorstore = load_vector_store()

# User input text box
user_query = st.text_input("Enter a clinical protocol question:",
                           placeholder="e.g., What are the weight-bearing precautions for total knee arthroplasty?")

if user_query:
    with st.spinner("Searching clinical guidelines..."):
        # Retrieve top 3 matching chunks
        results = vectorstore.similarity_search(user_query, k=3)

        st.subheader("📋 Retrieved Evidence & Protocol Guidelines")

        for i, doc in enumerate(results, 1):
            with st.expander(f"Source Match {i} (File: {doc.metadata.get('source', 'Unknown')})"):
                st.write(doc.page_content)