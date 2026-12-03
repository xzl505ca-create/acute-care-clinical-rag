import json
import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "https://acute-care-clinical-rag.onrender.com")
STREAM_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/api/v1/query/stream"

st.set_page_config(page_title="Acute Care Clinical RAG", page_icon="🩺", layout="wide")
st.title("🩺 Acute Care Clinical Practice Guideline Assistant")
st.caption("Evidence-grounded clinical decision support powered by FastAPI, ChromaDB MMR & Groq")

with st.sidebar:
    st.subheader("System Status")
    st.markdown(f"**Backend:** `{API_BASE_URL}`")
    st.info("Note: Free-tier backend instances spin down after 15 minutes of inactivity. The first query after idle may take ~60 seconds to wake up.")
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

def render_citations(citations: list):
    if not citations:
        return
    with st.expander(f"📚 Retrieved Clinical Evidence ({len(citations)} chunks)", expanded=False):
        for i, item in enumerate(citations, 1):
            meta = item.get("metadata", {})
            source = os.path.basename(item.get("source_file", "Unknown"))
            page = meta.get("page_label", meta.get("page", "?"))
            st.markdown(f"**[{i}] {source}** (Page {page})")
            st.caption(item.get("page_content", "").strip())

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            render_citations(msg["citations"])

if prompt := st.chat_input("Ask an acute care PT protocol question (e.g., posterior THA precautions)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        citations_holder = []

        def sse_token_generator():
            current_event = None
            with requests.post(
                STREAM_ENDPOINT,
                json={"query": prompt},
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    if raw_line.startswith("event:"):
                        current_event = raw_line.split(":", 1)[1].strip()
                    elif raw_line.startswith("data:"):
                        payload = json.loads(raw_line.split(":", 1)[1].strip())
                        if current_event == "metadata":
                            citations_holder.extend(payload.get("citations", []))
                        elif current_event == "token":
                            token = payload.get("token", "")
                            if token:
                                yield token
                        elif current_event == "done":
                            break

        try:
            with st.spinner("Retrieving guidelines & connecting to backend..."):
                full_response = st.write_stream(sse_token_generator())
            render_citations(citations_holder)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                    "citations": citations_holder,
                }
            )
        except requests.exceptions.RequestException as exc:
            st.error(f"Backend request failed: {exc}")