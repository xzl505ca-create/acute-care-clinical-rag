import streamlit as st
import requests
import json

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Acute Care Clinical RAG", layout="centered")

st.title("🏥 Acute Care Clinical Practice Guideline Assistant")
st.caption("Backed by FastAPI & Server-Sent Events (SSE) Streaming")

# 1. Check Backend Connectivity
try:
    health_resp = requests.get(f"{API_BASE_URL}/healthz", timeout=2)
    backend_online = health_resp.status_code == 200
except Exception:
    backend_online = False

if not backend_online:
    st.error("⚠️ Backend API is offline. Make sure Uvicorn is running on port 8000.")
    st.stop()

# 2. Preset Demo Questions (Frictionless testing)
st.write("**Quick Demo Prompts:**")
col1, col2 = st.columns(2)
preset_query = None

if col1.button("🦵 TKA Weight-Bearing Precautions"):
    preset_query = "What are the weight-bearing precautions for total knee arthroplasty?"
if col2.button("🫀 Sternal Precautions (Open Heart)"):
    preset_query = "What are the sternal precautions following open heart surgery?"

user_query = st.text_input(
    "Enter a clinical protocol question:",
    value=preset_query if preset_query else "",
    placeholder="e.g., What are the mobilization guidelines after stroke?"
)

if st.button("Submit Query", type="primary") or preset_query:
    if not user_query.strip():
        st.warning("Please enter a valid query.")
        st.stop()

    st.subheader("💡 Grounded Clinical Answer")
    answer_placeholder = st.empty()
    citations_placeholder = st.empty()
    accumulated_text = ""
    citations = []

    # Stream the response via POST /api/v1/query/stream
    try:
        with requests.post(
            f"{API_BASE_URL}/api/v1/query/stream",
            json={"query": user_query},
            stream=True,
            headers={"Content-Type": "application/json"}
        ) as response:
            if response.status_code != 200:
                st.error(f"API Error ({response.status_code}): {response.text}")
                st.stop()

            current_event = None
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if line.startswith("event:"):
                    current_event = line.replace("event:", "").strip()
                elif line.startswith("data:"):
                    raw_data = line.replace("data:", "").strip()
                    try:
                        payload = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue

                    if current_event == "metadata":
                        citations = payload.get("citations", [])
                    elif current_event == "token":
                        accumulated_text += payload.get("token", "")
                        answer_placeholder.markdown(accumulated_text + "▌")
                    elif current_event == "done":
                        break

            # Remove typing cursor when stream finishes
            answer_placeholder.markdown(accumulated_text)

        # Render Evidence Sources in Collapsible Expanders
        if citations:
            st.divider()
            st.subheader("📋 Supporting Clinical Evidence")
            for idx, cite in enumerate(citations, 1):
                src = cite.get("source_file", "Unknown")
                page = cite.get("metadata", {}).get("page_label", cite.get("metadata", {}).get("page", "?"))
                with st.expander(f"Citation {idx}: {src} (Page {page})"):
                    st.write(cite.get("page_content", ""))

    except Exception as e:
        st.error(f"Failed to communicate with streaming endpoint: {e}")