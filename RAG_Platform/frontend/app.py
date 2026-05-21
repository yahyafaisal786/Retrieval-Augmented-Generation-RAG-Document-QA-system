import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG Q&A", layout="wide")
st.markdown("<h1 style='text-align: center;'>📄 Production RAG Q&A</h1>", unsafe_allow_html=True)

with st.sidebar:
    st.header("🔐 Identity & Session")
    user_id = st.text_input("User ID", value="user-001")
    session_id = st.text_input("Session ID", value="session-001")

    st.header("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process Documents"):
        for f in uploaded_files:
            files = {"file": (f.name, f.getvalue())}
            headers = {"x-user-id": user_id}
            try:
                resp = requests.post(
                    f"{API_BASE}/api/v1/documents/upload",
                    files=files,
                    headers=headers,
                )
                if resp.status_code == 200:
                    st.success(f"✅ {f.name} uploaded")
                else:
                    st.error(f"❌ {f.name}: {resp.text}")
            except Exception as e:
                st.error(f"Error: {e}")

    st.header("📚 My Documents")
    if st.button("Refresh List"):
        try:
            resp = requests.get(
                f"{API_BASE}/api/v1/documents", headers={"x-user-id": user_id}
            )
            if resp.status_code == 200:
                docs = resp.json()
                for d in docs:
                    c1, c2 = st.columns([3, 1])
                    c1.write(f"{d['filename']} ({d['chunk_count']} chunks)")
                    if c2.button("🗑️", key=f"del_{d['document_id']}"):
                        requests.delete(
                            f"{API_BASE}/api/v1/documents/{d['document_id']}",
                            headers={"x-user-id": user_id},
                        )
                        st.rerun()
            else:
                st.error("Failed to fetch documents")
        except Exception as e:
            st.error(str(e))

    if st.button("Clear Chat"):
        try:
            requests.post(
                f"{API_BASE}/api/v1/chat/clear",
                data={"session_id": session_id},
                headers={"x-user-id": user_id},
            )
        except Exception:
            pass
        st.session_state.messages = []
        st.rerun()

st.subheader("💬 Chat with your documents")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.caption(
                        f"**{s['document_name']}** (chunk {s.get('chunk_index', 'N/A')})"
                    )
                    st.write(s["content_preview"])

if question := st.chat_input("Ask a question..."):
    st.session_state.messages.append(
        {"role": "user", "content": question, "sources": []}
    )
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            payload = {
                "user_id": user_id,
                "session_id": session_id,
                "question": question,
                "top_k": 5,
            }
            try:
                resp = requests.post(
                    f"{API_BASE}/api/v1/chat/ask",
                    json=payload,
                    headers={"x-user-id": user_id},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data["answer"]
                    st.markdown(answer)
                    if data.get("sources"):
                        with st.expander("🔍 Retrieved Sources"):
                            for s in data["sources"]:
                                st.markdown(
                                    f"**{s['document_name']}** | Chunk {s.get('chunk_index', 'N/A')}"
                                )
                                st.caption(s["content_preview"])
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": data.get("sources", []),
                        }
                    )
                else:
                    st.error(f"Error: {resp.text}")
            except Exception as e:
                st.error(f"Connection error: {e}")