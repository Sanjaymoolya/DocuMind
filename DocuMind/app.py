"""
app.py
Streamlit UI for DocuMind — Enterprise Document Intelligence Platform.
Lets a user upload mixed-format documents (PDF, DOCX, TXT), builds a
searchable semantic index over them, and answers natural-language
questions with a supporting citation. Runs fully offline (TF-IDF based
retrieval + re-ranking — no external LLM API required).
"""

import os
import tempfile

import streamlit as st

from ingest import ingest_directory, ingest_file
from search_engine import DocumentIndex

st.set_page_config(page_title="DocuMind", layout="wide")

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_docs")


def build_index_from_paths(paths):
    all_chunks = []
    for p in paths:
        all_chunks.extend(ingest_file(p))
    idx = DocumentIndex()
    idx.build(all_chunks)
    return idx


@st.cache_resource
def get_sample_index():
    chunks = ingest_directory(SAMPLE_DIR)
    idx = DocumentIndex()
    idx.build(chunks)
    return idx


st.title("DocuMind")
st.caption("Enterprise Document Intelligence — semantic search & Q&A over PDF / DOCX / TXT")

with st.sidebar:
    st.header("Documents")
    mode = st.radio("Source", ["Use sample document set", "Upload my own"])

    if mode == "Upload my own":
        uploaded = st.file_uploader(
            "Upload PDF, DOCX, or TXT files", type=["pdf", "docx", "txt"], accept_multiple_files=True
        )
        if uploaded and st.button("Build index"):
            with tempfile.TemporaryDirectory() as tmp:
                paths = []
                for f in uploaded:
                    p = os.path.join(tmp, f.name)
                    with open(p, "wb") as out:
                        out.write(f.getbuffer())
                    paths.append(p)
                with st.spinner("Parsing, chunking, and indexing documents..."):
                    st.session_state["index"] = build_index_from_paths(paths)
                    st.session_state["doc_names"] = sorted({os.path.basename(p) for p in paths})
                st.success(f"Indexed {len(uploaded)} document(s).")
    else:
        st.session_state["index"] = get_sample_index()
        st.session_state["doc_names"] = sorted(
            {c.doc_name for c in st.session_state["index"].chunks}
        )
        st.info("Using bundled sample documents: HR leave policy + product FAQ.")

index: DocumentIndex | None = st.session_state.get("index")

if index and index.is_ready():
    doc_names = st.session_state.get("doc_names", [])
    doc_types = sorted({c.doc_type for c in index.chunks})

    st.subheader("Ask a question")
    col_filter1, col_filter2 = st.columns(2)
    with col_filter1:
        doc_filter = st.selectbox("Filter by document", ["All"] + doc_names)
    with col_filter2:
        type_filter = st.selectbox("Filter by file type", ["All"] + doc_types)

    query = st.text_input(
        "Your question",
        placeholder="e.g. How many days of sick leave do employees get?",
    )

    if query:
        with st.spinner("Searching..."):
            result = index.extractive_answer(query, top_k_chunks=5)

        if result and result["answer"]:
            st.markdown("### Answer")
            st.success(result["answer"])
            st.caption(
                f"Source: **{result['source']['doc_name']}** "
                f"({result['source']['location']}) · confidence {result['confidence']:.2f}"
            )

            with st.expander("Supporting chunks (retrieval + re-ranking detail)"):
                filtered = index.search(
                    query,
                    top_k=5,
                    doc_name_filter=doc_filter,
                    doc_type_filter=type_filter,
                )
                for r in filtered:
                    st.markdown(
                        f"**{r['doc_name']}** — {r['location']} "
                        f"(similarity: {r['similarity']}, re-rank score: {r['rerank_score']})"
                    )
                    st.write(r["text"])
                    st.divider()
        else:
            st.warning("No relevant answer found. Try rephrasing your question.")

    st.subheader("Indexed corpus")
    st.write(f"{len(index.chunks)} chunks across {len(doc_names)} document(s).")
else:
    st.info("Select or upload documents from the sidebar to get started.")
