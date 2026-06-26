import os
import tempfile
import uuid

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from data_loader import load_and_chunk_pdf, embed_texts
from qdrant_db import QdrantStorage

load_dotenv()

CHAT_MODEL = "gpt-4o-mini"
TOP_K = 5  # how many chunks we retrieve per question

st.set_page_config(page_title="Ask your documents", page_icon="🌿", layout="centered")

# ── A calm, soft visual layer ─────────────────────────────────────────
st.markdown(
    """
    <style>
      .block-container { padding-top: 3rem; max-width: 760px; }
      h1, h2, h3 { letter-spacing: -0.01em; font-weight: 650; }

      /* gentle rounded buttons */
      .stButton > button {
          border-radius: 12px;
          border: 1px solid #DDE3DC;
          padding: 0.5rem 1.1rem;
          font-weight: 550;
          transition: all .18s ease;
      }
      .stButton > button:hover {
          border-color: #7C9885;
          transform: translateY(-1px);
          box-shadow: 0 4px 14px rgba(124,152,133,.18);
      }

      /* soft cards */
      div[data-testid="stVerticalBlockBorderWrapper"] {
          border-radius: 16px !important;
          border: 1px solid #EAE7DD !important;
          box-shadow: 0 1px 3px rgba(60,65,64,.04);
      }

      /* inputs */
      .stTextInput input, .stTextArea textarea {
          border-radius: 12px;
      }

      /* quieter expander */
      details { border-radius: 12px !important; }

      .answer-card {
          background: #FFFFFF;
          border: 1px solid #EAE7DD;
          border-radius: 16px;
          padding: 1.4rem 1.6rem;
          margin-bottom: 1rem;
          box-shadow: 0 1px 3px rgba(60,65,64,.04);
          line-height: 1.7;
      }
      .q-label {
          color: #7C9885;
          font-size: .82rem;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: .06em;
          margin-bottom: .3rem;
      }
      .src-pill {
          display: inline-block;
          background: #F2F0E9;
          color: #6B7770;
          border-radius: 999px;
          padding: .2rem .7rem;
          font-size: .78rem;
          margin: .15rem .25rem 0 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_clients():
    return OpenAI(), QdrantStorage()


client, store = get_clients()


def ingest_pdf(pdf_path: str, source_id: str) -> int:
    chunks = load_and_chunk_pdf(pdf_path)
    if not chunks:
        return 0
    vecs = embed_texts(chunks)
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
    payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
    store.upsert(ids, vecs, payloads)
    return len(chunks)


def answer_question(question: str):
    query_vec = embed_texts([question])[0]
    found = store.search(query_vec, TOP_K)
    contexts, sources = found["contexts"], found["sources"]

    if not contexts:
        return "I couldn't find anything relevant yet — try adding a PDF first.", [], []

    context_block = "\n\n".join(f"- {c}" for c in contexts)
    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely using the content above."
    )

    res = client.chat.completions.create(
        model=CHAT_MODEL,
        max_tokens=1024,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "You answer questions using only the provided context."},
            {"role": "user", "content": user_content},
        ],
    )
    return res.choices[0].message.content.strip(), sources, contexts


# ── Sidebar: a quiet place to add documents ───────────────────────────
with st.sidebar:
    st.markdown("### 🌿 Your library")
    st.caption("Add a document, then ask away on the right.")

    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY is missing from your .env")

    uploaded = st.file_uploader("Drop a PDF here", type="pdf", label_visibility="collapsed")
    source_id = st.text_input("Give it a name", value=uploaded.name if uploaded else "")

    if st.button("Add to library", type="primary", disabled=uploaded is None, use_container_width=True):
        with st.spinner("Reading and remembering…"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name
            try:
                n = ingest_pdf(tmp_path, source_id or uploaded.name)
            finally:
                os.unlink(tmp_path)
        if n:
            st.success(f"Added {n} passages from “{source_id or uploaded.name}”.")
        else:
            st.warning("I couldn't read any text from that PDF.")

    st.divider()
    st.caption("Stored locally in Qdrant · collection `docs`")


# ── Main: ask ─────────────────────────────────────────────────────────
st.title("Ask your documents")
st.caption("A calm little corner for questions about your PDFs.")

if "history" not in st.session_state:
    st.session_state.history = []

with st.container(border=True):
    question = st.text_input(
        "Question",
        placeholder="What is this document about?",
        label_visibility="collapsed",
    )
    ask = st.button("Ask", type="primary", disabled=not question)

if ask:
    with st.spinner("Thinking it over…"):
        answer, sources, contexts = answer_question(question)
    st.session_state.history.insert(0, (question, answer, sources, contexts))

st.write("")

for q, answer, sources, contexts in st.session_state.history:
    src_html = "".join(f"<span class='src-pill'>{s}</span>" for s in sources)
    st.markdown(
        f"""
        <div class="answer-card">
            <div class="q-label">You asked</div>
            <div style="font-weight:600; margin-bottom:.9rem;">{q}</div>
            <div>{answer}</div>
            <div style="margin-top:1rem;">{src_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if contexts:
        with st.expander(f"See the {len(contexts)} passages behind this answer"):
            for i, c in enumerate(contexts, 1):
                st.markdown(f"**{i}.** {c}")
