"""
Knowledge Assistant — Streamlit Prototype
Sattva take-home assignment

RAG pipeline:
  1. Documents are split into overlapping text chunks
  2. Each chunk is embedded with sentence-transformer (all-MiniLM-L6-v2)
  3. Embeddings are stored in a FAISS vector index (in-memory)
  4. On query: embed the question → nearest-neighbour search → retrieve top-5 chunks
  5. Pass those chunks as context to Gemini 2.5 Flash → grounded answer with citations

Gemini API key is loaded from a .env file (GEMINI_API_KEY).
"""

import os
import time
import uuid
from pathlib import Path

import numpy as np
import faiss
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai


# ── Load environment variables ─────────────────────────────────────────────────

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
gemini_client  = (
    genai.Client(
        api_key=GEMINI_API_KEY,
        http_options={"api_version": "v1alpha"},
    )
    if GEMINI_API_KEY else None
)


# ── Config ─────────────────────────────────────────────────────────────────────

EMBED_MODEL  = "all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.5-flash-preview-04-17"   # free tier: 5 RPM, 250K TPM
CHUNK_SIZE   = 400
OVERLAP      = 80
TOP_K        = 5
SAMPLE_DIR   = Path(__file__).parent / "sample_docs"


# ── Page setup ─────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="KnowledgeBase AI",
    page_icon="🧠",
    layout="wide",
)


# ── Load embedding model (cached across reruns) ────────────────────────────────

@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)

embedder  = load_embedder()
EMBED_DIM = embedder.get_sentence_embedding_dimension()


# ── Session state ──────────────────────────────────────────────────────────────

if "index" not in st.session_state:
    st.session_state.index = faiss.IndexFlatIP(EMBED_DIM)

if "chunks" not in st.session_state:
    st.session_state.chunks = []        # [{doc_name, chunk_idx, text}]

if "docs" not in st.session_state:
    st.session_state.docs = []          # [{id, name, num_chunks}]

if "history" not in st.session_state:
    st.session_state.history = []       # [{role, content, sources}]

if "samples_loaded" not in st.session_state:
    st.session_state.samples_loaded = False


# ── RAG functions ──────────────────────────────────────────────────────────────

def split_chunks(text: str) -> list[str]:
    result, i = [], 0
    while i < len(text):
        chunk = text[i : i + CHUNK_SIZE].strip()
        if len(chunk) > 40:
            result.append(chunk)
        i += CHUNK_SIZE - OVERLAP
    return result


def embed(texts: list[str]) -> np.ndarray:
    vecs = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    faiss.normalize_L2(vecs)
    return vecs.astype(np.float32)


def add_to_index(text: str, doc_name: str) -> int:
    chunks = split_chunks(text)
    if not chunks:
        return 0
    vectors = embed(chunks)
    for i, chunk in enumerate(chunks):
        st.session_state.chunks.append({"doc_name": doc_name, "chunk_idx": i, "text": chunk})
    st.session_state.index.add(vectors)
    return len(chunks)


def retrieve(query: str) -> list[dict]:
    idx = st.session_state.index
    if idx.ntotal == 0:
        return []
    q_vec = embed([query])
    k     = min(TOP_K, idx.ntotal)
    scores, ids = idx.search(q_vec, k)
    results = []
    for score, i in zip(scores[0], ids[0]):
        if i < 0:
            continue
        chunk = dict(st.session_state.chunks[i])
        chunk["score"] = float(score)
        results.append(chunk)
    return results


def ask_gemini(query: str, chunks: list[dict]) -> str:
    if not chunks:
        return "❌ No relevant content found. Try uploading more documents or rephrasing."

    context = "\n\n---\n\n".join(
        f"[Source {i} | {c['doc_name']} | {c['score']:.0%} match]\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    )

    if not gemini_client:
        top = chunks[0]
        return (
            f"**`{top['doc_name']}`** ({top['score']:.0%} relevance)\n\n"
            f"{top['text'][:600]}"
            f"\n\n---\n*Add `GEMINI_API_KEY` to `.env` for AI-synthesised answers.*"
        )

    prompt = f"""You are a helpful internal knowledge assistant for a tech company.
Answer the question using ONLY the context provided below.
If the context does not contain enough information, say so clearly — do not make anything up.
Mention which source document your answer comes from.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"⚠️ Gemini error: {e}\n\nFalling back to top result:\n\n{chunks[0]['text']}"


def load_samples():
    if not SAMPLE_DIR.exists():
        return
    for f in sorted(SAMPLE_DIR.glob("*.txt")):
        if any(d["name"] == f.name for d in st.session_state.docs):
            continue
        text = f.read_text(encoding="utf-8")
        n    = add_to_index(text, f.name)
        st.session_state.docs.append({"id": str(uuid.uuid4()), "name": f.name, "num_chunks": n})
    st.session_state.samples_loaded = True


if not st.session_state.samples_loaded:
    load_samples()


# ── Minimal CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  .user-bubble {
    background: #2563eb; color: white;
    padding: 10px 14px; border-radius: 16px 16px 4px 16px;
    margin: 6px 0 6px 20%; font-size: .93rem;
  }
  .bot-bubble {
    background: #1e293b; color: #e2e8f0;
    padding: 12px 16px; border-radius: 16px 16px 16px 4px;
    margin: 6px 20% 6px 0; font-size: .93rem;
    border-left: 3px solid #3b82f6;
  }
  .src-card {
    background: #0f172a; border: 1px solid #1e3a5f;
    border-radius: 8px; padding: 10px 14px;
    margin-top: 6px; font-size: .82rem; color: #94a3b8;
  }
  footer, #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Layout ─────────────────────────────────────────────────────────────────────

left, right = st.columns([3, 1], gap="large")


# ════════ SIDEBAR ══════════════════════════════════════════════════════════════
with right:
    st.markdown("### 🧠 KnowledgeBase AI")
    st.caption("RAG · sentence-transformers · Gemini 2.5 Flash")
    st.divider()

    if gemini_client:
        st.success("🟢 Gemini 2.5 Flash active")
    else:
        st.warning("🟡 No API key found  \nAdd `GEMINI_API_KEY` to `.env`")

    st.divider()

    c1, c2 = st.columns(2)
    c1.metric("Docs",   len(st.session_state.docs))
    c2.metric("Chunks", st.session_state.index.ntotal)

    st.divider()

    st.markdown("**📎 Upload a document**")
    files = st.file_uploader(
        "Upload", type=["txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if files:
        for f in files:
            if not any(d["name"] == f.name for d in st.session_state.docs):
                text = f.read().decode("utf-8", errors="replace")
                n    = add_to_index(text, f.name)
                st.session_state.docs.append({
                    "id": str(uuid.uuid4()), "name": f.name, "num_chunks": n
                })
                st.success(f"✅ {f.name} → {n} chunks")

    st.divider()

    st.markdown("**Loaded documents**")
    for d in st.session_state.docs:
        st.markdown(
            f"📄 `{d['name']}`  \n"
            f"<small style='color:#64748b'>{d['num_chunks']} chunks</small>",
            unsafe_allow_html=True,
        )


# ════════ MAIN CHAT ════════════════════════════════════════════════════════════
with left:
    st.markdown("## Ask your knowledge base")

    for msg in st.session_state.history:
        if msg["role"] == "user":
            st.markdown(
                f"<div class='user-bubble'>🙋 {msg['content']}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='bot-bubble'>{msg['content']}</div>",
                unsafe_allow_html=True,
            )
            if msg.get("sources"):
                with st.expander(f"📚 Sources ({len(msg['sources'])} chunks retrieved)"):
                    for i, s in enumerate(msg["sources"], 1):
                        st.markdown(
                            f"<div class='src-card'>"
                            f"<b>#{i} {s['doc_name']}</b> — {s['score']:.0%} relevance"
                            f"<br><br>{s['text'][:400]}…"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

    if not st.session_state.history:
        st.markdown("##### Try one of these:")
        suggestions = [
            "What is the remote work policy?",
            "What tools does the team use for deployments?",
            "What went wrong in Q4 2024?",
            "How do I set up my local dev environment?",
            "What are the P0 priorities for Q1 2025?",
        ]
        chip_cols = st.columns(len(suggestions))
        for col, s in zip(chip_cols, suggestions):
            if col.button(s, use_container_width=True):
                st.session_state["prefill"] = s
                st.rerun()

    st.divider()

    prefill = st.session_state.pop("prefill", "")
    query   = st.text_input(
        "Question",
        value=prefill,
        placeholder="e.g. What is our remote work policy?",
        label_visibility="collapsed",
    )

    bcol, hcol = st.columns([1, 4])
    go = bcol.button("🔍 Search", type="primary", use_container_width=True)
    hcol.caption(f"Searching across **{st.session_state.index.ntotal}** indexed chunks")

    if go and query.strip():
        with st.spinner("Searching and generating answer…"):
            t0      = time.time()
            sources = retrieve(query.strip())
            answer  = ask_gemini(query.strip(), sources)
            ms      = int((time.time() - t0) * 1000)

        st.session_state.history.append({"role": "user", "content": query.strip()})
        st.session_state.history.append({
            "role":    "assistant",
            "content": answer + f"\n\n<small style='color:#475569'>⏱ {ms} ms</small>",
            "sources": sources,
        })
        st.rerun()

    if st.session_state.history:
        if st.button("🗑 Clear chat"):
            st.session_state.history = []
            st.rerun()
