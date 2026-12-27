import csv
import os
import time
from datetime import datetime
from typing import Any

import faiss
import fitz  # PyMuPDF
import numpy as np
import psutil
import requests
import streamlit as st
from sentence_transformers import SentenceTransformer

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
PREFERRED_MODELS = ["llama3.2:3b", "qwen2.5:3b", "phi3:mini"]


@st.cache_resource
def load_embedder() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


def get_ollama_models() -> tuple[bool, list[str], str]:
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        names = [
            m.get("name", "")
            for m in payload.get("models", [])
            if m.get("name")
        ]
        return True, names, ""
    except Exception as exc:
        return False, [], str(exc)


def get_ollama_ps_summary() -> str:
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/ps", timeout=3)
        if not resp.ok:
            return "unavailable"
        models = resp.json().get("models", [])
        if not models:
            return "none loaded"
        parts = []
        for m in models:
            name = m.get("name", "model")
            vram_mb = m.get("size_vram", 0) / (1024 * 1024)
            parts.append(f"{name} ({vram_mb:.0f} MB)")
        return ", ".join(parts)
    except Exception:
        return "unavailable"


def extract_chunks(pdf_path: str, chunk_size: int = 700, overlap: int = 120) -> list[dict[str, Any]]:
    doc = fitz.open(pdf_path)
    try:
        if len(doc) == 0:
            raise ValueError("PDF has 0 pages.")
        chunks: list[dict[str, Any]] = []
        step = max(1, chunk_size - overlap)
        for page_idx in range(len(doc)):
            text = " ".join(doc[page_idx].get_text("text").split())
            if not text:
                continue
            start = 0
            while start < len(text):
                piece = text[start : start + chunk_size]
                chunks.append({"page": page_idx + 1, "text": piece})
                start += step
        if not chunks:
            raise ValueError("No extractable text found in PDF.")
        return chunks
    finally:
        doc.close()


@st.cache_resource(show_spinner="Indexing PDF with FAISS...")
def build_index(pdf_path: str, chunk_size: int, overlap: int):
    embedder = load_embedder()
    chunks = extract_chunks(pdf_path, chunk_size=chunk_size, overlap=overlap)
    texts = [c["text"] for c in chunks]
    emb = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    emb = np.asarray(emb, dtype="float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index, chunks


def ask_ollama(model: str, prompt: str) -> tuple[str, str]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    resp = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=180)
    if resp.status_code == 404:
        chat_resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=180,
        )
        if not chat_resp.ok:
            raise RuntimeError(f"Ollama /api/chat {chat_resp.status_code}: {chat_resp.text}")
        data = chat_resp.json()
        text = (data.get("message", {}).get("content") or data.get("error") or "").strip()
        return text, "/api/chat"

    if not resp.ok:
        raise RuntimeError(f"Ollama /api/generate {resp.status_code}: {resp.text}")

    data = resp.json()
    text = (data.get("response") or data.get("error") or "").strip()
    return text, "/api/generate"


def answer_question(
    question: str,
    model: str,
    index,
    chunks: list[dict[str, Any]],
    top_k: int,
    score_threshold: float,
) -> dict[str, Any]:
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    embedder = load_embedder()

    t0 = time.perf_counter()
    q_emb = embedder.encode([question], normalize_embeddings=True)
    scores, idxs = index.search(np.asarray(q_emb, dtype="float32"), top_k)

    retrieved = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx != -1 and float(score) >= score_threshold:
            retrieved.append((float(score), chunks[idx]))

    if not retrieved:
        latency_s = time.perf_counter() - t0
        return {
            "status": "abstained",
            "answer": "NOT_IN_DOCUMENT (no passage met the similarity threshold).",
            "latency_s": latency_s,
            "rss_before_mb": rss_before_mb,
            "rss_after_mb": proc.memory_info().rss / (1024 * 1024),
            "endpoint": "none",
            "sources": [],
        }

    context_block = "\n\n".join(
        f"[Page {item['page']} | score={score:.2f}] {item['text']}"
        for score, item in retrieved
    )
    prompt = (
        "Answer ONLY using the passages below. Cite the exact page number(s) in brackets. "
        "If the passages do not contain the answer, reply exactly: NOT_IN_DOCUMENT.\n\n"
        f"Passages:\n{context_block}\n\nQuestion: {question}\nAnswer:"
    )

    answer, endpoint = ask_ollama(model, prompt)
    latency_s = time.perf_counter() - t0
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)

    return {
        "status": "ok" if answer else "empty",
        "answer": answer or "[Empty response returned by Ollama]",
        "latency_s": latency_s,
        "rss_before_mb": rss_before_mb,
        "rss_after_mb": rss_after_mb,
        "endpoint": endpoint,
        "sources": retrieved,
    }


def append_eval_log(row: dict[str, Any], log_path: str = "eval_log.csv") -> None:
    file_exists = os.path.exists(log_path)
    fieldnames = [
        "timestamp",
        "model",
        "chunk_size",
        "top_k",
        "score_threshold",
        "question",
        "status",
        "latency_s",
        "rss_after_mb",
        "cited_pages",
        "answer",
    ]
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


st.set_page_config(page_title="On-Device Syllabus QA", layout="wide")
st.title("On-Device AI Assistant (Local RAG)")

ollama_ok, installed_models, ollama_err = get_ollama_models()

with st.sidebar:
    st.subheader("Ollama Status")
    if not ollama_ok:
        st.error(f"Ollama unreachable at {OLLAMA_URL}: {ollama_err}")
        model_options = PREFERRED_MODELS
    elif not installed_models:
        st.warning("Ollama is running, but 0 models are installed.")
        st.code("ollama pull llama3.2:3b", language="powershell")
        model_options = PREFERRED_MODELS
    else:
        st.success(f"Connected ({len(installed_models)} model(s))")
        model_options = installed_models

    st.caption(f"Loaded in Ollama: {get_ollama_ps_summary()}")
    st.divider()

    pdf_path = st.text_input("PDF path (40+ pages)", value="data/syllabus.pdf")
    default_idx = 0
    for i, name in enumerate(model_options):
        if name.startswith("llama3.2:3b"):
            default_idx = i
            break
    model = st.selectbox("Local model (<4B)", model_options, index=default_idx)
    chunk_size = st.slider("Chunk size (chars)", 300, 1200, 700, step=100)
    overlap = st.slider("Chunk overlap (chars)", 0, 300, 120, step=20)
    top_k = st.slider("Top-K passages", 2, 8, 4)
    score_threshold = st.slider("Min similarity (abstention guard)", 0.0, 0.8, 0.25, step=0.05)

if not os.path.exists(pdf_path):
    st.error(f"PDF not found at `{pdf_path}`. Put a valid 40+ page PDF there or update the sidebar path.")
    st.stop()

try:
    index, chunks = build_index(pdf_path, chunk_size=chunk_size, overlap=overlap)
    st.caption(f"Indexed `{pdf_path}` -> {len(chunks)} chunks")
except Exception as exc:
    st.error(f"Failed to read/index PDF: {exc}")
    st.stop()

question = st.text_input("Ask a question about the document")
log_results = st.checkbox("Append results to eval_log.csv (for Part B)", value=True)

if st.button("Answer", type="primary"):
    if not question.strip():
        st.warning("Enter a question first.")
    elif ollama_ok and installed_models and model not in installed_models:
        st.error(f"`{model}` is not installed. Run `ollama pull {model}` first.")
    else:
        with st.spinner("Retrieving passages and generating local answer..."):
            try:
                result = answer_question(
                    question=question.strip(),
                    model=model,
                    index=index,
                    chunks=chunks,
                    top_k=top_k,
                    score_threshold=score_threshold,
                )
            except Exception as exc:
                st.error(f"Generation failed: {exc}")
                st.stop()

        if result["status"] == "abstained":
            st.warning(result["answer"])
        elif result["status"] == "empty":
            st.error(result["answer"])
        else:
            st.subheader("Answer")
            st.write(result["answer"])

        st.caption(
            f"Endpoint: {result['endpoint']} | "
            f"Latency: {result['latency_s']:.2f}s | "
            f"RSS: {result['rss_before_mb']:.1f} MB -> {result['rss_after_mb']:.1f} MB | "
            f"Ollama: {get_ollama_ps_summary()}"
        )

        if result["sources"]:
            st.subheader("Sources Used")
            for score, item in result["sources"]:
                with st.expander(f"Page {item['page']} (similarity {score:.2f})"):
                    st.write(item["text"])

        if log_results:
            cited_pages = ",".join(str(item["page"]) for _, item in result["sources"])
            append_eval_log(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "model": model,
                    "chunk_size": chunk_size,
                    "top_k": top_k,
                    "score_threshold": score_threshold,
                    "question": question.strip(),
                    "status": result["status"],
                    "latency_s": round(result["latency_s"], 3),
                    "rss_after_mb": round(result["rss_after_mb"], 1),
                    "cited_pages": cited_pages,
                    "answer": result["answer"],
                }
            )
            st.toast("Logged to eval_log.csv")