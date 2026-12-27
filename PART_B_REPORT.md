# Part B: Evaluation & Ablation Report

- **Project:** On-Device AI Assistant (Local RAG)
- **Model:** `llama3.2:3b` via Ollama (`http://localhost:11434`, 2231 MB loaded in earlier UI check)
- **Embedder / Index:** `all-MiniLM-L6-v2` + FAISS `IndexFlatIP`
- **Dataset:** `data/syllabus.pdf` (157-page AICTE Model Curriculum for UG CSE - AI&DS)
- **Single Ablation Variable:** `chunk_size` (`700` baseline vs. `400` tuned), keeping `overlap=120`, `top_k=4`, `score_threshold=0.25`

## Before / After Metrics Table

| Metric | Pass 1: Baseline (`chunk_size=700`) | Pass 2: Tuned (`chunk_size=400`) | Delta |
| :--- | :---: | :---: | :---: |
| **Evaluated Rows** | 25 | 24 | -1 |
| **Status = `abstained`** | 1 | 1 | 0 |
| **`NOT_IN_DOCUMENT` Responses** | 18 | 16 | -2 |
| **Non-Abstained (`ok`) Responses** | 7 | 8 | +1 |
| **Avg. Latency (s)** | 4.56 s | 4.60 s | +0.04 s |
| **Max Latency (s)** | 14.31 s | 12.61 s | -1.70 s |
| **Avg. Python RSS (MB)** | 396.1 MB | 431.6 MB | +35.5 MB |
| **Max Python RSS (MB)** | 595.8 MB | 626.0 MB | +30.2 MB |

> Note: Manual answer-correctness and hallucination grading should be verified against `data/syllabus.pdf` in `eval_pass1_baseline.csv` and `eval_pass2_tuned.csv` before final submission.

## 3 Worst Failures & Fixes

1. **Unanswerable Questions Triggering `status=ok` (False Grounding / Leakage):**
   - **Observed:** In Pass 1, unanswerable prompts (e.g., Q21 IIT Bombay tuition fee, Q23 SPPU HoD, Q24 hostel mess timings, Q25 Reducate.ai laptop requirement) returned `status=ok` instead of abstaining, while only Q22 (Nvidia stock price) hit `status=abstained`.
   - **Root cause:** Similarity threshold (`0.25`) was low enough that tangential chunks entered the prompt, and the LLM attempted an answer or soft non-abstention outside the strict token.
   - **Next fix:** Raise `score_threshold` (e.g., `0.35–0.45`) and enforce exact `NOT_IN_DOCUMENT` abstention checks when top-1 similarity is below threshold.

2. **Recurring Header/Footer Collision on Broad Queries:**
   - **Observed:** Repeated AICTE running headers/footers matched broad curriculum queries with high similarity (~0.77), displacing syllabus content and causing false `NOT_IN_DOCUMENT` responses.
   - **Root cause:** Page-level text extraction did not strip recurring headers/footers before chunking.
   - **Next fix:** Deduplicate repeated top/bottom lines across pages in `extract_chunks()`.

3. **Multi-Hop / Cross-Section Recall Drop on Hard Questions:**
   - **Observed:** High `NOT_IN_DOCUMENT` counts across both passes (18/25 in Pass 1, 16/24 in Pass 2) on synthesis prompts spanning prerequisites, electives, and credit tables.
   - **Root cause:** Fixed `top_k=4` with character chunking splits tables and misses distant sections.
   - **Next fix:** Increase `top_k` for synthesis queries (e.g., `4` -> `8`) or add hybrid BM25 + FAISS retrieval.
