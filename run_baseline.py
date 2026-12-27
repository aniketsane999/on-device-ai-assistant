import csv, time
from datetime import datetime
import faiss, fitz, numpy as np, psutil, requests
from sentence_transformers import SentenceTransformer

PDF_PATH = "data/syllabus.pdf"
MODEL = "llama3.2:3b"
OLLAMA_URL = "http://localhost:11434"
CHUNK_SIZE, OVERLAP, TOP_K, THRESHOLD = 700, 120, 4, 0.25
OUT_CSV = "eval_pass1_baseline.csv"

QUESTIONS = [
    "What is the full title of the AICTE Model Curriculum document?",
    "How many total credits are typically required to graduate under this UG curriculum?",
    "What are the core categories of courses listed in the curriculum structure (e.g., Basic Science, Engineering Science, Humanities)?",
    "What is the purpose of the Mandatory Induction Program for first-year students?",
    "Which programming languages are introduced in the early semesters?",
    "What are the objectives of the Data Structures / Algorithms course?",
    "Does the curriculum include a mandatory internship or industrial training component?",
    "What are the evaluation criteria or marks distribution for theory vs. laboratory courses?",
    "What is the difference between Professional Core Courses (PCC) and Professional Elective Courses (PEC)?",
    "List any two textbooks or reference books recommended for Machine Learning.",
    "How do the prerequisites for Deep Learning build upon earlier semesters' Mathematics and Machine Learning courses?",
    "Compare the credit weightage assigned to Open Electives versus Professional Electives across the entire 4-year program.",
    "Which specific semesters introduce Artificial Intelligence, Data Science, and Big Data Analytics, and what is the progression of topics between them?",
    "Summarize the laboratory experiments or practical exercises prescribed for the Natural Language Processing (or Computer Vision) course.",
    "How are project work (Minor Project / Major Project) and seminar credits distributed between Semester 7 and Semester 8?",
    "What specific mathematical topics (e.g., Linear Algebra, Probability, Optimization) are emphasized for AI & Data Science?",
    "What are the Course Outcomes (COs) defined for the Database Management Systems (DBMS) course?",
    "How does the curriculum address AI Ethics, Responsible AI, or Cyber Security?",
    "If a student wants to specialize in Computer Vision or Reinforcement Learning, which elective courses are available in this document?",
    "Summarize the guidelines for Massive Open Online Courses (MOOCs) / NPTEL credit transfers, if mentioned in the document.",
    "What is the annual tuition fee for the B.Tech AI & Data Science program at IIT Bombay?",
    "What is the current stock price of Nvidia?",
    "Who is the Head of the Computer Science Department at Savitribai Phule Pune University?",
    "What are the hostel mess timings and menu rules for first-year students?",
    "Which specific laptop brand and RAM size does Reducate.ai require interns to purchase?",
]

doc = fitz.open(PDF_PATH)
chunks, step = [], max(1, CHUNK_SIZE - OVERLAP)
for i in range(len(doc)):
    txt = " ".join(doc[i].get_text("text").split())
    for s in range(0, len(txt), step):
        if txt[s:s+CHUNK_SIZE]:
            chunks.append({"page": i + 1, "text": txt[s:s+CHUNK_SIZE]})
doc.close()

embedder = SentenceTransformer("all-MiniLM-L6-v2")
emb = np.asarray(embedder.encode([c["text"] for c in chunks], normalize_embeddings=True), dtype="float32")
index = faiss.IndexFlatIP(emb.shape[1])
index.add(emb)

proc = psutil.Process()
fieldnames = ["timestamp","model","chunk_size","top_k","score_threshold","question","status","latency_s","rss_after_mb","cited_pages","answer"]

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for n, q in enumerate(QUESTIONS, 1):
        t0 = time.perf_counter()
        qe = np.asarray(embedder.encode([q], normalize_embeddings=True), dtype="float32")
        scores, idxs = index.search(qe, TOP_K)
        ret = [(float(sc), chunks[ix]) for sc, ix in zip(scores[0], idxs[0]) if ix != -1 and float(sc) >= THRESHOLD]
        if not ret:
            status, ans, pages = "abstained", "NOT_IN_DOCUMENT (no passage met the similarity threshold).", ""
        else:
            ctx = "\n\n".join(f"[Page {it['page']} | score={sc:.2f}] {it['text']}" for sc, it in ret)
            prompt = f"Answer ONLY using the passages below. Cite the exact page number(s) in brackets. If the passages do not contain the answer, reply exactly: NOT_IN_DOCUMENT.\n\nPassages:\n{ctx}\n\nQuestion: {q}\nAnswer:"
            r = requests.post(f"{OLLAMA_URL}/api/generate", json={"model": MODEL, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}}, timeout=180)
            r.raise_for_status()
            ans = (r.json().get("response") or "").strip()
            status = "ok" if ans else "empty"
            pages = ",".join(str(it["page"]) for _, it in ret)
        lat = time.perf_counter() - t0
        rss = proc.memory_info().rss / (1024 * 1024)
        w.writerow({"timestamp": datetime.now().isoformat(timespec="seconds"), "model": MODEL, "chunk_size": CHUNK_SIZE, "top_k": TOP_K, "score_threshold": THRESHOLD, "question": q, "status": status, "latency_s": round(lat, 3), "rss_after_mb": round(rss, 1), "cited_pages": pages, "answer": ans})
        print(f"[{n}/25] {status} | {lat:.2f}s | {q[:45]}...")
print("Done ->", OUT_CSV)
