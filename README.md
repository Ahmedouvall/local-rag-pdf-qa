# Local RAG PDF Q&A Bot (with Hybrid Search & Evaluation Harness)

Ask questions about any PDF (including scanned tables) and get grounded answers with page citations.  
Everything runs **100% locally** using PyMuPDF + Tesseract OCR, ChromaDB, BM25 hybrid search, and Ollama (`qwen2.5:7b`). No API key, no cost.

---

## Features

- **OCR Support for Scanned PDFs:** Extracts text with PyMuPDF and falls back to 300 DPI Tesseract OCR (`deu+eng`) on image-only pages.
- **Hybrid Search (BM25 + Dense via RRF):** Combines exact keyword matching (with accent-stripping for OCR robustness) and ChromaDB vector search using Reciprocal Rank Fusion (`hybrid.py`).
- **Automated 3-Stage Evaluation Harness (`eval.py`):** Separately measures:
  - **Step 1 (Reading):** Is the fact present in the extracted text?
  - **Step 5 (Retrieval):** Did search return the right chunk in `top_k`?
  - **Step 6 (Generation):** Did the LLM answer accurately (or correctly refuse out-of-document questions)?
- **Web UI (`app.py`):** Includes a Streamlit interface for uploading and querying PDFs.
- **Experiment Logging:** Every eval run appends metrics to `eval_log.csv` for systematic comparison.

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| `rag_bot.py` | Core CLI pipeline (PDF reading, chunking, ChromaDB indexing, Ollama Q&A) |
| `hybrid.py` | BM25 + dense vector hybrid retrieval using Reciprocal Rank Fusion (RRF) |
| `eval.py` | Evaluation harness with `--hybrid`, `--show-chunks`, `--chunk-size`, `--top-k`, and `--fresh` flags |
| `app.py` | Streamlit web interface |
| `questions*.csv` | Evaluation datasets (English, German, and verified ground-truth exam questions) |
| `eval_log.csv` | Logged results across experiments |

---

## Setup

**1. Install Ollama** from [ollama.com](https://ollama.com) and pull the model:
```bash
ollama pull qwen2.5:7b