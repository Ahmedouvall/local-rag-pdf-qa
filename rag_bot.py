"""
PDF Question-Answer Bot (RAG)

How to run:
    python rag_bot.py lecture.pdf

RAG = Retrieval-Augmented Generation. The steps are:
    1. READ the PDF and turn it into text (page by page)
    2. CHUNK  the text into small pieces
    3. EMBED  each chunk into numbers (done by Chroma)
    4. STORE  the chunks in a vector database (Chroma)
    5. RETRIEVE the chunks that are closest to the question
    6. GENERATE an answer with a local LLM (Ollama, free), using only those chunks
"""

import re
import sys

import chromadb
import pymupdf4llm
import ollama

# ---------- Settings (you can change these and test the result) ----------
CHUNK_SIZE = 800      # max characters in one chunk
CHUNK_OVERLAP = 150   # characters shared between two neighbour chunks
TOP_K = 6             # how many chunks we give to the LLM
MODEL = "qwen2.5:7b"          # free local model (about 2 GB). Try "qwen2.5:3b" too
DB_FOLDER = "chroma_db"      # Chroma saves its data in this folder
SHOW_CHUNKS = False   # True = print the found chunks (for testing)


import pymupdf

# ---------- Step 1: read the PDF ----------
def read_pdf_pages(pdf_path):
    """Return a list of (page_number, text) for every page in the PDF."""
    doc = pymupdf.open(pdf_path)
    result = []
    for page_num, page in enumerate(doc, start=1):
        # Always run OCR at 300 DPI when a page contains images (even if it has some text)
        tp = page.get_textpage_ocr(language="deu+eng", dpi=300, full=True)
        text = page.get_text("text", textpage=tp).strip()
        if text:
            result.append((page_num, text))
    return result



# ---------- Step 2: split text into chunks ----------
def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Cut a long text into overlapping pieces."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap   # go back a little, so no sentence is lost at the border
    return chunks


# ---------- Steps 3 + 4: embed and store ----------
def build_collection(pdf_path):
    """Read the PDF, chunk it, and save the chunks in Chroma."""
    client = chromadb.PersistentClient(path=DB_FOLDER)

    # Chroma collection names must be simple, so we clean the file name
    name = "doc_" + re.sub(r"[^a-zA-Z0-9]", "_", pdf_path.rsplit("/", 1)[-1])[:50]

    # Delete the old collection with the same name, so we always start fresh
    try:
        client.delete_collection(name)
    except Exception:
        pass

    # No embedding function given -> Chroma uses a small free model on your PC
    collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})

    documents, metadatas, ids = [], [], []
    for page_number, page_text in read_pdf_pages(pdf_path):
        for chunk_number, chunk in enumerate(split_text(page_text)):
            documents.append(chunk)
            metadatas.append({"page": page_number})        # remember the page!
            ids.append(f"page{page_number}_chunk{chunk_number}")

    # Chroma creates the embeddings automatically when we add the documents
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print(f"Saved {len(documents)} chunks from {pdf_path}")
    return collection


# ---------- Step 5: retrieve ----------
def retrieve(collection, question):
    """Find the TOP_K chunks that are most similar to the question."""
    result = collection.query(query_texts=[question], n_results=TOP_K)
    # Chroma returns lists inside lists (one list per question). We asked 1 question -> [0]
    return list(zip(result["documents"][0], result["metadatas"][0]))


# ---------- Step 6: generate ----------
def answer_question(question, found_chunks):
    """Ask the local LLM to answer using only the chunks we found."""
    context = "\n\n".join(
        f"[Page {meta['page']}]\n{text}" for text, meta in found_chunks
    )


    system_prompt = (
        "You answer questions about a PDF document. "
        "Use ONLY the context given by the user. "
        "If the answer is not in the context, say: 'I could not find this in the document.' "
        "A name next to 'Institute' or in a 'Contact' section is usually the lecturer. "
        "Use simple English. Keep the answer short."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    # ollama.chat sends the messages to the Ollama program running on your PC
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0},   # 0 = less creative, more exact answers
    )
    return response["message"]["content"]


# ---------- Main program ----------
def main():
    if len(sys.argv) != 2:
        print("Usage: python rag_bot.py your_file.pdf")
        sys.exit(1)

    collection = build_collection(sys.argv[1])

    print("\nAsk questions about the PDF. Type 'exit' to stop.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit", ""):
            break

        found = retrieve(collection, question)

        if SHOW_CHUNKS:
            for text, meta in found:
                print(f"\n--- Found on page {meta['page']} ---")
                print(text[:300])

        try:
            print("\nBot:", answer_question(question, found))
            pages = sorted({meta["page"] for _, meta in found})
            print("Pages searched:", ", ".join(str(p) for p in pages), "\n")
        except ConnectionError:
            print("\nCannot reach Ollama. Is the Ollama program running?\n")
        except ollama.ResponseError as error:
            print(f"\nOllama error: {error}")
            print(f"Did you run:  ollama pull {MODEL}  ?\n")


if __name__ == "__main__":
    main()