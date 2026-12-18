# PDF Question-Answer Bot (RAG) - free version with Ollama

Ask questions about a PDF. The bot answers only from that PDF and tells you the page numbers.
Everything runs on your own PC. No API key, no cost.

## Setup (one time)

**1. Install Ollama** (the program that runs the AI model)
Download it from https://ollama.com and install it.

**2. Download a model** (about 2 GB, one time)
```bash
ollama pull llama3.2
```

**3. Install the Python libraries**
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run also downloads a small embedding model (about 80 MB). This is normal.

## Run

Make sure Ollama is running (on Windows and Mac it starts by itself after install). Then:

```bash
python rag_bot.py lecture.pdf
```

Example question: `What are the admission rules of this course?`

## How it works (the 6 steps)

| Step | What happens | Where in the code |
|------|--------------|-------------------|
| 1. Read | PDF -> text, page by page | `read_pdf_pages` |
| 2. Chunk | Long text -> small pieces (800 characters) | `split_text` |
| 3. Embed | Each chunk -> a list of numbers that means "what the text is about" | Chroma does this |
| 4. Store | Chunks + embeddings + page number saved | `build_collection` |
| 5. Retrieve | Question -> embedding -> find the 4 closest chunks | `retrieve` |
| 6. Generate | The local LLM reads the 4 chunks and writes the answer | `answer_question` |

Simple idea: embeddings put similar meanings close together. "Admission rules" and "requirements to join the exam" end up close, even with different words.

## Problems and fixes

| Problem | Fix |
|---------|-----|
| "Cannot reach Ollama" | Start the Ollama program, or run `ollama serve` in a terminal |
| "model not found" | Run `ollama pull llama3.2` |
| Answers are very slow | Use a smaller model, for example `ollama pull llama3.2:1b`, and change `MODEL` |
| Answers are bad or wrong | Try `qwen2.5:3b`, or increase `TOP_K` to 6 |

## Exercises (do them in this order)

1. **Change CHUNK_SIZE** to 300, then 2000. Ask the same question. What changes? Why?
2. **Set CHUNK_OVERLAP to 0.** Find a question where the answer is cut in the middle.
3. **Print the found chunks** before the answer. Is the right page always in the top 4?
4. **Ask something that is not in the PDF.** Does the bot say "I could not find this"? Small models often fail here. Improve the prompt.
5. **Compare two models** (`llama3.2` and `qwen2.5:3b`) with the same 5 questions. Which is better?
6. **Add a distance check.** Use `include=["documents","metadatas","distances"]` in `collection.query` and ignore chunks with a big distance.
7. **Use your pdf-img-converter.** Replace `read_pdf_pages` with your own PDF -> Markdown script.
8. **Build a Streamlit page** with a file upload button.
9. **Write 10 test questions** with correct answers. Measure how many the bot gets right. This is called *evaluation*, and employers like to see it.

## Ideas for your CV / GitHub

- Put it on GitHub with this README and a short GIF of a demo.
- Write one sentence like: "Built a local RAG pipeline with Chroma and Ollama that answers questions from lecture PDFs with page citations."
