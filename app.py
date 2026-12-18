"""
Streamlit page for the PDF Question-Answer Bot.

How to run:
    streamlit run app.py

This file only builds the web page. All the RAG work
(read, chunk, embed, store, retrieve, answer) is done by rag_bot.py.
"""

import os
import tempfile

import ollama
import streamlit as st

# We reuse the functions from rag_bot.py. Nothing is copied.
from rag_bot import MODEL, answer_question, build_collection, retrieve

st.set_page_config(page_title="PDF Q&A Bot", page_icon="📄")
st.title("📄 PDF Question-Answer Bot")
st.caption(f"Runs on your PC with Ollama ({MODEL}). Your PDF never leaves your computer.")

# ---------- Memory of the page ----------
# Streamlit runs this whole file again after every click or message.
# Normal variables are lost each time. st.session_state keeps them.
if "messages" not in st.session_state:
    st.session_state.messages = []      # the chat history
if "collection" not in st.session_state:
    st.session_state.collection = None  # the Chroma collection of the current PDF
if "pdf_key" not in st.session_state:
    st.session_state.pdf_key = None     # tells us which PDF is loaded now


def show_sources(pages, chunks):
    """Show which pages were searched and the text the bot received."""
    st.caption("Pages searched: " + ", ".join(str(p) for p in pages))
    with st.expander("Show the text the bot used"):
        for page, text in chunks:
            st.markdown(f"**Page {page}**")
            st.text(text[:500])


# ---------- Step A: upload the PDF ----------
uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is not None:
    pdf_key = (uploaded.name, uploaded.size)   # a simple ID for this file
    if pdf_key != st.session_state.pdf_key:    # only for a NEW file
        # build_collection needs a real file on the disk, so we save the upload first
        save_path = os.path.join(tempfile.gettempdir(), uploaded.name)
        with open(save_path, "wb") as file:
            file.write(uploaded.getbuffer())

        with st.spinner("Reading the PDF and building the database..."):
            st.session_state.collection = build_collection(save_path)

        st.session_state.pdf_key = pdf_key
        st.session_state.messages = []         # new PDF = new chat
else:
    # The user removed the file, so we forget everything
    st.session_state.collection = None
    st.session_state.pdf_key = None
    st.session_state.messages = []

if st.session_state.collection is None:
    st.info("Upload a PDF to start.")
    st.stop()   # stop here: no chat box without a PDF

# ---------- Step B: show the old messages ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            show_sources(message["pages"], message["chunks"])

# ---------- Step C: new question ----------
question = st.chat_input("Ask a question about the PDF")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    found = retrieve(st.session_state.collection, question)
    pages = sorted({meta["page"] for _, meta in found})
    chunks = [(meta["page"], text) for text, meta in found]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer = answer_question(question, found)
        except ConnectionError:
            answer = "I cannot reach Ollama. Please open the Ollama app and ask again."
        except ollama.ResponseError as error:
            answer = f"Ollama error: {error}. Did you run `ollama pull {MODEL}`?"

        st.write(answer)
        show_sources(pages, chunks)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "pages": pages, "chunks": chunks}
    )
