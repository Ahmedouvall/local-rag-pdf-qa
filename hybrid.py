"""
Hybrid search = keyword search (BM25) + meaning search (Chroma embeddings).

Why both?
    - Meaning search (embeddings) is good when the words differ:
      "requirements to join the exam" finds "admission rules".
    - Keyword search (BM25) is good for exact names, numbers and rare words:
      "Datenbanken II" finds the row that contains "Datenbanken".
    Tables full of names and dates need the keyword part.

How the two lists are mixed (Reciprocal Rank Fusion):
    Every chunk gets points from each list: 1 / (60 + position).
    A chunk that is high in BOTH lists gets the most points.
"""

import re
import unicodedata

from rank_bm25 import BM25Okapi


def tokens(text):
    """Cut a text into simple lowercase words, without accents.

    OCR often loses umlauts (Präsenz -> Prasenz). Removing accents on both sides
    makes 'Künstlichen' and 'Kunstlichen' the same word.
    """
    text = unicodedata.normalize("NFKD", text.lower().replace("<br>", " "))
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.findall(r"[a-z0-9]+", text)


def hybrid_retrieve(collection, question, top_k=6, pool=20, rrf_k=60):
    """Return the top_k best chunks as a list of (text, metadata), like rag_bot.retrieve."""
    # All chunks of this PDF. A PDF has only some hundred chunks, so this is fast.
    data = collection.get(include=["documents", "metadatas"])
    ids, documents, metadatas = data["ids"], data["documents"], data["metadatas"]

    # List 1: keyword ranking (BM25). We skip chunks with 0 points (no shared word).
    bm25 = BM25Okapi([tokens(document) for document in documents])
    scores = bm25.get_scores(tokens(question))
    best_by_keywords = sorted(range(len(documents)), key=lambda i: -scores[i])[:pool]
    keyword_ranking = [i for i in best_by_keywords if scores[i] > 0]

    # List 2: meaning ranking (Chroma). It gives back ids, so we turn them into positions.
    result = collection.query(query_texts=[question], n_results=min(pool, len(documents)))
    position_of_id = {chunk_id: i for i, chunk_id in enumerate(ids)}
    meaning_ranking = [position_of_id[chunk_id] for chunk_id in result["ids"][0]]


    # Mix: give keyword search (BM25) more weight than meaning search
    points = {}
    for ranking, weight in ((keyword_ranking, 2.0), (meaning_ranking, 0.5)):
        for place, index in enumerate(ranking):
            points[index] = points.get(index, 0) + weight / (rrf_k + place + 1)


    best = sorted(points, key=lambda i: -points[i])[:top_k]
    return [(documents[i], metadatas[i]) for i in best]
