"""
Evaluation script for the PDF Question-Answer Bot.

How to run:
    python eval.py 00_Technicalities.pdf questions.csv

Try other settings and compare the scores:
    python eval.py 00_Technicalities.pdf questions.csv --model llama3.2
    python eval.py 00_Technicalities.pdf questions.csv --top-k 3 --chunk-size 400

What it does:
    1. Builds the database from the PDF (the same way as rag_bot.py)
    2. Asks every question from the CSV file
    3. Checks the text of the PDF, the found text AND the answer for the keywords
    4. Prints a score and saves one line in eval_log.csv
"""

import argparse
import csv
import functools
import json
import os
import re
import sys
import time
from datetime import datetime

import ollama
import rag_bot   # we test the real functions of the bot

LOG_FILE = "eval_log.csv"
CACHE_FILE = "pdf_text_cache.json"


# ---------- The check: are the keywords in the text? ----------
def squash(text):
    """Remove spaces, pipes, tildes and <br>. Text from OCR often has them in the middle of words."""
    return re.sub(r"<br>|[\s|~]+", "", text.lower())


def has_keywords(text, keywords, ignore_spaces=False):
    """Return True if the text has all required keywords.

    ';' separates the groups. Every group must match.
    '|' separates alternatives inside a group. One of them is enough.
    ignore_spaces=True is for OCR text, where spaces and table lines are unreliable.

    Examples:
        'oliver;kesz'  ->  needs 'oliver' AND 'kesz'
        '4|four'       ->  needs '4' OR 'four'
    """
    text = squash(text) if ignore_spaces else text.lower()
    for group in keywords.lower().split(";"):
        options = [option.strip() for option in group.split("|") if option.strip()]
        if ignore_spaces:
            options = [squash(option) for option in options]
        if options and not any(option in text for option in options):
            return False
    return True


# ---------- Read the questions ----------
def load_questions(csv_path):
    # utf-8-sig also works for files saved by Excel or Numbers
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        if "question" not in columns or "keywords" not in columns:
            print("The CSV file needs the columns: question, keywords")
            print("(optional: expected_answer, kind)")
            sys.exit(1)
        return [row for row in reader if (row["question"] or "").strip()]


# ---------- Change the settings of the bot for this test ----------
def apply_settings(args):
    if args.model:
        rag_bot.MODEL = args.model
    if args.top_k:
        rag_bot.TOP_K = args.top_k

    size = args.chunk_size or rag_bot.CHUNK_SIZE
    overlap = args.chunk_overlap if args.chunk_overlap is not None else rag_bot.CHUNK_OVERLAP
    if overlap >= size:
        print("chunk-overlap must be smaller than chunk-size.")
        sys.exit(1)

    # build_collection calls split_text(page_text). We replace split_text with a
    # version that has our size and overlap already filled in.
    rag_bot.split_text = functools.partial(rag_bot.split_text, size=size, overlap=overlap)
    return size, overlap


# ---------- Remember the text the bot reads from the PDF (step 1) ----------
def remember_extracted_text(fresh):
    """Wrap rag_bot.read_pdf_pages. Two jobs:
    1. Keep the text, so we can check it (and save it in extracted_text.txt).
    2. Save the pages in a cache file. OCR is slow, so the next run with the same PDF
       can skip it. Use --fresh to read the PDF again (for example after you change OCR settings).
    """
    memory = {"text": ""}
    original = rag_bot.read_pdf_pages

    def read_and_remember(pdf_path):
        pages = None
        pdf_id = os.path.abspath(pdf_path)
        changed = os.path.getmtime(pdf_path)   # time of the last change of the PDF

        if not fresh and os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, encoding="utf-8") as file:
                cache = json.load(file)
            if cache.get("pdf") == pdf_id and cache.get("mtime") == changed:
                pages = [(number, text) for number, text in cache["pages"]]
                print("Using the text saved by the last run (add --fresh to read the PDF again).")

        if pages is None:
            pages = original(pdf_path)
            with open(CACHE_FILE, "w", encoding="utf-8") as file:
                json.dump({"pdf": pdf_id, "mtime": changed, "pages": pages}, file, ensure_ascii=False)

        memory["text"] = "\n\n".join(f"=== PAGE {number} ===\n{text}" for number, text in pages)
        return pages

    rag_bot.read_pdf_pages = read_and_remember
    return memory


def main():
    parser = argparse.ArgumentParser(description="Test the PDF Q&A bot with a list of questions.")
    parser.add_argument("pdf", help="the PDF file")
    parser.add_argument("questions", help="the CSV file with the questions")
    parser.add_argument("--model", help="Ollama model, for example llama3.2")
    parser.add_argument("--top-k", type=int, help="how many chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, help="characters per chunk")
    parser.add_argument("--chunk-overlap", type=int, help="shared characters between chunks")
    parser.add_argument("--show-all", action="store_true", help="show the bot's answer for every question")
    parser.add_argument("--fresh", action="store_true", help="read the PDF again (ignore the saved text)")
    parser.add_argument("--hybrid", action="store_true", help="use hybrid search (keywords + meaning)")
    parser.add_argument("--show-chunks", action="store_true", help="show the found chunks of failed questions")
    args = parser.parse_args()

    for path in (args.pdf, args.questions):
        if not os.path.exists(path):
            print(f"File not found: {path}")
            sys.exit(1)

    questions = load_questions(args.questions)
    if not questions:
        print("No questions found in the CSV file.")
        sys.exit(1)

    chunk_size, chunk_overlap = apply_settings(args)
    if args.hybrid:
        import hybrid   # only needed here, so the normal mode does not need rank_bm25
        rag_bot.retrieve = lambda collection, question: hybrid.hybrid_retrieve(
            collection, question, top_k=rag_bot.TOP_K)
    search_mode = "hybrid" if args.hybrid else "dense"
    print(f"Settings: model={rag_bot.MODEL}, top_k={rag_bot.TOP_K}, "
          f"chunk_size={chunk_size}, chunk_overlap={chunk_overlap}, search={search_mode}\n")

    extracted = remember_extracted_text(args.fresh)
    collection = rag_bot.build_collection(args.pdf)
    with open("extracted_text.txt", "w", encoding="utf-8") as file:
        file.write(extracted["text"])
    print("The text the bot read from the PDF is saved in extracted_text.txt")
    print(f"\nAsking {len(questions)} questions...\n")

    results = []
    for number, row in enumerate(questions, start=1):
        question = row["question"].strip()
        keywords = row["keywords"]
        is_absent = (row.get("kind") or "fact").strip().lower() == "absent"

        started = time.time()
        found = rag_bot.retrieve(collection, question)              # step 5: search
        retrieved_text = " ".join(text for text, _ in found)
        try:
            answer = rag_bot.answer_question(question, found)       # step 6: answer
        except ConnectionError:
            print("Cannot reach Ollama. Is the Ollama program running?")
            sys.exit(1)
        except ollama.ResponseError as error:
            print(f"Ollama error: {error}")
            print(f"Did you run:  ollama pull {rag_bot.MODEL}  ?")
            sys.exit(1)
        seconds = time.time() - started

        answer_ok = has_keywords(answer, keywords)
        if is_absent:
            reading_ok = search_ok = None   # there is no text to find
        else:
            reading_ok = has_keywords(extracted["text"], keywords, ignore_spaces=True)  # step 1
            search_ok = has_keywords(retrieved_text, keywords, ignore_spaces=True)      # step 5

        if is_absent:
            label = "PASS" if answer_ok else "FAIL (answered anyway)"
        elif answer_ok and reading_ok:
            label = "PASS"
        elif answer_ok:
            label = "FAIL (not in PDF text)"   # the answer has the keywords, but the PDF text does not
        elif not reading_ok:
            label = "FAIL (reading)"           # the fact never came out of the PDF
        elif not search_ok:
            label = "FAIL (search)"            # the fact is in the text, but was not retrieved
        else:
            label = "FAIL (model)"             # the right text was found, but the answer is wrong

        results.append({"passed": label == "PASS", "reading_ok": reading_ok,
                        "search_ok": search_ok, "seconds": seconds})

        print(f"{number:>2}. {label:<24} {question}  ({seconds:.1f} s)")
        if label != "PASS" or args.show_all:
            print(f"      expected: {row.get('expected_answer', '')}")
            print(f"      bot said: {' '.join(answer.split())[:300]}")
        if args.show_chunks and label.startswith("FAIL") and not is_absent:
            for text, meta in found:
                print(f"      - page {meta['page']}: {' '.join(text.split())[:150]}")

    # ---------- The score ----------
    total = len(results)
    correct = sum(r["passed"] for r in results)
    fact_results = [r for r in results if r["search_ok"] is not None]
    reading_found = sum(r["reading_ok"] for r in fact_results)
    search_found = sum(r["search_ok"] for r in fact_results)
    average = sum(r["seconds"] for r in results) / total

    print("\n" + "=" * 54)
    if fact_results:
        print(f"Reading found the facts: {reading_found} / {len(fact_results)}  (step 1: PDF -> text)")
        print(f"Search found the text  : {search_found} / {len(fact_results)}  (step 5: retrieval)")
    print(f"Correct answers        : {correct} / {total}  ({100 * correct / total:.0f}%)")
    print(f"Average time           : {average:.1f} s per question")
    print("=" * 54)

    # ---------- Save one line, so you can compare runs later ----------
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, encoding="utf-8") as file:
            if "search_mode" not in file.readline():
                # The old file has other columns. We keep it under a new name (nothing is deleted).
                backup = "eval_log_old_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
                os.replace(LOG_FILE, backup)
                print(f"(The old {LOG_FILE} has other columns. It is now called {backup})")
    is_new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new_file:
            writer.writerow(["date", "model", "top_k", "chunk_size", "chunk_overlap", "search_mode",
                             "correct", "total", "reading_found", "search_found", "fact_total", "avg_seconds"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), rag_bot.MODEL, rag_bot.TOP_K,
                         chunk_size, chunk_overlap, search_mode, correct, total,
                         reading_found, search_found, len(fact_results), f"{average:.1f}"])
    print(f"Saved this run in {LOG_FILE}")


if __name__ == "__main__":
    main()
