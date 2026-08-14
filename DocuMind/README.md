# DocuMind — Enterprise Document Intelligence Platform

A semantic search and Q&A system over large, mixed-format document sets
(PDF, DOCX, TXT). Upload a set of documents and ask natural-language
questions — DocuMind retrieves the most relevant passages, re-ranks
them, and pulls out the specific sentence that answers your question,
with a citation back to the source document and location.

Runs **fully offline** — no external LLM API key required, so it works
anywhere with just `pip install`.

## What it does

- **Mixed-format ingestion**: parses PDF, DOCX, and TXT files into
  clean text, chunked with overlapping windows to preserve context
  across chunk boundaries.
- **Semantic search**: builds a TF-IDF vector index (unigrams +
  bigrams) over all chunks and retrieves the top matches for a query
  via cosine similarity.
- **Re-ranking layer**: combines the base similarity score with
  query-term coverage to push the most relevant chunks to the top.
- **Metadata filtering**: scope search to a specific document or file
  type.
- **Extractive Q&A**: within the top retrieved chunks, finds the exact
  sentence that best answers the question and returns it with a
  confidence score and source citation — no hallucination risk, since
  every answer is a real sentence pulled directly from your documents.

## Project structure

```
DocuMind/
├── ingest.py          # PDF/DOCX/TXT parsing + chunking
├── search_engine.py    # TF-IDF indexing, retrieval, re-ranking, extractive QA
├── app.py              # Streamlit UI
├── sample_docs/         # Bundled sample documents (HR policy + product FAQ)
└── requirements.txt
```

## Setup & run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app launches with a bundled sample document set (an HR leave
policy and a product FAQ) so you can try it immediately — or upload
your own PDF/DOCX/TXT files from the sidebar.

## Example queries (on the bundled sample docs)

- "How many days of sick leave do employees get?"
- "Can I work from home?"
- "What encryption does CloudSync use?"
- "What is the pricing model?"

## Tech stack

Python · scikit-learn (TF-IDF, cosine similarity) · Streamlit ·
pypdf · python-docx
