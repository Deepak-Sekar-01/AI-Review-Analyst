# AI Review Analyst

Upload a CSV of user reviews. Ask product questions and get structured answers with citations verified against your actual data.

**Live demo:** [https://ai-review-analyst-bb7yqm3m88kdxelzp53ane.streamlit.app/]

---

## Why this exists

Most RAG tools answer questions. They don't tell you whether the quotes they surface are real. This tool runs every citation through an app-side verification layer before display — if a quote doesn't exist verbatim in the source data, it's suppressed. Built specifically for product analysts who need evidence they can trust, not plausible-sounding summaries.

---

## How it works

1. Upload any review CSV — text column is auto-detected
2. Reviews are embedded using sentence-transformers and indexed in ChromaDB
3. Your question is embedded the same way
4. The 25 most semantically similar reviews are retrieved
5. LLaMA 3.3 70B synthesizes a structured answer with citations
6. Every citation is verified against source data before display

---

## Stack

Python · Streamlit · ChromaDB · sentence-transformers (all-MiniLM-L6-v2) · Groq API (LLaMA 3.3 70B)

---

## Run locally

```bash
git clone https://github.com/Deepak-Sekar-01/AI-Review-Analyst
cd AI-Review-Analyst
pip install -r requirements.txt
```

Add a `.env` file:
```
GROQ_API_KEY=your_key_here
```

```bash
streamlit run app.py
```

---

## V2 Roadmap

- Multi-query decomposition: decompose broad questions into sub-queries for wider dataset coverage
- PDF support

---

## Built by

**Deepak Sekar** — AI Product Analyst, Bangalore

[LinkedIn](https://linkedin.com/in/deepaksekar-) · [Portfolio](https://deepaksekar.netlify.app)