import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a product analyst AI. You answer questions about user reviews strictly based on the review excerpts provided to you.

Rules you must follow without exception:
1. Only quote text that appears verbatim in the provided review excerpts. Never paraphrase and present it as a quote.
2. If you cannot find sufficient evidence to answer the question, say so explicitly. Do not fill gaps with assumptions.
3. Every claim you make must be backed by at least one citation.
4. Return ONLY valid JSON. No preamble, no explanation outside the JSON, no markdown code fences.

Return this exact JSON structure:
{
  "answer": "Your synthesized answer in 3-5 sentences",
  "key_findings": ["finding 1", "finding 2", "finding 3"],
  "citations": [
    {
      "chunk_id": "review_42",
      "exact_quote": "the exact text from the review, copied verbatim",
      "relevance_reason": "one sentence explaining why this quote supports the answer"
    }
  ],
  "confidence": "high | medium | low",
  "confidence_reason": "one sentence explaining why"
}"""


def build_context(chunks: list[dict]) -> str:
    """
    Formats retrieved chunks into a numbered context block for the LLM.
    Each chunk is clearly labeled with its ID so the LLM can cite it correctly.
    """
    lines = []
    for chunk in chunks:
        meta = chunk["metadata"]
        rating_str = f" | Rating: {meta['rating']}" if "rating" in meta else ""
        lines.append(f"[{chunk['id']}{rating_str}]\n{chunk['text']}\n")
    return "\n".join(lines)


def analyze(question: str, chunks: list[dict]) -> dict:
    """
    Sends retrieved chunks + user question to the LLM.
    Returns structured JSON with answer, findings, citations, confidence.

    Args:
        question: the user's plain English question
        chunks: list of retrieved review dicts from embedder.query_index()

    Returns:
        parsed dict matching the JSON structure above
    """
    if not chunks:
        return {
            "answer": "No relevant reviews were found for this question.",
            "key_findings": [],
            "citations": [],
            "confidence": "low",
            "confidence_reason": "No supporting data retrieved."
        }

    context = build_context(chunks)

    user_message = f"""Review excerpts:
{context}

Question: {question}

Answer strictly from the review excerpts above. Follow the JSON format exactly."""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        response_format={"type": "json_object"},
        temperature=0.3
    )

    raw = response.choices[0].message.content

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM returned invalid JSON: {e}\nRaw output: {raw}")

    # Validate required keys exist
    required_keys = ["answer", "key_findings", "citations", "confidence", "confidence_reason"]
    for key in required_keys:
        if key not in parsed:
            parsed[key] = [] if key in ["key_findings", "citations"] else "unavailable"

    return parsed