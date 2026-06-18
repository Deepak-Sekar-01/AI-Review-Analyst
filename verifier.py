def verify_citations(citations: list[dict], chunks: list[dict]) -> list[dict]:
    """
    Checks every LLM-generated citation against the actual source chunk.
    Returns the same citations list with a 'verification_status' field added to each.

    Verification statuses:
    - 'verified'   : exact_quote found verbatim in the source chunk
    - 'partial'    : lowercased/stripped quote found — minor formatting mismatch
    - 'failed'     : quote not found in the claimed source chunk at all
    - 'no_source'  : chunk_id cited by LLM doesn't exist in retrieved chunks

    Nothing unverified reaches the UI silently. app.py decides how to render each status.
    """
    chunk_lookup = {chunk["id"]: chunk["text"] for chunk in chunks}

    verified_citations = []

    for citation in citations:
        chunk_id = citation.get("chunk_id", "")
        exact_quote = citation.get("exact_quote", "").strip()

        if not chunk_id or not exact_quote:
            verified_citations.append({
                **citation,
                "verification_status": "failed",
                "verification_note": "Missing chunk_id or exact_quote in LLM output."
            })
            continue

        if chunk_id not in chunk_lookup:
            verified_citations.append({
                **citation,
                "verification_status": "no_source",
                "verification_note": f"Chunk ID '{chunk_id}' not found in retrieved results."
            })
            continue

        source_text = chunk_lookup[chunk_id]

        # Layer 1: exact verbatim match
        if exact_quote in source_text:
            verified_citations.append({
                **citation,
                "verification_status": "verified",
                "verification_note": "Quote found verbatim in source."
            })
            continue

        # Layer 2: case-insensitive + whitespace-normalized match
        normalized_quote = " ".join(exact_quote.lower().split())
        normalized_source = " ".join(source_text.lower().split())

        if normalized_quote in normalized_source:
            verified_citations.append({
                **citation,
                "verification_status": "partial",
                "verification_note": "Quote matched after normalization — minor formatting difference."
            })
            continue

        # Layer 3: failed — quote does not exist in the claimed source
        verified_citations.append({
            **citation,
            "verification_status": "failed",
            "verification_note": "Quote not found in source chunk. Possible hallucination."
        })

    return verified_citations


def split_by_status(verified_citations: list[dict]) -> tuple[list, list, list]:
    """
    Splits verified citations into three buckets for app.py to render differently.
    Returns: (displayable, partial, failed)
    - displayable : verified citations — shown with full confidence
    - partial     : partial matches — shown with a warning note
    - failed      : hallucinated quotes — suppressed from display, logged only
    """
    displayable = [c for c in verified_citations if c["verification_status"] == "verified"]
    partial = [c for c in verified_citations if c["verification_status"] == "partial"]
    failed = [c for c in verified_citations if c["verification_status"] in ("failed", "no_source")]

    return displayable, partial, failed