import streamlit as st
import hashlib
from parser import parse_csv
from embedder import load_model, build_index, query_index
from analyst import analyze
from verifier import verify_citations, split_by_status

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Review Analyst",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Styles ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0A0A0A;
    color: #E0E0E0;
}

.main .block-container {
    max-width: 800px;
    padding: 2.5rem 1.5rem;
    margin: 0 auto;
}

/* ── Header ── */
.page-header {
    text-align: center;
    padding: 1.5rem 0 2.25rem 0;
}

.page-title {
    font-size: 2.5rem !important;
    font-weight: 600;
    color: #FFFFFF;
    letter-spacing: -0.03em;
    margin: 0 0 0.5rem 0;
    line-height: 1.2;
}

.page-subtitle {
    font-size: 0.9rem;
    color: #666;
    margin: 0 0 1.25rem 0;
    letter-spacing: 0.01em;
}

.accent-rule {
    height: 2px;
    width: 40px;
    background: #00C896;
    border: none;
    margin: 0 auto;
}

/* ── Labels ── */
.label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #555;
    margin-bottom: 0.6rem;
    display: block;
}

/* ── Stats bar ── */
.stats-bar {
    display: flex;
    gap: 0;
    margin: 1.5rem 0;
    border: 1px solid #1E1E1E;
    border-radius: 4px;
    overflow: hidden;
}

.stat-item {
    flex: 1;
    padding: 0.75rem 1rem;
    background: #111111;
    border-right: 1px solid #1E1E1E;
    text-align: center;
}

.stat-item:last-child {
    border-right: none;
}

.stat-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    font-weight: 500;
    color: #FFFFFF;
    display: block;
    line-height: 1.2;
}

.stat-value.sm {
    font-size: 0.8rem;
    letter-spacing: 0.02em;
}

.stat-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #555;
    display: block;
    margin-top: 0.25rem;
}

.stat-value.green  { color: #00C896; }
.stat-value.orange { color: #F5A623; }
.stat-value.red    { color: #E05C5C; }

/* ── Answer card ── */
.answer-card {
    background: #111111;
    border: 1px solid #1E1E1E;
    border-top: 2px solid #00C896;
    padding: 1.5rem;
    border-radius: 4px;
    margin-bottom: 1.25rem;
}

.answer-text {
    font-size: 0.95rem;
    line-height: 1.75;
    color: #E0E0E0;
    margin: 0 0 1.25rem 0;
}

.confidence-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding-top: 1rem;
    border-top: 1px solid #1E1E1E;
}

.confidence-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    flex-shrink: 0;
}

.confidence-dot.high   { background: #00C896; }
.confidence-dot.medium { background: #F5A623; }
.confidence-dot.low    { background: #E05C5C; }

.confidence-level {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.confidence-level.high   { color: #00C896; }
.confidence-level.medium { color: #F5A623; }
.confidence-level.low    { color: #E05C5C; }

.confidence-text {
    font-size: 0.78rem;
    color: #555;
}

/* ── Key findings ── */
.findings-grid {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    margin-bottom: 1.5rem;
}

.finding-item {
    display: flex;
    gap: 0.875rem;
    align-items: flex-start;
    background: #111111;
    border: 1px solid #1E1E1E;
    padding: 0.875rem 1rem;
    border-radius: 4px;
}

.finding-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #00C896;
    flex-shrink: 0;
    padding-top: 0.1rem;
    letter-spacing: 0.05em;
}

.finding-text {
    font-size: 0.875rem;
    color: #CCCCCC;
    line-height: 1.55;
}

/* ── Citation grid ── */
.citation-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.75rem;
    margin-bottom: 1rem;
}

@media (max-width: 600px) {
    .citation-grid { grid-template-columns: 1fr; }
}

.citation-card {
    background: #111111;
    border: 1px solid #1E1E1E;
    border-left: 2px solid #00C896;
    padding: 1rem;
    border-radius: 4px;
}

.citation-card.partial {
    border-left-color: #F5A623;
}

.citation-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #555;
    margin-bottom: 0.5rem;
    letter-spacing: 0.04em;
}

.citation-meta span { color: #333; margin: 0 0.3rem; }

.citation-quote {
    font-size: 0.85rem;
    font-style: italic;
    color: #BBBBBB;
    line-height: 1.55;
    margin: 0.4rem 0 0.6rem 0;
    padding-left: 0.75rem;
    border-left: 1px solid #2A2A2A;
}

.citation-reason {
    font-size: 0.75rem;
    color: #555;
    line-height: 1.4;
}

/* ── Suppressed notice ── */
.suppressed-notice {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #444;
    letter-spacing: 0.04em;
    padding: 0.5rem 0;
}

/* ── Divider ── */
.section-divider {
    border: none;
    border-top: 1px solid #1A1A1A;
    margin: 1.75rem 0;
}

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 3.5rem 1rem;
}

.empty-state-title {
    font-size: 0.85rem;
    color: #444;
    margin-bottom: 1rem;
}

.sample-questions {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    max-width: 360px;
    margin: 0 auto;
}

.sample-q {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #2E2E2E;
    letter-spacing: 0.02em;
}
</style>
""", unsafe_allow_html=True)


# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    return load_model()


# ── File hashing ──────────────────────────────────────────────────────────────
def file_hash(file) -> str:
    content = file.read()
    file.seek(0)
    return hashlib.md5(content).hexdigest()


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='page-header'>
    <p class='page-title'>AI Review Analyst</p>
    <p class='page-subtitle'>Turn user reviews into product intelligence.</p>
    <hr class='accent-rule'>
</div>
""", unsafe_allow_html=True)


# ── File upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload review CSV",
    type=["csv"],
    label_visibility="collapsed"
)

if uploaded_file:
    current_hash = file_hash(uploaded_file)

    if st.session_state.get("file_hash") != current_hash:
        try:
            with st.spinner("Parsing reviews..."):
                reviews = parse_csv(uploaded_file)

            model = get_model()

            with st.spinner("Embedding reviews — this takes a moment on first upload"):
                collection = build_index(reviews, model)

            st.session_state["file_hash"] = current_hash
            st.session_state["reviews"] = reviews
            st.session_state["collection"] = collection

        except ValueError as e:
            st.error(str(e))
            st.stop()

    reviews    = st.session_state.get("reviews", [])
    collection = st.session_state.get("collection")

    st.success(f"{len(reviews)} reviews indexed. Ask a question below.")

    # ── Question form ──────────────────────────────────────────────────────────
    with st.form("question_form"):
        question = st.text_input(
            "question",
            placeholder="e.g. What is the most common complaint?",
            label_visibility="collapsed"
        )
        submitted = st.form_submit_button("Analyze →", use_container_width=True)

    if submitted and question.strip():
        model = get_model()

        with st.spinner("Searching reviews..."):
            chunks = query_index(question, collection, model, top_k=25)

        with st.spinner("Generating answer..."):
            result = analyze(question, chunks)

        verified                    = verify_citations(result.get("citations", []), chunks)
        displayable, partial, failed = split_by_status(verified)

        # ── Post-analysis pipeline stats ───────────────────────────────────────
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        failed_class = "red" if len(failed) > 0 else ""

        st.markdown(f"""
        <div class='stats-bar'>
            <div class='stat-item'>
                <span class='stat-value'>{len(chunks)}</span>
                <span class='stat-label'>Retrieved</span>
            </div>
            <div class='stat-item'>
                <span class='stat-value green'>{len(displayable)}</span>
                <span class='stat-label'>Verified</span>
            </div>
            <div class='stat-item'>
                <span class='stat-value orange'>{len(partial)}</span>
                <span class='stat-label'>Partial Match</span>
            </div>
            <div class='stat-item'>
                <span class='stat-value {failed_class}'>{len(failed)}</span>
                <span class='stat-label'>Suppressed</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Answer ─────────────────────────────────────────────────────────────
        confidence        = result.get("confidence", "low")
        confidence_reason = result.get("confidence_reason", "")
        answer_text       = result.get("answer", "No answer generated.")

        st.markdown(f"""
        <div class='answer-card'>
            <span class='label'>Answer</span>
            <p class='answer-text'>{answer_text}</p>
            <div class='confidence-row'>
                <div class='confidence-dot {confidence}'></div>
                <span class='confidence-level {confidence}'>{confidence.upper()}</span>
                <span class='confidence-text'>— {confidence_reason}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Key findings ───────────────────────────────────────────────────────
        findings = result.get("key_findings", [])
        if findings:
            st.markdown("<span class='label'>Key Findings</span>", unsafe_allow_html=True)
            findings_html = "<div class='findings-grid'>"
            for i, finding in enumerate(findings, 1):
                num = f"0{i}" if i < 10 else str(i)
                findings_html += f"""
                <div class='finding-item'>
                    <span class='finding-number'>{num}</span>
                    <span class='finding-text'>{finding}</span>
                </div>"""
            findings_html += "</div>"
            st.markdown(findings_html, unsafe_allow_html=True)

        # ── Citations ──────────────────────────────────────────────────────────
        if displayable or partial:
            st.markdown(
                "<span class='label' style='margin-top:1.25rem;display:block'>Citations</span>",
                unsafe_allow_html=True
            )
            all_visible   = displayable + partial
            citations_html = "<div class='citation-grid'>"

            for citation in all_visible:
                card_class = (
                    "citation-card partial"
                    if citation["verification_status"] == "partial"
                    else "citation-card"
                )
                meta       = next(
                    (c["metadata"] for c in chunks if c["id"] == citation["chunk_id"]), {}
                )
                rating_str  = f"<span>·</span> {meta['rating']}★" if "rating" in meta else ""
                partial_tag = "<span>· minor mismatch</span>" if citation["verification_status"] == "partial" else ""

                citations_html += f"""
                <div class='{card_class}'>
                    <div class='citation-meta'>{citation['chunk_id']}{rating_str}{partial_tag}</div>
                    <div class='citation-quote'>"{citation['exact_quote']}"</div>
                    <div class='citation-reason'>{citation['relevance_reason']}</div>
                </div>"""

            citations_html += "</div>"
            st.markdown(citations_html, unsafe_allow_html=True)

        if failed:
            st.markdown(
                f"<p class='suppressed-notice'>{len(failed)} citation(s) could not be verified and were suppressed.</p>",
                unsafe_allow_html=True
            )

    elif submitted:
        st.warning("Enter a question first.")

else:
    st.markdown("""
    <div class='empty-state'>
        <p class='empty-state-title'>Upload a CSV to begin</p>
        <div class='sample-questions'>
            <span class='sample-q'>→ What is the most common complaint?</span>
            <span class='sample-q'>→ What features do users love most?</span>
            <span class='sample-q'>→ Are there any billing or refund issues?</span>
            <span class='sample-q'>→ What is driving the most negative sentiment?</span>
        </div>
    </div>
    """, unsafe_allow_html=True)