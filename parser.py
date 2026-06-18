import pandas as pd

SUPPORTED_EXTENSIONS = [".csv"]

def parse_csv(file) -> list[dict]:
    """
    Accepts a file-like object (from Streamlit uploader).
    Returns a list of dicts: {id, text, metadata}
    Handles messy CSVs — missing columns, inconsistent headers, empty rows.
    """
    try:
        df = pd.read_csv(file)
    except Exception as e:
        raise ValueError(f"Could not read CSV: {e}")

    df.columns = [col.strip().lower() for col in df.columns]
    df.dropna(how="all", inplace=True)

    text_column = detect_text_column(df)
    if text_column is None:
        raise ValueError(
            "No usable text column found. CSV must have a column containing review text "
            "(e.g. 'review', 'text', 'feedback', 'comment', 'description')."
        )

    rating_column = detect_rating_column(df)

    reviews = []
    for idx, row in df.iterrows():
        text = str(row[text_column]).strip()
        if not text or text.lower() == "nan":
            continue

        metadata = {"row_index": idx, "source_column": text_column}
        if rating_column:
            metadata["rating"] = str(row[rating_column])

        reviews.append({
            "id": f"review_{idx}",
            "text": text,
            "metadata": metadata
        })

    if len(reviews) == 0:
        raise ValueError("CSV parsed but no usable review text found.")

    return reviews


def detect_text_column(df: pd.DataFrame) -> str | None:
    """
    Tries to find the column most likely to contain review text.
    Priority: exact name matches first, then longest average text.
    """
    priority_names = ["review", "text", "feedback", "comment",
                      "description", "body", "content", "message"]

    for name in priority_names:
        if name in df.columns:
            return name

    # Fallback: find the column with the longest average string length
    text_cols = df.select_dtypes(include="object").columns.tolist()
    if not text_cols:
        return None

    avg_lengths = {col: df[col].dropna().astype(str).apply(len).mean()
                   for col in text_cols}
    best = max(avg_lengths, key=avg_lengths.get)
    return best if avg_lengths[best] > 20 else None


def detect_rating_column(df: pd.DataFrame) -> str | None:
    """
    Tries to find a rating/score column.
    """
    priority_names = ["rating", "score", "stars", "grade"]
    for name in priority_names:
        if name in df.columns:
            return name
    return None