import os


MISSING_API_KEY_MESSAGE = (
    "OPENAI_API_KEY is missing. Create a .env file based on .env.example."
)


def ensure_openai_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(MISSING_API_KEY_MESSAGE)


def docs_to_display_rows(docs: list[dict]) -> list[dict]:
    return [
        {
            "Source": doc.get("source", "unknown"),
            "Type": doc.get("document_type", "knowledge_base"),
            "Score": round(float(doc.get("score", 0)), 4),
            "Content": doc.get("content", ""),
        }
        for doc in docs
    ]
