from pathlib import Path

from langchain_core.documents import Document

from config import COMPANY_NAME, DATA_DIR


def load_support_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Knowledge base folder not found: {data_dir}")

    documents: list[Document] = []
    for path in sorted(data_dir.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue

        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "document_type": infer_document_type(path.name),
                    "company": COMPANY_NAME,
                },
            )
        )

    if not documents:
        raise ValueError(f"No .md or .txt support documents found in {data_dir}")

    return documents


def infer_document_type(filename: str) -> str:
    name = filename.lower()
    if "policy" in name:
        return "policy"
    if "troubleshooting" in name:
        return "troubleshooting"
    if "catalog" in name:
        return "catalog"
    if "faq" in name:
        return "faq"
    if "style" in name:
        return "style_guide"
    return "knowledge_base"
