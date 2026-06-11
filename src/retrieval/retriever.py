from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from config import EMBEDDING_MODEL, TOP_K, VECTORSTORE_DIR
from src.utils.formatting import ensure_openai_api_key


def get_vectorstore() -> Chroma:
    ensure_openai_api_key()

    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError("Vectorstore not built yet. Build the index first.")

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=str(VECTORSTORE_DIR),
        embedding_function=embeddings,
    )

    if vectorstore._collection.count() == 0:
        raise ValueError("Vectorstore is empty. Rebuild the knowledge base index.")

    return vectorstore


def retrieve_context(query: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    if not query.strip():
        raise ValueError("Question cannot be empty.")

    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search_with_score(query, k=k)

    retrieved_docs = []
    context_blocks = []
    for index, (doc, score) in enumerate(results, start=1):
        item = {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "document_type": doc.metadata.get("document_type", "knowledge_base"),
            "company": doc.metadata.get("company", ""),
            "score": float(score),
        }
        retrieved_docs.append(item)
        context_blocks.append(
            f"[Source {index}: {item['source']} | "
            f"Type: {item['document_type']} | Score: {item['score']:.4f}]\n"
            f"{item['content']}"
        )

    context_text = "\n\n---\n\n".join(context_blocks)
    return context_text, retrieved_docs
