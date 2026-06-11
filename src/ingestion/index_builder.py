import shutil

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, VECTORSTORE_DIR
from src.ingestion.document_loader import load_support_documents
from src.utils.formatting import ensure_openai_api_key


def build_index(reset: bool = True) -> dict:
    ensure_openai_api_key()

    if reset and VECTORSTORE_DIR.exists():
        shutil.rmtree(VECTORSTORE_DIR)

    documents = load_support_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTORSTORE_DIR),
    )

    return {
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "vectorstore_dir": str(VECTORSTORE_DIR),
    }


def index_exists() -> bool:
    return VECTORSTORE_DIR.exists() and any(VECTORSTORE_DIR.iterdir())
